"""Transport explicit Phase2 reviews, frozen inputs and pinned scoring sources."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

from bundle import ASSET_NAMES, sha256
from paired_bundle import ROLES
from phase2_archive import MAX_BYTES, MAX_FILES, _files, _forbidden, _json, _regular_file, _safe_name, _spec, _validate_spec


PACKAGES = ("experiments/common/ariadne_data", "experiments/ms_swift/cpt",
            "experiments/ms_swift/gemma_eval", "experiments/ms_swift/pilot_eval", "experiments/ms_swift/paired_data")
COLAB_MODULES = ("bundle", "paired_bundle", "remote_job", "paired_job", "training_audit", "best_checkpoint",
                 "tmux_runner", "evaluation_outcome", "phase2_bundle", "phase2_archive", "phase2_job", "phase2_notebook",
                 "native_sft_gate", "phase2_material", "notebook_lifecycle", "notebook_runtime", "hardware_profile", "hub_auth")
EVALUATION_COUNTS = {"calibration": 96, "development": 39, "demonstration": 2, "confirmation": 150}
_UNSET = object()


def _metric_locks(path):
    tree = ast.parse(_regular_file(path).read_text(encoding="utf-8"))
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"LONG_BENCH_SHA256", "RULER_SHA256"}:
                    result[target.id] = ast.literal_eval(node.value)
    if set(result) != {"LONG_BENCH_SHA256", "RULER_SHA256"}:
        raise ValueError("fixed metric source locks missing from packaged scorer")
    return result


def _evaluation_input(records_path, manifest_path, expected_count, label):
    records_path, manifest_path = _regular_file(records_path), _regular_file(manifest_path)
    data = records_path.read_bytes()
    rows = [_json(line) for line in data.splitlines() if line.strip()]
    if len(rows) != expected_count:
        raise ValueError(label + " actual record count differs from frozen Phase2 count")
    ids = [row.get("id") if isinstance(row, dict) else None for row in rows]
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(label + " requires unique nonempty record IDs")
    manifest = _json(manifest_path.read_bytes())
    if (manifest.get("schema_version") != "gemma-eval-input-v1"
            or type(manifest.get("records")) is not int or manifest["records"] != expected_count
            or manifest.get("records_sha256") != hashlib.sha256(data).hexdigest()
            or manifest.get("selected_ids") != ids
            or not isinstance(manifest.get("source_manifests"), list) or not manifest["source_manifests"]
            or any(not isinstance(source, dict) or not source for source in manifest["source_manifests"])):
        raise ValueError(label + " manifest count, hash, ordered IDs or provenance differs")
    return manifest


def build_bundle(repo, output, *, review, evaluation, regression, regression_manifest,
                 short_reviews, long_reviews, source_reviews, approval, longbench_metrics, ruler_metrics,
                 approval_evidence=None):
    repo, output = Path(repo).absolute(), Path(output).absolute()
    _forbidden(output)
    if any(parent.is_symlink() for parent in (output, *output.parents)):
        raise ValueError("symlink bundle output paths are forbidden")
    if output.exists():
        raise ValueError("bundle output already exists")
    review, evaluation = Path(review).absolute(), Path(evaluation).absolute()
    entries = {}

    def add(path, name=None, expected=_UNSET):
        path = _regular_file(path)
        name = name or path.relative_to(repo).as_posix()
        _safe_name(name)
        _forbidden(name)
        if expected is not _UNSET and sha256(path) != expected:
            raise ValueError("locked input hash changed: " + name)
        if name in entries:
            if entries[name] != path:
                raise ValueError("duplicate transport member: " + name)
            return
        entries[name] = path

    for relative in PACKAGES:
        for path in _files(repo / relative):
            if path.suffix == ".py":
                add(path)
    for relative in ("experiments/common/pyproject.toml", "experiments/common/README.md",
                     "experiments/ms_swift/pyproject.toml", "experiments/ms_swift/requirements-train.txt",
                     "experiments/ms_swift/gemma_eval/model_weights.lock.json"):
        add(repo / relative)
    for name in COLAB_MODULES:
        add(repo / ("experiments/colab/" + name + ".py"))
    for name in ASSET_NAMES:
        add(repo / "experiments/ms_swift/.cache/model_assets/gemma4-e2b" / name)

    lock_path = _regular_file(review / "data.lock.json")
    lock = _json(lock_path.read_bytes())
    if not isinstance(lock.get("artifacts"), dict) or not lock["artifacts"]:
        raise ValueError("paired review lock requires complete artifacts")
    add(lock_path, "inputs/review/data.lock.json")
    for name, expected in lock["artifacts"].items():
        pure = _safe_name(name)
        add(review.joinpath(*pure.parts), "inputs/review/" + name, expected)
    packet_path = review / "review_packet.lock.json"
    if packet_path.exists():
        add(packet_path, "inputs/review/review_packet.lock.json")
        packet = _json(packet_path.read_bytes())
        for name, expected in packet["files"].items():
            pure = _safe_name(name)
            add(review.joinpath(*pure.parts), "inputs/review/" + name, expected)

    roles = {"short_records": review / "short.jsonl", "long_records": review / "long.jsonl",
             "sources": review / "sources.jsonl", "pair_manifest": lock_path,
             "short_reviews": short_reviews, "long_reviews": long_reviews,
             "source_reviews": source_reviews, "human_approval": approval}
    for role, path in roles.items():
        add(path, "inputs/" + ROLES[role])

    approval_record = _json(_regular_file(approval).read_bytes())
    if approval_record.get("schema_version") == "phase2-human-approval-v1":
        if approval_evidence is None:
            raise ValueError("Phase2 human approval requires explicit approval evidence directory")
        evidence = Path(approval_evidence).absolute()
        delta_path = _regular_file(evidence / "delta_review.lock.json")
        add(delta_path, "inputs/approval_evidence/delta_review.lock.json", approval_record.get("delta_review_sha256", ""))
        delta = _json(delta_path.read_bytes())
        if (not isinstance(delta.get("files"), dict)
                or not {"index.html", "prior_approval_audit.json"} <= set(delta["files"])):
            raise ValueError("approval evidence lock requires reviewed index and prior audit")
        for name, expected in delta["files"].items():
            pure = _safe_name(name)
            add(evidence.joinpath(*pure.parts), "inputs/approval_evidence/" + name, expected)
        audit = _json(_regular_file(evidence / "prior_approval_audit.json").read_bytes())
        packet_sha = sha256(_regular_file(packet_path))
        if (approval_record.get("review_packet_sha256") != packet_sha
                or any(record.get("prior_approval_sha256") != approval_record.get("prior_approval")
                       or record.get("current_review_packet_sha256") != packet_sha for record in (audit, delta))):
            raise ValueError("approval evidence prior approval audit or current packet differs")
        approved_roles = {ROLES[role]: path for role, path in roles.items()
                          if role not in {"human_approval", "pair_manifest"}}
        if (not isinstance(approval_record.get("files"), dict)
                or set(approval_record["files"]) != set(approved_roles)
                or any(approval_record["files"][name] != sha256(path) for name, path in approved_roles.items())):
            raise ValueError("human approval file hash coverage differs from supplied records/reviews")
    elif approval_evidence is not None:
        raise ValueError("approval evidence requires a matching Phase2 human approval receipt")

    for role, count in EVALUATION_COUNTS.items():
        _evaluation_input(evaluation / role / "records.jsonl", evaluation / role / "eval_manifest.json", count, role)
    for path in _files(evaluation):
        add(path, "inputs/evaluation/" + path.relative_to(evaluation).as_posix())

    regression_manifest = _regular_file(regression_manifest)
    add(regression, "inputs/regression/records.jsonl")
    add(regression_manifest, "inputs/regression/eval_manifest.json")
    historical = _evaluation_input(regression, regression_manifest, 250, "historical regression")
    source_lock = _json(_regular_file(evaluation / "source.lock.json").read_bytes())
    input_hashes = source_lock.get("input_hashes")
    if not isinstance(input_hashes, dict) or input_hashes.get("regression") != sha256(regression):
        raise ValueError("partition source lock frozen regression hash differs from supplied regression")
    if historical.get("scorer_sha256") != sha256(repo / "experiments/ms_swift/pilot_eval/scoring.py"):
        raise ValueError("historical scorer hash differs from packaged scorer bytes")
    for source in historical.get("source_manifests", []):
        if "file" in source:
            spec = source["file"]
            # Relative evidence is copied at the exact manifest-relative path.
            # An absolute local path would be invalid on the new Colab VM.
            pure = _safe_name(spec["path"])
            add(regression_manifest.parent.joinpath(*pure.parts), "inputs/regression/" + pure.as_posix(), spec["sha256"])

    scoring = {}
    locks = _metric_locks(repo / "experiments/ms_swift/pilot_eval/scoring.py")
    for name, path, constant in (("longbench", longbench_metrics, "LONG_BENCH_SHA256"),
                                 ("ruler", ruler_metrics, "RULER_SHA256")):
        relative = "inputs/scoring/" + name + "_metrics.py"
        path = _regular_file(path)
        if sha256(path) != locks[constant]:
            raise ValueError("metric source hash differs from locked official source: " + name)
        add(path, relative)
        scoring[name] = {"path": relative, **_spec(path)}
    config = {"schema_version": "phase2-colab-transport-v1", "scoring": scoring,
              "review": "inputs/review", "evaluation": "inputs/evaluation", "regression": "inputs/regression",
              "approval_evidence": "inputs/approval_evidence" if approval_evidence is not None else None,
              "roles": {role: "inputs/" + ROLES[role] for role in roles},
              "data_admission": "Transport is not training admission; independent human receipts and cpt gates remain required."}
    config_data = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode()
    files = {name: _spec(path) for name, path in sorted(entries.items())}
    files["phase2_transport.json"] = {"bytes": len(config_data), "sha256": hashlib.sha256(config_data).hexdigest()}
    if len(files) > MAX_FILES or sum(spec["bytes"] for spec in files.values()) > MAX_BYTES:
        raise ValueError("bundle exceeds bounded unpack size")
    for spec in files.values():
        _validate_spec(spec)
    manifest = {"schema_version": "colab-sft-bundle-v1", "experiment": "paired-phase2-v1",
                "resource_only": False, "files": files,
                "scope": "Explicit source packages, inert model assets, reviewed packet, frozen evaluation/regression inputs and fixed metric sources only.",
                "data_admission": "Transport is not approval. Each arm must independently pass cpt training admission."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for name, path in sorted(entries.items()):
            data = path.read_bytes()
            if len(data) != files[name]["bytes"] or hashlib.sha256(data).hexdigest() != files[name]["sha256"]:
                raise ValueError("input changed during transport creation: " + name)
            stream.writestr(name, data)
        stream.writestr("phase2_transport.json", config_data)
        stream.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("repo", "output", "review", "evaluation", "regression", "regression_manifest", "short_reviews",
                 "long_reviews", "source_reviews", "approval", "longbench_metrics", "ruler_metrics"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--approval-evidence", type=Path)
    path = build_bundle(**vars(parser.parse_args()))
    print(json.dumps({"archive": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
