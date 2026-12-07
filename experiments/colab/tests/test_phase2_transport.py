"""Phase2 snapshots retain original contracts and refuse unsafe transport."""
import hashlib
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile


HERE = Path(__file__).resolve().parents[1]


def load(name):
    path = HERE / (name + ".py")
    if not path.exists():
        return SimpleNamespace()
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


load("bundle")
load("paired_bundle")
remote = load("remote_job")
archive = load("phase2_archive")
bundle = load("phase2_bundle")


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def put(root, name, data=b"{}\n"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def metadata(data):
    return {"bytes": len(data), "sha256": hash_bytes(data)}


class Phase2TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def require(self, module, name):
        value = getattr(module, name, None)
        self.assertTrue(callable(value), "missing Phase2 transport API: " + name)
        return value

    def fixture(self):
        repo = self.root / "repo"
        for package in ("common/ariadne_data", "ms_swift/cpt", "ms_swift/gemma_eval", "ms_swift/pilot_eval", "ms_swift/paired_data"):
            put(repo, "experiments/" + package + "/__init__.py", b"# fixture\n")
        for name in ("experiments/common/pyproject.toml", "experiments/common/README.md",
                     "experiments/ms_swift/pyproject.toml", "experiments/ms_swift/requirements-train.txt",
                     "experiments/ms_swift/gemma_eval/model_weights.lock.json"):
            put(repo, name)
        for name in ("bundle", "paired_bundle", "remote_job", "paired_job", "training_audit", "best_checkpoint",
                     "tmux_runner", "evaluation_outcome", "phase2_bundle", "phase2_archive", "phase2_job", "phase2_notebook", "native_sft_gate",
                     "phase2_material", "notebook_lifecycle", "notebook_runtime", "hardware_profile", "hub_auth"):
            put(repo, "experiments/colab/" + name + ".py", b"# fixture\n")
        for name in ("model.lock.json", "config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
            put(repo, "experiments/ms_swift/.cache/model_assets/gemma4-e2b/" + name)
        lb = put(self.root, "metrics/longbench.py", b"# longbench fixture\n")
        ruler = put(self.root, "metrics/ruler.py", b"# ruler fixture\n")
        scorer = put(repo, "experiments/ms_swift/pilot_eval/scoring.py",
            ("LONG_BENCH_SHA256 = " + repr(hash_bytes(lb.read_bytes())) + "\nRULER_SHA256 = " + repr(hash_bytes(ruler.read_bytes())) + "\n").encode())
        review = self.root / "review"
        for name in ("short.jsonl", "long.jsonl", "sources.jsonl", "pairs.jsonl", "short_reviews.pending.jsonl"):
            put(review, name)
        lock = {"schema_version": "paired-data-lock-v1", "artifacts": {
            name: hash_bytes((review / name).read_bytes()) for name in ("short.jsonl", "long.jsonl", "sources.jsonl", "pairs.jsonl", "short_reviews.pending.jsonl")}}
        put(review, "data.lock.json", json.dumps(lock).encode())
        put(review, "index.html", b"<h1>Reviewed packet</h1>")
        put(review, "review_packet.lock.json", json.dumps({"files": {"index.html": hash_bytes((review / "index.html").read_bytes())}}).encode())
        evaluation = self.root / "evaluation"
        regression_ids = ["old250-" + str(i) for i in range(250)]
        records = put(self.root, "old/records.jsonl", b"".join((json.dumps({"id": i}) + "\n").encode() for i in regression_ids))
        source = put(self.root, "old/nested/source.lock.json", b'{"original":true}\n')
        manifest = put(self.root, "old/eval_manifest.json", json.dumps({
            "schema_version": "gemma-eval-input-v1", "records": 250, "selected_ids": regression_ids,
            "records_sha256": hash_bytes(records.read_bytes()), "scorer_sha256": hash_bytes(scorer.read_bytes()),
            "source_manifests": [{"file": {"path": "nested/source.lock.json", "sha256": hash_bytes(source.read_bytes())}}]}).encode())
        source_lock = put(evaluation, "source.lock.json", json.dumps({"input_hashes": {"regression": hash_bytes(records.read_bytes())}}).encode())
        for role, count in (("calibration", 96), ("development", 39), ("demonstration", 2), ("confirmation", 150)):
            ids = [role + "-" + str(i) for i in range(count)]
            role_records = put(evaluation, role + "/records.jsonl", b"".join((json.dumps({"id": i}) + "\n").encode() for i in ids))
            put(evaluation, role + "/eval_manifest.json", json.dumps({
                "schema_version": "gemma-eval-input-v1", "records": count, "selected_ids": ids,
                "records_sha256": hash_bytes(role_records.read_bytes()),
                "source_manifests": [{"file": {"path": "../source.lock.json", "sha256": hash_bytes(source_lock.read_bytes())}}]}).encode())
        kwargs = dict(review=review, evaluation=evaluation, regression=records, regression_manifest=manifest,
                      short_reviews=put(self.root, "receipts/short.jsonl"), long_reviews=put(self.root, "receipts/long.jsonl"),
                      source_reviews=put(self.root, "receipts/source.jsonl"), approval=put(self.root, "receipts/approval.json"),
                      longbench_metrics=lb, ruler_metrics=ruler)
        evidence = self.root / "approval_evidence"
        put(evidence, "index.html", b"<h1>120 new pairs and 36 new sources</h1>")
        packet_sha = hash_bytes((review / "review_packet.lock.json").read_bytes())
        audit = {"schema_version": "prior-approval-compatibility-audit-v1", "prior_approval_sha256": "1" * 64,
                 "current_review_packet_sha256": packet_sha, "new_batch_training_admitted": False}
        put(evidence, "prior_approval_audit.json", json.dumps(audit).encode())
        delta_lock = put(evidence, "delta_review.lock.json", json.dumps({**audit, "files": {
            name: hash_bytes((evidence / name).read_bytes()) for name in ("index.html", "prior_approval_audit.json")}}).encode())
        kwargs["approval_evidence"] = evidence
        approval = {"schema_version": "phase2-human-approval-v1", "delta_review_sha256": hash_bytes(delta_lock.read_bytes()),
                    "prior_approval": "1" * 64, "review_packet_sha256": packet_sha,
                    "files": {name: hash_bytes(path.read_bytes()) for name, path in {
                        "short_records.jsonl": review / "short.jsonl", "long_records.jsonl": review / "long.jsonl",
                        "sources.jsonl": review / "sources.jsonl", "short_reviews.jsonl": kwargs["short_reviews"],
                        "long_reviews.jsonl": kwargs["long_reviews"], "source_reviews.jsonl": kwargs["source_reviews"]}.items()}}
        kwargs["approval"].write_text(json.dumps(approval), encoding="utf-8")
        put(repo, "backend/.env", b"secret")
        put(repo, "experiments/ms_swift/.cache/unrelated/records.jsonl", b"private")
        return repo, kwargs

    def test_bundle_is_unpack_compatible_and_keeps_nested_inputs_and_locks(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        result = build(repo, self.root / "transport.zip", **kwargs)
        self.assertIsInstance(result, Path)
        destination = self.root / "unpacked"
        remote.unpack(result, hash_bytes(result.read_bytes()), destination)
        self.assertEqual((destination / "inputs/regression/eval_manifest.json").read_bytes(), kwargs["regression_manifest"].read_bytes())
        self.assertEqual((destination / "inputs/regression/nested/source.lock.json").read_bytes(), b'{"original":true}\n')
        self.assertEqual((destination / "inputs/review/index.html").read_bytes(), b"<h1>Reviewed packet</h1>")
        self.assertEqual((destination / "inputs/approval_evidence/index.html").read_bytes(), b"<h1>120 new pairs and 36 new sources</h1>")
        self.assertEqual((destination / "inputs/approval_evidence/prior_approval_audit.json").read_bytes(),
                         (kwargs["approval_evidence"] / "prior_approval_audit.json").read_bytes())
        self.assertTrue((destination / "inputs/evaluation/confirmation/records.jsonl").is_file())
        self.assertTrue((destination / "experiments/ms_swift/pilot_eval/scoring.py").is_file())
        config = json.loads((destination / "phase2_transport.json").read_text())
        self.assertEqual(config["scoring"]["longbench"]["sha256"], hash_bytes(kwargs["longbench_metrics"].read_bytes()))
        self.assertEqual(config["scoring"]["longbench"]["path"], "inputs/scoring/longbench_metrics.py")
        self.assertFalse((destination / "backend").exists())
        self.assertFalse((destination / "experiments/ms_swift/.cache/unrelated").exists())

    def test_changed_review_artifact_refused_before_zip_creation(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        put(kwargs["review"], "short.jsonl", b"changed")
        output = self.root / "transport.zip"
        with self.assertRaisesRegex(ValueError, "hash|changed"):
            build(repo, output, **kwargs)
        self.assertFalse(output.exists())

    def test_missing_nested_regression_evidence_refused(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        (self.root / "old/nested/source.lock.json").unlink()
        with self.assertRaisesRegex(ValueError, "regular|missing"):
            build(repo, self.root / "transport.zip", **kwargs)

    def test_metric_source_must_match_packaged_fixed_lock(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        kwargs["longbench_metrics"].write_bytes(b"modified metric")
        with self.assertRaisesRegex(ValueError, "metric.*hash|locked"):
            build(repo, self.root / "transport.zip", **kwargs)

    def test_bundle_refuses_secret_explicit_input_and_existing_output(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        kwargs["approval"] = repo / "backend/.env"
        with self.assertRaisesRegex(ValueError, "secret|forbidden"):
            build(repo, self.root / "transport.zip", **kwargs)
        kwargs["approval"] = self.root / "receipts/approval.json"
        output = put(self.root, "transport.zip", b"original")
        with self.assertRaisesRegex(ValueError, "exists"):
            build(repo, output, **kwargs)
        self.assertEqual(output.read_bytes(), b"original")

    def test_bundle_refuses_symlinked_parent_even_for_regular_leaf(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        alias = self.root / "linked"
        try:
            alias.symlink_to(self.root / "receipts", target_is_directory=True)
        except OSError:
            self.skipTest("creating symlinks unavailable")
        kwargs["approval"] = alias / "approval.json"
        with self.assertRaisesRegex(ValueError, "symlink|regular"):
            build(repo, self.root / "transport.zip", **kwargs)

    def test_regression_replacement_cannot_rebind_its_manifest_without_partition_lock(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        records = kwargs["regression"]
        rows = [json.loads(line) for line in records.read_text().splitlines()]
        rows[0]["id"] = "replacement-question"
        records.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))
        manifest = json.loads(kwargs["regression_manifest"].read_text())
        manifest.update(records_sha256=hash_bytes(records.read_bytes()), selected_ids=[row["id"] for row in rows])
        kwargs["regression_manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / "transport.zip"
        with self.assertRaisesRegex(ValueError, "frozen regression|partition.*regression"):
            build(repo, output, **kwargs)
        self.assertFalse(output.exists())

    def test_historical_scorer_hash_must_match_packaged_scorer_bytes(self):
        build = self.require(bundle, "build_bundle")
        repo, kwargs = self.fixture()
        scorer = repo / "experiments/ms_swift/pilot_eval/scoring.py"
        scorer.write_bytes(scorer.read_bytes() + b"# changed scorer\n")
        output = self.root / "transport.zip"
        with self.assertRaisesRegex(ValueError, "scorer.*hash|historical scorer"):
            build(repo, output, **kwargs)
        self.assertFalse(output.exists())

    def test_phase2_requires_actual_frozen_counts_even_when_local_manifest_agrees(self):
        build = self.require(bundle, "build_bundle")
        for role in ("calibration", "development", "demonstration", "confirmation", "regression"):
            with self.subTest(role=role):
                repo, kwargs = self.fixture()
                records = kwargs["regression"] if role == "regression" else kwargs["evaluation"] / role / "records.jsonl"
                manifest_path = kwargs["regression_manifest"] if role == "regression" else records.parent / "eval_manifest.json"
                lines = records.read_text().splitlines()[:-1]
                records.write_bytes(("\n".join(lines) + "\n").encode())
                manifest = json.loads(manifest_path.read_text())
                manifest.update(records=len(lines), selected_ids=[json.loads(line)["id"] for line in lines],
                                records_sha256=hash_bytes(records.read_bytes()))
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                output = self.root / (role + ".zip")
                with self.assertRaisesRegex(ValueError, "count|frozen regression"):
                    build(repo, output, **kwargs)
                self.assertFalse(output.exists())

    def test_manifest_sha_count_and_ordered_unique_ids_are_all_required(self):
        build = self.require(bundle, "build_bundle")
        for role in ("calibration", "development", "demonstration", "confirmation", "regression"):
            for mutation in ("hash", "count", "ordered_ids", "duplicate_ids"):
                with self.subTest(role=role, mutation=mutation):
                    repo, kwargs = self.fixture()
                    records = kwargs["regression"] if role == "regression" else kwargs["evaluation"] / role / "records.jsonl"
                    path = kwargs["regression_manifest"] if role == "regression" else records.parent / "eval_manifest.json"
                    manifest = json.loads(path.read_text())
                    if mutation == "hash":
                        manifest["records_sha256"] = "0" * 64
                    elif mutation == "count":
                        manifest["records"] = True
                    elif mutation == "ordered_ids":
                        manifest["selected_ids"].reverse()
                    else:
                        rows = [json.loads(line) for line in records.read_text().splitlines()]
                        rows[1]["id"] = rows[0]["id"]
                        records.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))
                        manifest.update(selected_ids=[row["id"] for row in rows], records_sha256=hash_bytes(records.read_bytes()))
                    path.write_text(json.dumps(manifest), encoding="utf-8")
                    output = self.root / (role + "-" + mutation + ".zip")
                    with self.assertRaisesRegex(ValueError, "hash|manifest|count|IDs|frozen regression"):
                        build(repo, output, **kwargs)
                    self.assertFalse(output.exists())

    def runtime(self):
        root = self.root / "runtime"
        original = {"inputs/evaluation/calibration/records.jsonl": b'{"id":"calibration"}\n',
                    "experiments/colab/phase2_job.py": b"# original code\n"}
        for name, data in original.items():
            put(root, name, data)
        manifest = {"schema_version": "colab-sft-bundle-v1", "files": {k: metadata(v) for k, v in original.items()}}
        put(root, "bundle_manifest.json", json.dumps(manifest).encode())
        put(root, "evidence/calibration.json", b'{"original_root":"/content/ariadne_paired_fixture"}\n')
        put(root, "experiments/ms_swift/.cache/paired/calibration/run/predictions.jsonl", b'{"status":"ok"}\n')
        put(root, "experiments/ms_swift/.cache/paired/plans/plan.json", b'{"path":"/content/ariadne_paired_fixture/original"}\n')
        put(root, "experiments/ms_swift/.cache/paired/short/train/checkpoint-2/model.safetensors", b"weights")
        put(root, "experiments/ms_swift/.cache/paired/short/train/checkpoint-2/trainer_state.json", b"checkpoint state")
        put(root, ".venv/secret", b"excluded")
        return root

    def test_archive_covers_nested_calibration_and_originals_excludes_checkpoint_state(self):
        snapshot = self.require(archive, "archive_results")
        root = self.runtime()
        result = snapshot(root)
        with zipfile.ZipFile(result) as stream:
            names = stream.namelist()
            manifest = json.loads(stream.read("archive_manifest.json"))
            self.assertIn("bundle_manifest.json", names)
            self.assertIn("inputs/evaluation/calibration/records.jsonl", names)
            self.assertIn("experiments/ms_swift/.cache/paired/calibration/run/predictions.jsonl", names)
            self.assertFalse(any("checkpoint-2" in name or ".venv" in name for name in names))
            self.assertFalse(manifest["checkpoints_included"])
            self.assertEqual(set(manifest["files"]), set(names) - {"archive_manifest.json"})
            for name, spec in manifest["files"].items():
                self.assertEqual(metadata(stream.read(name)), spec)
        self.assertNotEqual(snapshot(root), result)

    def test_archive_refuses_missing_or_changed_original_bundle_member(self):
        snapshot = self.require(archive, "archive_results")
        root = self.runtime()
        put(root, "experiments/colab/phase2_job.py", b"changed code")
        with self.assertRaisesRegex(ValueError, "original|hash|changed"):
            snapshot(root)
        (root / "experiments/colab/phase2_job.py").unlink()
        with self.assertRaisesRegex(ValueError, "missing|regular|original"):
            snapshot(root)

    def test_live_log_append_is_snapshotted_once_with_consistent_hashes(self):
        snapshot = self.require(archive, "archive_results")
        root = self.runtime()
        log = put(root, "evidence/runner.log", b"started\n")
        original_open = Path.open
        appended = False

        @contextmanager
        def log_open(path, *args, **kwargs):
            nonlocal appended
            with original_open(path, *args, **kwargs) as stream:
                yield stream
            if path == log and args and args[0] == "rb" and not appended:
                appended = True
                with original_open(log, "ab") as stream:
                    stream.write(b"late supervisor output\n")

        with patch.object(Path, "open", log_open):
            result = snapshot(root)
        self.assertTrue(appended)
        self.assertEqual(log.read_bytes(), b"started\nlate supervisor output\n")
        with zipfile.ZipFile(result) as stream:
            self.assertEqual(stream.read("evidence/runner.log"), b"started\n")
            manifest = json.loads(stream.read("archive_manifest.json"))
            self.assertEqual(manifest["files"]["evidence/runner.log"], metadata(b"started\n"))

    def test_human_approval_requires_its_exact_delta_evidence_and_prior_audit(self):
        build = self.require(bundle, "build_bundle")
        for mutation in ("missing_directory", "changed_lock", "changed_index", "changed_audit", "wrong_prior_approval", "missing_file_hash"):
            with self.subTest(mutation=mutation):
                repo, kwargs = self.fixture()
                if mutation == "missing_directory":
                    kwargs.pop("approval_evidence")
                elif mutation == "wrong_prior_approval":
                    approval = json.loads(kwargs["approval"].read_text())
                    approval["prior_approval"] = "2" * 64
                    kwargs["approval"].write_text(json.dumps(approval), encoding="utf-8")
                elif mutation == "missing_file_hash":
                    delta_path = kwargs["approval_evidence"] / "delta_review.lock.json"
                    delta = json.loads(delta_path.read_text())
                    delta["files"]["index.html"] = None
                    delta_path.write_text(json.dumps(delta), encoding="utf-8")
                    approval = json.loads(kwargs["approval"].read_text())
                    approval["delta_review_sha256"] = hash_bytes(delta_path.read_bytes())
                    kwargs["approval"].write_text(json.dumps(approval), encoding="utf-8")
                else:
                    name = {"changed_lock": "delta_review.lock.json", "changed_index": "index.html", "changed_audit": "prior_approval_audit.json"}[mutation]
                    path = kwargs["approval_evidence"] / name
                    path.write_bytes(path.read_bytes() + b"changed")
                output = self.root / (mutation + ".zip")
                with self.assertRaisesRegex(ValueError, "approval|evidence|hash|audit"):
                    build(repo, output, **kwargs)
                self.assertFalse(output.exists())

    def test_dynamic_archive_budget_is_checked_before_reading_oversized_snapshot(self):
        snapshot = self.require(archive, "archive_results")
        root = self.runtime()
        large = put(root, "evidence/000-large.log", b"x" * 64)
        manifest = json.loads((root / "bundle_manifest.json").read_text())
        budget = (root / "bundle_manifest.json").stat().st_size + sum(spec["bytes"] for spec in manifest["files"].values()) + 16
        original_open = Path.open

        def checked_open(path, *args, **kwargs):
            if path == large and args and args[0] == "rb":
                self.fail("oversized dynamic artifact was read before enforcing aggregate budget")
            return original_open(path, *args, **kwargs)

        with patch.object(archive, "MAX_BYTES", budget), patch.object(Path, "open", checked_open):
            with self.assertRaisesRegex(ValueError, "bounded|size|budget"):
                snapshot(root)

    def stored_archive(self, *, changed=False, omitted=False, original_root="/content/ariadne_paired_fixture", unsafe=None, symlink=False, duplicate=False):
        original = {"inputs/records.jsonl": b'{"original":true}\n'}
        bmanifest = json.dumps({"schema_version": "colab-sft-bundle-v1", "files": {k: metadata(v) for k, v in original.items()}}).encode()
        files = {**original, "bundle_manifest.json": bmanifest, "evidence/calibration.json": b'{"path":"/content/ariadne_paired_fixture"}\n'}
        if unsafe:
            files[unsafe] = b"escape"
        if omitted:
            files.pop("inputs/records.jsonl")
        manifest = {"schema_version": "phase2-colab-archive-v1", "original_root": original_root,
                    "original_bundle_manifest_sha256": hash_bytes(bmanifest), "checkpoints_included": False,
                    "files": {k: metadata(v) for k, v in files.items()}}
        if changed:
            files["evidence/calibration.json"] = b"changed"
        result = self.root / "restore.zip"
        with zipfile.ZipFile(result, "w") as stream:
            for name, data in files.items():
                if symlink and name == "evidence/calibration.json":
                    info = zipfile.ZipInfo(name)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    stream.writestr(info, data)
                else:
                    stream.writestr(name, data)
            stream.writestr("archive_manifest.json", json.dumps(manifest))
            if duplicate:
                stream.writestr("evidence/calibration.json", files["evidence/calibration.json"])
        return result

    def test_inspection_checks_every_dynamic_hash_and_original_manifest_coverage(self):
        inspect = self.require(archive, "inspect_archive")
        good = self.stored_archive()
        result = inspect(good, hash_bytes(good.read_bytes()))
        self.assertEqual(result["original_root"], "/content/ariadne_paired_fixture")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            inspect(good, "0" * 64)
        changed = self.stored_archive(changed=True)
        with self.assertRaisesRegex(ValueError, "hash|bytes"):
            inspect(changed, hash_bytes(changed.read_bytes()))
        omitted = self.stored_archive(omitted=True)
        with self.assertRaisesRegex(ValueError, "original|missing|incomplete"):
            inspect(omitted, hash_bytes(omitted.read_bytes()))

    def test_inspection_refuses_traversal_symlink_and_arbitrary_original_root(self):
        inspect = self.require(archive, "inspect_archive")
        for name in ("../escape", "/absolute", "x/../../escape", "x//alias", "C:/escape", "x\\escape"):
            with self.subTest(name=name):
                result = self.stored_archive(unsafe=name)
                with self.assertRaises(ValueError):
                    inspect(result, hash_bytes(result.read_bytes()))
        for root in ("/etc", "/content/ariadne_paired_../evil", "/content/ariadne_paired_", "/content/ariadne_paired_A", "/content/ariadne_paired_x/child"):
            result = self.stored_archive(original_root=root)
            with self.assertRaisesRegex(ValueError, "original root"):
                inspect(result, hash_bytes(result.read_bytes()))
        result = self.stored_archive(symlink=True)
        with self.assertRaisesRegex(ValueError, "regular|unsafe|symlink"):
            inspect(result, hash_bytes(result.read_bytes()))

    def test_restore_recreates_byte_identical_contract_and_refuses_existing_root(self):
        restore = self.require(archive, "restore_archive")
        result = self.stored_archive()
        destination = self.root / "restored"
        # The platform path boundary maps Linux runtime paths to the CPU fixture.
        with patch.object(archive, "_destination", return_value=destination):
            restored = restore(result, hash_bytes(result.read_bytes()))
            self.assertEqual(restored, destination)
            self.assertEqual((restored / "inputs/records.jsonl").read_bytes(), b'{"original":true}\n')
            self.assertEqual((restored / "evidence/calibration.json").read_bytes(), b'{"path":"/content/ariadne_paired_fixture"}\n')
            with self.assertRaisesRegex(ValueError, "exists"):
                restore(result, hash_bytes(result.read_bytes()))

    def test_tampered_restore_creates_no_destination(self):
        restore = self.require(archive, "restore_archive")
        result = self.stored_archive(changed=True)
        destination = self.root / "restored"
        with patch.object(archive, "_destination", return_value=destination), self.assertRaisesRegex(ValueError, "hash|bytes"):
            restore(result, hash_bytes(result.read_bytes()))
        self.assertFalse(destination.exists())

    def test_inspection_refuses_undeclared_dynamic_scope_or_checkpoint_bytes(self):
        inspect = self.require(archive, "inspect_archive")
        for extra in ("experiments/ms_swift/.cache/paired/train/checkpoint-2/trainer_state.json",
                      "experiments/ms_swift/.cache/paired/eval/adapter_model.safetensors",
                      "unexpected/new_script.py"):
            with self.subTest(extra=extra):
                result = self.stored_archive(unsafe=extra)
                with self.assertRaisesRegex(ValueError, "checkpoint|lightweight|scope"):
                    inspect(result, hash_bytes(result.read_bytes()))

    def test_duplicate_archive_and_size_budget_are_rejected_before_restore(self):
        restore = self.require(archive, "restore_archive")
        with self.assertWarns(UserWarning):
            result = self.stored_archive(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            restore(result, hash_bytes(result.read_bytes()))
        result = self.stored_archive()
        with patch.object(archive, "MAX_BYTES", 16), self.assertRaisesRegex(ValueError, "size"):
            restore(result, hash_bytes(result.read_bytes()))


if __name__ == "__main__":
    unittest.main()
