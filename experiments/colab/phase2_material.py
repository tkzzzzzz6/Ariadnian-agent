"""分离HF原字节材料与GitHub源码；传输完整性不授予训练准入。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import zipfile

from bundle import ASSET_NAMES, sha256
from paired_bundle import ROLES
import phase2_bundle
from phase2_archive import (MAX_BYTES, MAX_FILES, MAX_FILE_BYTES, _files, _forbidden,
                            _json, _regular_file, _safe_name, _validate_bundle, _validate_spec)


ASSET_ROOT = "experiments/ms_swift/.cache/model_assets/gemma4-e2b/"
SCORING_FILES = frozenset({"inputs/scoring/longbench_metrics.py", "inputs/scoring/ruler_metrics.py"})
SOURCE_METADATA = ("experiments/common/pyproject.toml", "experiments/common/README.md",
                   "experiments/ms_swift/pyproject.toml", "experiments/ms_swift/requirements-train.txt",
                   "experiments/ms_swift/gemma_eval/model_weights.lock.json")
HUB_METADATA = frozenset({"README.md", ".gitattributes"})
PROVENANCE_KEYS = frozenset({"code_repo", "code_revision", "dataset_repo", "dataset_revision",
                            "material_manifest_sha256", "model_revision"})
MODEL_REPO = 'google/gemma-4-E2B'
MODEL_REVISION = '433813a669639fd7eaa83155828e9000ed357d53'


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _bytes_spec(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _data_name(name):
    pure = _safe_name(name)
    _forbidden(pure)
    if name == "phase2_transport.json" or name in SCORING_FILES:
        return True
    if name.startswith(ASSET_ROOT):
        return name in {ASSET_ROOT + asset for asset in ASSET_NAMES}
    if pure.parts[0] == "inputs":
        if pure.suffix.lower() not in {".json", ".jsonl", ".html", ".txt", ".md"}:
            raise ValueError("unexpected executable or non-data material: " + name)
        return True
    return False


def _required_material():
    names = {"phase2_transport.json", "inputs/review/data.lock.json", "inputs/review/review_packet.lock.json",
             "inputs/evaluation/source.lock.json", "inputs/evaluation/confirmation.preseal.json",
             "inputs/regression/records.jsonl", "inputs/regression/eval_manifest.json"}
    # Phase2把旧平铺eval换成四个冻结分区和独立regression，不能要求已废弃的两条平铺路径。
    names.update("inputs/" + name for role, name in ROLES.items()
                 if role not in {"eval_records", "eval_manifest"})
    names.update(SCORING_FILES)
    names.update(ASSET_ROOT + asset for asset in ASSET_NAMES)
    for role in phase2_bundle.EVALUATION_COUNTS:
        names.update({"inputs/evaluation/" + role + "/records.jsonl",
                      "inputs/evaluation/" + role + "/eval_manifest.json"})
    return names


def _bounded_files(files):
    if (not isinstance(files, dict) or not files or len(files) > MAX_FILES
            or any(not isinstance(name, str) for name in files)):
        raise ValueError("material requires a bounded exact file manifest")
    for name, spec in files.items():
        if not _data_name(name):
            raise ValueError("non-data file in material manifest: " + name)
        _validate_spec(spec)
    if sum(spec["bytes"] for spec in files.values()) > MAX_BYTES:
        raise ValueError("material exceeds bounded total bytes")
    if not _required_material() <= set(files):
        raise ValueError("material missing required records, approval, assets or frozen evaluation files")


def _logical_material(files, read):
    # 外层清单完整不代表审核包完整；原锁引用的每份原文都必须随材料运输。
    for name, field in [('inputs/review/data.lock.json', 'artifacts'),
                        ('inputs/review/review_packet.lock.json', 'files'),
                        ('inputs/approval_evidence/delta_review.lock.json', 'files')]:
        if name not in files:
            if name.startswith('inputs/approval_evidence/'):
                continue
            raise ValueError('required review lock missing')
        lock = _json(read(name))
        references = lock.get(field)
        if not isinstance(references, dict) or not references:
            raise ValueError('review lock requires nonempty referenced files')
        parent = name.rsplit('/', 1)[0]
        for relative, expected in references.items():
            _safe_name(relative)
            target = parent + '/' + relative
            if target not in files or files[target]['sha256'] != expected:
                raise ValueError('review lock referenced file missing or changed: ' + target)
    approval = _json(read('inputs/approval.json'))
    if approval.get('schema_version') == 'phase2-human-approval-v1':
        delta = 'inputs/approval_evidence/delta_review.lock.json'
        if delta not in files or files[delta]['sha256'] != approval.get('delta_review_sha256'):
            raise ValueError('actual Phase2 approval requires the exact reviewed delta packet')
    lock = _json(read(ASSET_ROOT + 'model.lock.json'))
    if lock.get('repository') != MODEL_REPO or lock.get('revision') != MODEL_REVISION:
        raise ValueError('material model identity differs from the fixed Gemma revision')
    asset_files = lock.get('files', {})
    if set(asset_files) != set(ASSET_NAMES) - {'model.lock.json'}:
        raise ValueError('native model asset lock is incomplete')
    for name, expected in asset_files.items():
        if files.get(ASSET_ROOT + name) != expected:
            raise ValueError('native model asset file differs from its lock')


def _new_directory(path):
    path = Path(path).absolute()
    _forbidden(path)
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("symlink material or run directory forbidden")
    if path.exists():
        raise FileExistsError("preserve existing directory and choose a fresh path: " + path.name)
    return path


def _read_bound(path, spec):
    path = _regular_file(path)
    _validate_spec(spec)
    if path.stat().st_size != spec["bytes"]:
        raise ValueError("material/source bytes changed: " + path.name)
    data = path.read_bytes()
    if _bytes_spec(data) != spec:
        raise ValueError("material/source hash changed: " + path.name)
    return data


def build_material(bundle, output):
    """核对完整旧ZIP，再仅提取原字节材料；不复制旧训练源码或旧计划。"""
    bundle = _regular_file(bundle)
    output = _new_directory(output)
    with zipfile.ZipFile(bundle) as archive:
        members = archive.infolist()
        if (len(members) > MAX_FILES + 1 or len({item.filename for item in members}) != len(members)
                or "bundle_manifest.json" not in archive.namelist()):
            raise ValueError("duplicate, oversized or missing bundle manifest")
        for item in members:
            _safe_name(item.filename)
            _forbidden(item.filename)
            if (item.is_dir() or stat.S_ISLNK(item.external_attr >> 16)
                    or item.file_size > MAX_FILE_BYTES):
                raise ValueError("bundle contains nonregular or oversized member")
        original = _json(archive.read("bundle_manifest.json"))
        _validate_bundle(original)
        files = original["files"]
        if (set(archive.namelist()) != set(files) | {"bundle_manifest.json"}
                or sum(spec["bytes"] for spec in files.values()) > MAX_BYTES):
            raise ValueError("bundle actual file set or bounded bytes differ from manifest")
        selected = {}
        # 所有原成员都核对，防止只核验选中的材料而遗漏损坏的原输入。
        for name, spec in files.items():
            if archive.getinfo(name).file_size != spec["bytes"]:
                raise ValueError("bundle member bytes differ: " + name)
            data = archive.read(name)
            if _bytes_spec(data) != spec:
                raise ValueError("bundle member hash changed: " + name)
            if _data_name(name):
                selected[name] = spec
        _bounded_files(selected)
        _logical_material(selected, archive.read)
        manifest = {"schema_version": "phase2-hf-material-v1", "original_bundle_sha256": sha256(bundle),
                    "files": dict(sorted(selected.items())), "training_admission_granted": False,
                    "scope": "Exact internal data, review receipts, frozen benchmarks, inert assets and pinned scoring sources only."}
        output.mkdir(parents=True)
        for name, spec in sorted(selected.items()):
            data = archive.read(name)
            if _bytes_spec(data) != spec:
                raise ValueError("material member changed during extraction: " + name)
            target = output.joinpath(*_safe_name(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    (output / "material_manifest.json").write_bytes(_encoded(manifest))
    return output


def _inspect_material(material):
    material = Path(material).absolute()
    manifest_path = _regular_file(material / "material_manifest.json")
    if manifest_path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("material manifest exceeds bounded size")
    manifest_bytes = manifest_path.read_bytes()
    manifest = _json(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "phase2-hf-material-v1"
            or not isinstance(manifest.get("original_bundle_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", manifest.get("original_bundle_sha256", ""))):
        raise ValueError("invalid HF material manifest schema or original fingerprint")
    files = manifest.get("files")
    _bounded_files(files)
    actual = {}
    # local_dir下载器的元数据不属于输入；只跳过这个精确根路径，资产中的.cache仍受清单检查。
    for parent, directories, filenames in os.walk(material, followlinks=False):
        for name in list(directories):
            path = Path(parent) / name
            if path.is_symlink():
                raise ValueError("symlink material directory forbidden")
            if path.relative_to(material).as_posix() == ".cache/huggingface":
                directories.remove(name)
        for name in filenames:
            path = _regular_file(Path(parent) / name)
            actual[path.relative_to(material).as_posix()] = path
    expected = set(files) | {"material_manifest.json"}
    if set(actual) - HUB_METADATA != expected:
        raise ValueError("material actual exact file set differs from manifest")
    for name, spec in files.items():
        _read_bound(actual[name], spec)
    _logical_material(files, lambda name: _read_bound(actual[name], files[name]))
    return manifest, hashlib.sha256(manifest_bytes).hexdigest()


def _provenance(value, material_sha):
    required = {"code_repo", "code_revision", "dataset_repo", "dataset_revision"}
    if (not isinstance(value, dict) or not required <= set(value) or not set(value) <= PROVENANCE_KEYS
            or any(not isinstance(item, str) for item in value.values())):
        raise ValueError("explicit nonsecret Git/HF provenance required; unknown keys forbidden")
    if (not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", value["code_repo"])
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", value["dataset_repo"])
            or any(not re.fullmatch("[a-f0-9]{40}", value[key]) for key in ("code_revision", "dataset_revision"))
            or "model_revision" in value and value['model_revision'] != MODEL_REVISION
            or "material_manifest_sha256" in value and value["material_manifest_sha256"] != material_sha):
        raise ValueError("Git/HF provenance must bind exact safe repositories, full revisions and material hash")
    return {**value, "model_revision": MODEL_REVISION, "material_manifest_sha256": material_sha}


def _source_files(source, identity):
    source = Path(source).absolute()
    def git(*args):
        env={key:value for key,value in os.environ.items() if not key.startswith('GIT_CONFIG_')
             and key not in {'GH_TOKEN','GITHUB_TOKEN','HF_TOKEN'}}
        return subprocess.run(['git', '-C', str(source), *args], check=True, capture_output=True, timeout=60,env=env).stdout
    if (git('rev-parse', 'HEAD').decode().strip() != identity['code_revision']
            or git('remote', 'get-url', 'origin').decode().strip() != identity['code_repo']):
        raise ValueError('source Git HEAD/origin differs from provenance')
    # 枚举提交中的blob；Git忽略文件不能被冒认为该commit的源码。
    entries = {}
    required = set(SOURCE_METADATA) | {'experiments/colab/' + module + '.py' for module in phase2_bundle.COLAB_MODULES}
    for item in git('ls-tree', '-r', '-z', '--full-tree', identity['code_revision']).split(b'\0'):
        if not item:
            continue
        header, raw_name = item.split(b'\t', 1)
        mode, kind, oid = header.decode().split()
        name = raw_name.decode('utf-8')
        if name not in required and not (name.endswith('.py') and any(name.startswith(p + '/') for p in phase2_bundle.PACKAGES)):
            continue
        _safe_name(name)
        path = _regular_file(source / name)
        data = path.read_bytes()
        blob_sha = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if kind != 'blob' or mode not in {'100644', '100755'} or blob_sha != oid:
            raise ValueError('source file does not match the committed Git blob: ' + name)
        entries[name] = path
    if not required <= set(entries) or any(not any(n.startswith(p + '/') for n in entries) for p in phase2_bundle.PACKAGES):
        raise ValueError('committed source allowlist is incomplete')
    return entries


def materialize(source, material, destination, *, provenance, gpu_selection=None):
    """已核验Git checkout与HF材料组合为全新run；训练仍走原独立准入门。"""
    source, material = Path(source).absolute(), Path(material).absolute()
    destination = _new_directory(destination)
    manifest, material_sha = _inspect_material(material)
    identity = _provenance(provenance, material_sha)
    sources = _source_files(source, identity)
    weights = _json(_regular_file(source / 'experiments/ms_swift/gemma_eval/model_weights.lock.json').read_bytes())
    if weights.get('repository') != MODEL_REPO or weights.get('revision') != MODEL_REVISION:
        raise ValueError('committed weights lock differs from the fixed model identity')
    entries = {name: path for name, path in sources.items()}
    for name in manifest["files"]:
        if name in entries:
            raise ValueError("source/material namespace collision")
        entries[name] = material.joinpath(*_safe_name(name).parts)
    entries["material_manifest.json"] = material / "material_manifest.json"
    files = dict(manifest["files"])
    for name, path in sources.items():
        path = _regular_file(path)
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("source file exceeds bounded size")
        files[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    files["material_manifest.json"] = {"sha256": material_sha,
        "bytes": (material / "material_manifest.json").stat().st_size}
    receipt = {"schema_version": "phase2-input-provenance-v1", **identity,
               "original_bundle_sha256": manifest["original_bundle_sha256"],
               "code_files": {name: files[name] for name in sorted(sources)},
               "data_admission": "Download/materialization is not approval; original cpt admission remains required."}
    provenance_bytes = _encoded(receipt)
    files["evidence/input_provenance.json"] = _bytes_spec(provenance_bytes)
    selection_bytes = None
    if gpu_selection is not None:
        from hardware_profile import encoded_selection
        selection_bytes = encoded_selection(gpu_selection)
        files['evidence/gpu_selection.json'] = _bytes_spec(selection_bytes)
    transport = {"schema_version": "colab-sft-bundle-v1", "experiment": "paired-phase2-v1",
                 "resource_only": False, "files": dict(sorted(files.items())),
                 "scope": "Pinned Git source plus exact private HF material; no credentials or model weights.",
                 "data_admission": "Transport is not approval. Each arm must independently pass cpt training admission."}
    _validate_bundle(transport)
    if len(files) > MAX_FILES or sum(spec["bytes"] for spec in files.values()) > MAX_BYTES:
        raise ValueError("materialized run exceeds bounded file/byte budget")
    for name, path in sorted(entries.items()):
        _read_bound(path, files[name])
    destination.mkdir(parents=True)
    for name, path in sorted(entries.items()):
        data = _read_bound(path, files[name])
        target = destination.joinpath(*_safe_name(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (destination / "evidence").mkdir(exist_ok=True)
    (destination / "evidence/input_provenance.json").write_bytes(provenance_bytes)
    if selection_bytes is not None:
        (destination / 'evidence/gpu_selection.json').write_bytes(selection_bytes)
    transport_bytes = _encoded(transport)
    (destination / "bundle_manifest.json").write_bytes(transport_bytes)
    transport_sha = hashlib.sha256(transport_bytes).hexdigest()
    return {"root": str(destination), "manifest_sha256": transport_sha,
            "material_manifest_sha256": material_sha, "input_identity_sha256": transport_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = build_material(args.bundle, args.output)
    print(json.dumps({"material": str(output), "manifest_sha256": sha256(output / "material_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
