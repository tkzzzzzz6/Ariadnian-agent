"""Hash-bound lightweight evidence snapshots; restore only original Colab paths.

Checkpoint states travel through best_checkpoint, never through this archive.
The original bundle manifest and its complete file set remain immutable.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import uuid
import zipfile

from bundle import sha256


MAX_BYTES = 512 * 1024 * 1024
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_FILES = 20000
SCHEMA = "phase2-colab-archive-v1"
ROOT_PATTERN = r"/content/ariadne_paired_[a-z0-9][a-z0-9_-]{0,63}"
EXCLUDED_DIRS = frozenset({".venv", "venv", "__pycache__", "hf_cache", "weights", "model_weights"})
WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt"})


def _safe_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("unsafe archive member name")
    pure = PurePosixPath(name)
    if (pure.is_absolute() or ".." in pure.parts or pure.as_posix() != name
            or any(c in name for c in ("\\", ":", "\x00")) or name == "."
            or any(part.endswith((".", " ")) for part in pure.parts)):
        raise ValueError("unsafe archive member name: " + name)
    return pure


def _forbidden(path):
    for part in Path(path).parts:
        lowered = part.lower()
        if (lowered in {".git", ".ssh", "credentials", "credentials.json", "secrets.json",
                        "id_rsa", "id_ed25519", "token", "token.json"}
                or lowered == ".env" or lowered.startswith(".env.")):
            raise ValueError("forbidden secret transport path: " + part)


def _regular_file(path):
    path = Path(path).absolute()
    _forbidden(path)
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("symlink transport paths are forbidden")
    if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("required regular file missing: " + path.name)
    return path


def _files(root, *, exclude_checkpoints=False):
    root = Path(root).absolute()
    if any(parent.is_symlink() for parent in (root, *root.parents)):
        raise ValueError("symlink transport directory is forbidden")
    if not root.is_dir():
        raise ValueError("required directory missing: " + root.name)
    for parent, directories, filenames in os.walk(root, followlinks=False):
        for name in list(directories):
            candidate = Path(parent) / name
            if candidate.is_symlink():
                raise ValueError("symlink transport directory is forbidden")
            if name == "__pycache__" or (exclude_checkpoints and (name in EXCLUDED_DIRS or name.startswith("checkpoint-"))):
                directories.remove(name)
        for name in sorted(filenames):
            candidate = Path(parent) / name
            if exclude_checkpoints and candidate.suffix.lower() in WEIGHT_SUFFIXES:
                continue
            yield _regular_file(candidate)


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON manifest key")
        result[key] = value
    return result


def _json(data):
    return json.loads(data, object_pairs_hook=_no_duplicate_keys)


def _spec(path):
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def _validate_spec(spec):
    if (not isinstance(spec, dict) or type(spec.get("bytes")) is not int
            or not 0 <= spec["bytes"] <= MAX_FILE_BYTES
            or not re.fullmatch(r"[a-f0-9]{64}", spec.get("sha256", ""))):
        raise ValueError("invalid bounded file hash metadata")


def _validate_bundle(manifest):
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "colab-sft-bundle-v1"
            or not isinstance(manifest.get("files"), dict) or not manifest["files"]):
        raise ValueError("original bundle manifest is missing or invalid")
    for name, spec in manifest["files"].items():
        _safe_name(name)
        _forbidden(name)
        _validate_spec(spec)
        if not _lightweight(name):
            raise ValueError("original bundle contains checkpoint or non-lightweight model state")
        if name in {"bundle_manifest.json", "archive_manifest.json"}:
            raise ValueError("original bundle contains reserved manifest name")


def _lightweight(name):
    pure = PurePosixPath(name)
    return (pure.suffix.lower() not in WEIGHT_SUFFIXES
            and not any(part in EXCLUDED_DIRS or part.startswith("checkpoint-") for part in pure.parts))


def _verify_file(path, spec, label):
    _regular_file(path)
    _validate_spec(spec)
    if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
        raise ValueError(label + " hash/bytes changed: " + path.name)


def _snapshot_bytes(path):
    with _regular_file(path).open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("artifact exceeds bounded file size")
    return data


def _bytes_spec(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def archive_results(root):
    """Snapshot original transport plus evidence and lightweight paired outputs.

    A local CPU root may be snapshotted for inspection, but restoration always
    requires a valid original /content/ariadne_paired_* identity.
    """
    root = Path(root).absolute()
    manifest_path = _regular_file(root / "bundle_manifest.json")
    original_data = _snapshot_bytes(manifest_path)
    original = _json(original_data)
    _validate_bundle(original)
    entries = {"bundle_manifest.json": manifest_path}
    for name, spec in original["files"].items():
        path = root.joinpath(*_safe_name(name).parts)
        _verify_file(path, spec, "original bundle member")
        entries[name] = path
    dynamic = {}
    snapshot_bytes = len(original_data) + sum(spec["bytes"] for spec in original["files"].values())
    if len(entries) > MAX_FILES or snapshot_bytes > MAX_BYTES:
        raise ValueError("archive originals exceed bounded transport size")
    for relative in ("evidence", "experiments/ms_swift/.cache/paired"):
        directory = root / relative
        if directory.exists() or directory.is_symlink():
            for path in _files(directory, exclude_checkpoints=True):
                name = path.relative_to(root).as_posix()
                _safe_name(name)
                if name not in entries:
                    # A supervisor may still append its log while capture runs.
                    # Bind one bounded read, then hash and write those same bytes.
                    if (len(entries) + len(dynamic) + 1 > MAX_FILES
                            or snapshot_bytes + path.stat().st_size > MAX_BYTES):
                        raise ValueError("dynamic archive exceeds bounded snapshot size")
                    data = _snapshot_bytes(path)
                    snapshot_bytes += len(data)
                    if snapshot_bytes > MAX_BYTES:
                        raise ValueError("dynamic archive exceeds bounded snapshot size")
                    dynamic[name] = data
    files = {"bundle_manifest.json": _bytes_spec(original_data), **original["files"],
             **{name: _bytes_spec(data) for name, data in sorted(dynamic.items())}}
    if len(files) > MAX_FILES or sum(spec["bytes"] for spec in files.values()) > MAX_BYTES:
        raise ValueError("archive exceeds bounded transport size")
    for spec in files.values():
        _validate_spec(spec)
    manifest = {"schema_version": SCHEMA, "original_root": root.as_posix(),
                "original_bundle_manifest_sha256": files["bundle_manifest.json"]["sha256"],
                "files": files, "checkpoints_included": False,
                "checkpoint_policy": "Checkpoint directories, environments and model weights excluded; verify best separately."}
    output = root / ("phase2_artifacts_" + uuid.uuid4().hex + ".zip")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for name, path in sorted(entries.items()):
            # Original inputs/code remain immutable even if capture overlaps a
            # worker. Only dynamic evidence uses the single-read snapshot above.
            data = _snapshot_bytes(path)
            if len(data) != files[name]["bytes"] or hashlib.sha256(data).hexdigest() != files[name]["sha256"]:
                raise ValueError("artifact changed during archive creation: " + name)
            stream.writestr(name, data)
        for name, data in sorted(dynamic.items()):
            stream.writestr(name, data)
        stream.writestr("archive_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return output


def _validate_original_root(value):
    if not isinstance(value, str) or not re.fullmatch(ROOT_PATTERN, value):
        raise ValueError("archive original root is outside the owned Colab run namespace")


def _destination(original_root):
    _validate_original_root(original_root)
    path = Path(original_root)
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("archive original root has a symlink ancestor")
    return path


def _verify_member(stream, name, spec):
    _validate_spec(spec)
    if stream.getinfo(name).file_size != spec["bytes"]:
        raise ValueError("archive member bytes mismatch: " + name)
    value = hashlib.sha256()
    with stream.open(name) as member:
        for block in iter(lambda: member.read(1024 * 1024), b""):
            value.update(block)
    if value.hexdigest() != spec["sha256"]:
        raise ValueError("archive member hash mismatch: " + name)


@contextmanager
def _verified_archive(archive, expected_sha256):
    archive = _regular_file(archive)
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256 or "") or sha256(archive) != expected_sha256:
        raise ValueError("archive SHA256 mismatch")
    with zipfile.ZipFile(archive) as stream:
        infos = stream.infolist()
        names = [info.filename for info in infos]
        if (len(names) > MAX_FILES + 1 or len(set(names)) != len(names)
                or "archive_manifest.json" not in names or "bundle_manifest.json" not in names):
            raise ValueError("duplicate archive members or missing original manifests")
        if sum(info.file_size for info in infos) > MAX_BYTES:
            raise ValueError("archive exceeds bounded uncompressed size")
        for info in infos:
            _safe_name(info.filename)
            _forbidden(info.filename)
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if (file_type not in (0, stat.S_IFREG) or info.is_dir() or info.flag_bits & 1
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or info.file_size > MAX_FILE_BYTES):
                raise ValueError("unsafe non-regular or oversized archive member")
        if stream.getinfo("archive_manifest.json").file_size > 8 * 1024 * 1024:
            raise ValueError("archive manifest exceeds bounded size")
        manifest = _json(stream.read("archive_manifest.json"))
        if (not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA
                or not isinstance(manifest.get("files"), dict)
                or manifest.get("checkpoints_included") is not False):
            raise ValueError("unsupported lightweight archive schema")
        _validate_original_root(manifest.get("original_root"))
        files = manifest["files"]
        if set(files) != set(names) - {"archive_manifest.json"}:
            raise ValueError("archive contains unlisted or missing files")
        for name, spec in files.items():
            _verify_member(stream, name, spec)
        original_data = stream.read("bundle_manifest.json")
        if hashlib.sha256(original_data).hexdigest() != manifest.get("original_bundle_manifest_sha256"):
            raise ValueError("original bundle manifest hash mismatch")
        original = _json(original_data)
        _validate_bundle(original)
        for name, spec in original["files"].items():
            if name not in files or files[name] != spec:
                raise ValueError("original bundle file set is incomplete or changed: " + name)
        for name in set(files) - set(original["files"]) - {"bundle_manifest.json"}:
            if (not name.startswith(("evidence/", "experiments/ms_swift/.cache/paired/"))
                    or not _lightweight(name)):
                raise ValueError("dynamic archive scope contains checkpoint or non-lightweight files: " + name)
        yield stream, manifest


def inspect_archive(archive, expected_sha256):
    """Verify outer, original and dynamic hashes without restoring any file."""
    with _verified_archive(archive, expected_sha256) as (_, manifest):
        return manifest


def restore_archive(archive, expected_sha256):
    """Recreate a verified snapshot at its original path, never rewrite plans."""
    with _verified_archive(archive, expected_sha256) as (stream, manifest):
        root = _destination(manifest["original_root"])
        if root.exists() or root.is_symlink():
            raise ValueError("original run root already exists; restoration refuses overwrite")
        root.mkdir()
        for name in stream.namelist():
            target = root.joinpath(*_safe_name(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.open(name) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
        return root
