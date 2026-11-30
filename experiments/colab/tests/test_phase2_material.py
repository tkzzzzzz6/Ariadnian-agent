"""真实文件验证HF材料只含原字节数据，并继续受原run清单约束。"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase2_bundle
from bundle import ASSET_NAMES
from paired_bundle import ROLES
from paired_job import verify_bundle
from phase2_archive import archive_results, inspect_archive


def load_material():
    path = Path(__file__).resolve().parents[1] / "phase2_material.py"
    if not path.exists():
        return SimpleNamespace()
    spec = importlib.util.spec_from_file_location("phase2_material", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(root, name, data=b"{}\n"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class Phase2MaterialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.module = load_material()

    def tearDown(self):
        self.temp.cleanup()

    def require(self, name):
        result = getattr(self.module, name, None)
        self.assertTrue(callable(result), "missing material transport API: " + name)
        return result

    def fixture(self, *, extra=None, missing=None, bad_hash=False, symlink=None):
        source = self.base / "source"
        entries = {}
        for package in phase2_bundle.PACKAGES:
            path = put(source, package + "/__init__.py", b"# actual source fixture\n")
            entries[path.relative_to(source).as_posix()] = path.read_bytes()
        for name in phase2_bundle.COLAB_MODULES:
            path = put(source, "experiments/colab/" + name + ".py", b"# source module fixture\n")
            entries[path.relative_to(source).as_posix()] = path.read_bytes()
        for name in ("experiments/common/pyproject.toml", "experiments/common/README.md",
                     "experiments/ms_swift/pyproject.toml", "experiments/ms_swift/requirements-train.txt",
                     "experiments/ms_swift/gemma_eval/model_weights.lock.json"):
            entries[name] = put(source, name).read_bytes()
        for name in ASSET_NAMES:
            entries["experiments/ms_swift/.cache/model_assets/gemma4-e2b/" + name] = b'{"inert":true}\n'
        for name in {name for role, name in ROLES.items() if role not in {"eval_records", "eval_manifest"}}:
            entries["inputs/" + name] = b'{"fixed":"original\\r\\nbytes"}\n'
        entries.update({
            "phase2_transport.json": b'{"schema_version":"phase2-colab-transport-v1"}\n',
            "inputs/review/data.lock.json": b'{"artifacts":{}}\n',
            "inputs/review/review_packet.lock.json": b'{"files":{}}\n',
            "inputs/review/index.html": b"<p>original approval page</p>\r\n",
            "inputs/evaluation/source.lock.json": b"{}\n",
            "inputs/evaluation/confirmation.preseal.json": b"{}\n",
            "inputs/regression/records.jsonl": b'{"id":"frozen"}\n',
            "inputs/regression/eval_manifest.json": b"{}\n",
            "inputs/scoring/longbench_metrics.py": b"# official pinned longbench\n",
            "inputs/scoring/ruler_metrics.py": b"# official pinned ruler\n",
        })
        for role in phase2_bundle.EVALUATION_COUNTS:
            entries["inputs/evaluation/" + role + "/records.jsonl"] = b'{"id":"' + role.encode() + b'"}\n'
            entries["inputs/evaluation/" + role + "/eval_manifest.json"] = b"{}\n"
        entries['inputs/review/data.lock.json']=json.dumps({'artifacts':{'index.html':digest(entries['inputs/review/index.html'])}}).encode()
        entries['inputs/review/review_packet.lock.json']=json.dumps({'files':{'index.html':digest(entries['inputs/review/index.html']),
            'data.lock.json':digest(entries['inputs/review/data.lock.json'])}}).encode()
        assets='experiments/ms_swift/.cache/model_assets/gemma4-e2b/'
        entries[assets+'model.lock.json']=json.dumps({'repository':'google/gemma-4-E2B',
            'revision':'433813a669639fd7eaa83155828e9000ed357d53','files':{
                name:{'bytes':len(entries[assets+name]),'sha256':digest(entries[assets+name])}
                for name in ASSET_NAMES if name!='model.lock.json'}}).encode()
        weights='experiments/ms_swift/gemma_eval/model_weights.lock.json'
        entries[weights]=put(source,weights,json.dumps({'repository':'google/gemma-4-E2B',
            'revision':'433813a669639fd7eaa83155828e9000ed357d53'}).encode()).read_bytes()
        if extra:
            entries.update(extra)
        if missing:
            entries.pop(missing)
        manifest = {"schema_version": "colab-sft-bundle-v1", "experiment": "paired-phase2-v1",
            "files": {name: {"sha256": digest(data), "bytes": len(data)} for name, data in entries.items()}}
        if bad_hash:
            manifest["files"]["inputs/short_records.jsonl"]["sha256"] = "f" * 64
        archive = self.base / "input.zip"
        with zipfile.ZipFile(archive, "x") as output:
            for name, data in entries.items():
                if name == symlink:
                    info = zipfile.ZipInfo(name)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    output.writestr(info, data)
                else:
                    output.writestr(name, data)
            output.writestr("bundle_manifest.json", json.dumps(manifest))
        put(source,'.gitignore',b'local_settings.py\n.env\n__pycache__/\n')
        self.git(source,'init');self.git(source,'remote','add','origin','https://github.com/example/project.git')
        self.commit_source(source)
        return source, archive, entries

    def git(self,source,*args):
        result=subprocess.run(['git','-C',str(source),*args],capture_output=True,text=True,
            env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')})
        self.assertEqual(result.returncode,0,result.stderr)
        return result.stdout.strip()

    def commit_source(self,source):
        self.git(source,'add','-A')
        self.git(source,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','--allow-empty','-m','fixture')

    def provenance(self):
        return {"code_repo": "https://github.com/example/project.git", "code_revision": self.git(self.base/'source','rev-parse','HEAD'),
                "dataset_repo": "example/private-material", "dataset_revision": "b" * 40}

    def test_ignored_local_python_is_never_recorded_as_committed_source(self):
        source,archive,_=self.fixture()
        put(source,'.gitignore',b'local_settings.py\n')
        def git(*args):
            return self.git(source,*args)
        self.commit_source(source)
        put(source,'experiments/ms_swift/cpt/local_settings.py',b'LOCAL_ONLY = True\n')
        self.assertEqual(git('status','--porcelain'),'')
        material=self.require('build_material')(archive,self.base/'material')
        destination=self.base/'run'
        self.require('materialize')(source,material,destination,provenance={**self.provenance(),'code_revision':git('rev-parse','HEAD')})
        self.assertFalse((destination/'experiments/ms_swift/cpt/local_settings.py').exists())

    def test_review_lock_references_cannot_be_dropped_from_both_outer_manifest_and_payload(self):
        source,archive,entries=self.fixture()
        entries['inputs/review/review_packet.lock.json']=json.dumps({'files':{'index.html':digest(entries['inputs/review/index.html'])}}).encode()
        entries.pop('inputs/review/index.html')
        with zipfile.ZipFile(archive,'w') as output:
            for name,data in entries.items():output.writestr(name,data)
            output.writestr('bundle_manifest.json',json.dumps({'schema_version':'colab-sft-bundle-v1','files':{
                name:{'sha256':digest(data),'bytes':len(data)} for name,data in entries.items()}}))
        with self.assertRaises(ValueError):self.require('build_material')(archive,self.base/'material')

    def test_material_model_revision_must_match_the_fixed_release(self):
        source,archive,_=self.fixture();material=self.require('build_material')(archive,self.base/'material')
        name='experiments/ms_swift/.cache/model_assets/gemma4-e2b/model.lock.json'
        raw=json.dumps({'repository':'google/gemma-4-E2B','revision':'d'*40,'files':{}}).encode()
        (material/name).write_bytes(raw)
        path=material/'material_manifest.json';manifest=json.loads(path.read_text())
        manifest['files'][name]={'sha256':digest(raw),'bytes':len(raw)};path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):self.require('materialize')(source,material,self.base/'run',provenance=self.provenance())

    def test_committed_weights_revision_cannot_disagree_with_native_assets(self):
        source,archive,_=self.fixture();material=self.require('build_material')(archive,self.base/'material')
        put(source,'experiments/ms_swift/gemma_eval/model_weights.lock.json',
            json.dumps({'repository':'google/gemma-4-E2B','revision':'d'*40}).encode())
        self.commit_source(source)
        with self.assertRaises(ValueError):self.require('materialize')(source,material,self.base/'run',provenance=self.provenance())
        self.assertFalse((self.base/'run').exists())

    def test_material_keeps_original_data_assets_and_exact_official_scoring_only(self):
        source, archive, entries = self.fixture()
        output = self.require("build_material")(archive, self.base / "material")
        manifest = json.loads((output / "material_manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], "phase2-hf-material-v1")
        self.assertEqual(manifest["original_bundle_sha256"], digest(archive.read_bytes()))
        self.assertNotIn("experiments/colab/phase2_job.py", manifest["files"])
        self.assertFalse((output / "experiments/colab").exists())
        self.assertEqual((output / "inputs/review/index.html").read_bytes(), b"<p>original approval page</p>\r\n")
        self.assertEqual((output / "inputs/scoring/ruler_metrics.py").read_bytes(), b"# official pinned ruler\n")
        for name, spec in manifest["files"].items():
            self.assertEqual((output / name).read_bytes(), entries[name])
            self.assertEqual(spec, {"sha256": digest(entries[name]), "bytes": len(entries[name])})

    def test_materialize_uses_new_code_with_exact_data_and_archive_compatible_manifest(self):
        source, archive, entries = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        put(source, "experiments/colab/phase2_job.py", b"# new published source, not old zip\n")
        put(source, ".git/not-transported", b"not copied")
        put(source, "backend/.env", b"not copied")
        self.commit_source(source)
        destination = self.base / "ariadne_paired_fixture"
        receipt = self.require("materialize")(source, material, destination, provenance=self.provenance())
        manifest = verify_bundle(destination)
        self.assertEqual(manifest["experiment"], "paired-phase2-v1")
        self.assertEqual((destination / "experiments/colab/phase2_job.py").read_bytes(), b"# new published source, not old zip\n")
        self.assertEqual((destination / "inputs/approval.json").read_bytes(), entries["inputs/approval.json"])
        self.assertEqual(receipt["manifest_sha256"], digest((destination / "bundle_manifest.json").read_bytes()))
        self.assertEqual(receipt["input_identity_sha256"], receipt["manifest_sha256"])
        evidence = json.loads((destination / "evidence/input_provenance.json").read_text())
        self.assertEqual(evidence["code_revision"], self.git(source,'rev-parse','HEAD'))
        self.assertEqual(evidence["dataset_revision"], "b" * 40)
        self.assertFalse((destination / ".git").exists())
        self.assertFalse((destination / "backend").exists())
        snapshot = archive_results(destination)
        with zipfile.ZipFile(snapshot) as stream:
            restored = json.loads(stream.read("archive_manifest.json"))
            self.assertEqual(restored["files"]["inputs/approval.json"]["sha256"], digest(entries["inputs/approval.json"]))
            self.assertEqual(stream.read("inputs/approval.json"), entries["inputs/approval.json"])
        # CPU准备包可封存，但真正恢复仍要求原Colab命名空间，不放松该守卫。
        with self.assertRaisesRegex(ValueError, "original root"):
            inspect_archive(snapshot, digest(snapshot.read_bytes()))

    def test_only_exact_hub_local_metadata_is_excluded(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        put(material, ".cache/huggingface/download/inputs/approval.json.metadata", b"download metadata")
        put(material, "README.md", b"private dataset card")
        put(material, ".gitattributes", b"*.jsonl filter=lfs\n")
        destination = self.base / "metadata_run"
        self.require("materialize")(source, material, destination, provenance=self.provenance())
        self.assertFalse((destination / ".cache").exists())
        self.assertFalse((destination / "README.md").exists())
        put(material, ".cache/other/hidden.json", b"unexpected")
        with self.assertRaises(ValueError):
            self.require("materialize")(source, material, self.base / "invalid", provenance=self.provenance())

    def test_material_cannot_change_between_validation_and_copy(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        actual_sources = self.module._source_files
        def changed_material(source, identity):
            result = actual_sources(source, identity)
            (material / "inputs/long_records.jsonl").write_bytes(b"changed after validation")
            return result
        with patch.object(self.module, "_source_files", side_effect=changed_material):
            with self.assertRaises(ValueError):
                self.require("materialize")(source, material, self.base / "changed", provenance=self.provenance())

    def test_refuses_bound_secret_executable_path_hash_and_missing_approval_before_output(self):
        cases = [
            {"extra": {"inputs/.env": b"never export"}},
            {"extra": {"inputs/unreviewed.py": b"print('bad')"}},
            {"extra": {"inputs/run.sh": b"echo bad"}},
            {"extra": {"inputs/../outside.json": b"{}"}},
            {"extra": {"inputs/weights.safetensors": b"model"}},
            {"bad_hash": True},
            {"missing": "inputs/approval.json"},
            {"symlink": "inputs/sources.jsonl"},
        ]
        for index, options in enumerate(cases):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as temp:
                original = self.base
                self.base = Path(temp)
                _, archive, _ = self.fixture(**options)
                output = self.base / "material"
                with self.assertRaises((ValueError, OSError)):
                    self.require("build_material")(archive, output)
                self.assertFalse(output.exists())
                self.base = original

    def test_changed_missing_extra_or_symlink_material_never_creates_run(self):
        for mutation in ("changed", "missing", "extra", "manifest_path", "symlink"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                original = self.base
                self.base = Path(temp)
                source, archive, _ = self.fixture()
                material = self.require("build_material")(archive, self.base / "material")
                if mutation == "changed":
                    (material / "inputs/long_records.jsonl").write_bytes(b"changed")
                elif mutation == "missing":
                    (material / "inputs/approval.json").unlink()
                elif mutation == "extra":
                    put(material, "inputs/hidden.py", b"bad")
                elif mutation == "manifest_path":
                    path = material / "material_manifest.json"
                    value = json.loads(path.read_text())
                    value["files"]["inputs/../escape"] = {"sha256": "a" * 64, "bytes": 1}
                    path.write_text(json.dumps(value))
                else:
                    target = material / "inputs/sources.jsonl"
                    target.unlink()
                    try:
                        target.symlink_to(material / "inputs/approval.json")
                    except OSError:
                        self.base = original
                        continue
                destination = self.base / "run"
                with self.assertRaises((ValueError, OSError)):
                    self.require("materialize")(source, material, destination, provenance=self.provenance())
                self.assertFalse(destination.exists())
                self.base = original

    def test_existing_destination_and_secret_provenance_are_rejected(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        destination = self.base / "existing"
        destination.mkdir()
        original = put(destination, "keep.txt", b"keep")
        with self.assertRaises((ValueError, FileExistsError)):
            self.require("materialize")(source, material, destination, provenance=self.provenance())
        self.assertEqual(original.read_bytes(), b"keep")
        for key in ("HF_TOKEN", "GH_TOKEN", "token"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.require("materialize")(source, material, self.base / "new", provenance={**self.provenance(), key: "never-save"})
        self.assertFalse((self.base / "new").exists())

    def test_provenance_must_bind_full_revisions_safe_repos_and_actual_material_hash(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        cases = [
            {"code_revision": "main"}, {"dataset_revision": "b" * 7},
            {"code_repo": "https://secret@github.com/example/project.git"},
            {"code_repo": "https://github.com/example/project.git?token=secret"},
            {"dataset_repo": "../outside"},
            {"material_manifest_sha256": "f" * 64},
            {"model_revision": "main"},
        ]
        for mutation in cases:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.require("materialize")(source, material, self.base / "bad", provenance={**self.provenance(), **mutation})
        self.assertFalse((self.base / "bad").exists())

    def test_duplicate_or_unlisted_zip_members_and_missing_source_are_rejected(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        (source / "experiments/colab/phase2_job.py").unlink()
        with self.assertRaises((ValueError, OSError)):
            self.require("materialize")(source, material, self.base / "no_source", provenance=self.provenance())
        with zipfile.ZipFile(archive, "a") as stream:
            stream.writestr("unlisted.json", b"{}")
        with self.assertRaises(ValueError):
            self.require("build_material")(archive, self.base / "unlisted")
        duplicate = self.base / "duplicate.zip"
        with zipfile.ZipFile(duplicate, "w") as stream:
            stream.writestr("bundle_manifest.json", b"{}")
            with self.assertWarns(UserWarning):
                stream.writestr("bundle_manifest.json", b"{}")
        with self.assertRaises(ValueError):
            self.require("build_material")(duplicate, self.base / "duplicate")

    def test_malformed_material_manifest_fails_as_validation_before_run_creation(self):
        source, archive, _ = self.fixture()
        material = self.require("build_material")(archive, self.base / "material")
        path = material / "material_manifest.json"
        for value in [[], {"schema_version": "phase2-hf-material-v1", "original_bundle_sha256": 7}]:
            with self.subTest(value=value):
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    self.require("materialize")(source, material, self.base / "malformed", provenance=self.provenance())
        self.assertFalse((self.base / "malformed").exists())


