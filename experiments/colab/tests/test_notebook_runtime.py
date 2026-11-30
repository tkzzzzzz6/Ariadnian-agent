"""版本守卫与真实子进程边界；不启动GPU或访问用户令牌。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
import zipfile
import shutil
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def config(**changes):
    return {"code_repo": "https://github.com/example/experiment.git", "code_revision": "a" * 40,
        "dataset_repo": "example/internal", "dataset_revision": "b" * 40,
        "material_manifest_sha256": "c" * 64, "model_revision": "433813a669639fd7eaa83155828e9000ed357d53",
        "mode": "l4_test", "expected_gpu": "L4", **changes}


class NotebookRuntimeTests(unittest.TestCase):
    def test_mutable_revision_secret_fields_and_other_models_are_rejected(self):
        from notebook_runtime import validate_release
        for changes in [{"code_revision": "main"}, {"dataset_revision": "latest"}, {"hf_token": "never-save"},
                        {"model_revision": "d" * 40}, {"code_repo": "https://user:secret@github.com/x/y.git"},
                        {"dataset_repo": "../other"}, {"mode": "l4_test", "expected_gpu": "A100"}]:
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                validate_release(config(**changes))

    def test_sft_requires_exact_calibration_before_network_or_start(self):
        from notebook_runtime import prepare
        with patch("subprocess.run") as commands:
            with self.assertRaisesRegex(ValueError, "calibration|校准"):
                prepare(config(mode="sft"))
        self.assertFalse(commands.called)

    def test_git_commit_mismatch_and_dirty_checkout_are_refused(self):
        from notebook_runtime import verify_source
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)
            def git(*args):
                return subprocess.run(["git", "-C", str(source), *args], check=True, capture_output=True, text=True,
                    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')}).stdout.strip()
            git("init");git("remote", "add", "origin", "https://github.com/example/experiment.git")
            (source/"code.py").write_text("value=1\n")
            git("add", "code.py");git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture")
            revision=git("rev-parse", "HEAD")
            release=config(code_revision=revision, source_dir=str(source))
            self.assertEqual(verify_source(release), source)
            with self.assertRaises(ValueError):verify_source({**release,"code_revision":"e"*40})
            (source/"code.py").write_text("value=2\n")
            with self.assertRaises(ValueError):verify_source(release)

    def session(self, directory, **changes):
        root=Path(directory)/"ariadne_paired_fixture"; (root/"evidence").mkdir(parents=True)
        driver=root/"driver.py"
        driver.write_text("import os,json,sys\nfrom pathlib import Path\np=Path(__file__).parent/'evidence'\n"
            "(p/'observed.json').write_text(json.dumps({'argv':sys.argv[1:],'sensitive_present':any(os.environ.get(k) for k in ['HF_TOKEN','GH_TOKEN','GITHUB_TOKEN'])}))\n"
            "(p/'tmux_start.json').write_text(json.dumps({'status':'started','expected_gpu':'L4','session':'ariadne-phase2-fixture'}))\n")
        manifest={"schema_version":"colab-sft-bundle-v1","files":{"driver.py":{
            "bytes":driver.stat().st_size,"sha256":hashlib.sha256(driver.read_bytes()).hexdigest()}}}
        (root/"bundle_manifest.json").write_text(json.dumps(manifest))
        identity=hashlib.sha256((root/"bundle_manifest.json").read_bytes()).hexdigest()
        session={"run_id":"fixture","root":root,"drive_run":Path(directory)/"drive/fixture", "driver":driver,
            "release":config(sha256=identity,**changes),"resumed":False}
        stored={**session,"root":str(root),"drive_run":str(session['drive_run']),"driver":str(driver)}
        stored.pop('resumed')
        (root/"evidence/notebook_session.json").write_text(json.dumps(stored))
        return session

    def test_start_uses_real_child_but_never_passes_hf_or_github_tokens(self):
        from notebook_runtime import start
        with tempfile.TemporaryDirectory() as tmp, patch("shutil.which",return_value="tmux"), \
                patch.dict(os.environ,{"HF_TOKEN":"private-value","GH_TOKEN":"private-gh","GITHUB_TOKEN":"private-gh"}):
            session=self.session(tmp)
            self.assertEqual(start(session)['status'],'started')
            result=json.loads((session['root']/"evidence/observed.json").read_text())
            self.assertFalse(result['sensitive_present'])
            self.assertIn('l4_test',result['argv']);self.assertIn('L4',result['argv'])
            with self.assertRaises(ValueError):start(session)

    def test_changed_bound_source_prevents_start_without_creating_child_output(self):
        from notebook_runtime import start
        with tempfile.TemporaryDirectory() as tmp:
            session=self.session(tmp);session['driver'].write_text('raise SystemExit(0)')
            with self.assertRaises(ValueError):start(session)
            self.assertFalse((session['root']/"evidence/observed.json").exists())

    def test_start_cannot_replace_the_calibration_bound_during_preparation(self):
        from notebook_runtime import start
        with tempfile.TemporaryDirectory() as tmp,patch('shutil.which',return_value='tmux'):
            session=self.session(tmp,mode='sft',calibration_run='MyDrive/Ariadne/experiments/calibration_a',calibration_sha256='a'*64)
            with self.assertRaises(ValueError):
                start(session,calibration_run='MyDrive/Ariadne/experiments/calibration_b',calibration_sha256='b'*64)
            self.assertFalse((session['root']/'evidence/observed.json').exists())

    def test_fresh_prepare_never_attributes_unverified_offline_cache_to_a_hub_commit(self):
        from notebook_runtime import download_material
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'inputs').mkdir();(root/'inputs/test.json').write_bytes(b'{}')
            manifest={'schema_version':'phase2-hf-material-v1','files':{'inputs/test.json':{'bytes':2,'sha256':hashlib.sha256(b'{}').hexdigest()}}}
            data=json.dumps(manifest).encode();(root/'material_manifest.json').write_bytes(data)
            release=config(dataset_repo='example/never-published-test',dataset_revision='1'*40,
                material_manifest_sha256=hashlib.sha256(data).hexdigest())
            with patch.dict(os.environ,{'HF_HUB_OFFLINE':'1'}),patch('huggingface_hub.constants.HF_HUB_OFFLINE',True):
                with self.assertRaises(ValueError):download_material(release,root)

    def test_hf_manifest_hash_is_checked_before_any_payload_download(self):
        from notebook_runtime import download_material
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=[]
            def downloaded(**kwargs):
                calls.append(kwargs);target=Path(kwargs['local_dir']);target.mkdir(exist_ok=True)
                (target/'material_manifest.json').write_text('{"files":{}}')
                return str(target)
            info=SimpleNamespace(id='example/internal',sha='b'*40,siblings=[])
            with patch('huggingface_hub.HfApi.repo_info',return_value=info),patch('huggingface_hub.hf_hub_download',side_effect=downloaded):
                with self.assertRaises(ValueError):download_material(config(),root/'material',hf_token='private-test')
            self.assertEqual(len(calls),1)
            self.assertEqual(calls[0]['filename'],'material_manifest.json')
            self.assertTrue(calls[0]['force_download'])
            self.assertFalse(any(p.name=='notebook_session.json' for p in root.rglob('*')))

    def test_actual_material_prepare_and_resume_preserve_approval_and_do_not_start_training(self):
        self.actual_material_prepare_and_resume()

    def test_actual_auto_material_prepare_binds_original_gpu_and_resume_only_observes(self):
        self.actual_material_prepare_and_resume(automatic=True)

    def actual_material_prepare_and_resume(self, *, automatic=False):
        import notebook_runtime as runtime
        from test_phase2_material import Phase2MaterialTests
        from phase2_material import build_material
        fixture=Phase2MaterialTests();fixture.setUp()
        self.addCleanup(fixture.tearDown)
        source,archive,entries=fixture.fixture()
        rows=[{'id':str(i),'split':'train' if i<128 else 'dev','source_document_ids':['source'],
               'messages':[{'role':'user','content':'<source_excerpts>Context</source_excerpts>\n\nQuestion: Q'+str(i)},
                           {'role':'assistant','content':'A'+str(i)}]} for i in range(160)]
        review={'decision':'approved','license_decision':'approved','reviewer_type':'human',
                'reviewer':'unit-fixture','reason':'Authored test fixture only','license_evidence':'unit-fixture'}
        names={'short_records.jsonl':rows,'long_records.jsonl':rows,'sources.jsonl':[{'id':'source'}],
               'short_reviews.jsonl':[{**review,'record_id':str(i)} for i in range(160)],
               'long_reviews.jsonl':[{**review,'record_id':str(i)} for i in range(160)],
               'source_reviews.jsonl':[{**review,'source_document_id':'source'}]}
        for name,records in names.items():
            entries['inputs/'+name]=(''.join(json.dumps(r)+'\n' for r in records)).encode()
        approval={'schema_version':'phase2-human-approval-v1','scope':'internal_sft_only','reviewer_type':'human',
                  'user_statement':'Authored unit fixture, not a real admission receipt',
                  'files':{name:hashlib.sha256(entries['inputs/'+name]).hexdigest() for name in names}}
        entries['inputs/approval.json']=json.dumps(approval).encode()
        delta=json.dumps({'files':{'index.html':hashlib.sha256(b'unit review').hexdigest()}}).encode()
        entries['inputs/approval_evidence/index.html']=b'unit review'
        entries['inputs/approval_evidence/delta_review.lock.json']=delta
        approval['delta_review_sha256']=hashlib.sha256(delta).hexdigest()
        entries['inputs/approval.json']=json.dumps(approval).encode()
        manifest={'schema_version':'colab-sft-bundle-v1','files':{name:{'sha256':hashlib.sha256(data).hexdigest(),
                    'bytes':len(data)} for name,data in entries.items()}}
        with zipfile.ZipFile(archive,'w') as output:
            for name,data in entries.items():output.writestr(name,data)
            output.writestr('bundle_manifest.json',json.dumps(manifest))
        material=build_material(archive,fixture.base/'material')
        def git(*args):
            return subprocess.run(['git','-C',str(source),*args],check=True,capture_output=True,text=True,
                env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')}).stdout.strip()
        git('remote','set-url','origin','https://github.com/example/experiment.git')
        release=config(code_revision=git('rev-parse','HEAD'),source_dir=str(source),
            material_manifest_sha256=hashlib.sha256((material/'material_manifest.json').read_bytes()).hexdigest())
        options={}
        if automatic:
            from test_auto_pilot import selection
            release.update(mode='pilot',expected_gpu='auto')
            options['gpu_selection']=selection()
        def fetch(**kwargs):
            shutil.copytree(material,kwargs['local_dir'],dirs_exist_ok=True)
            return kwargs['local_dir']
        info=SimpleNamespace(id=release['dataset_repo'],sha=release['dataset_revision'],siblings=[
            SimpleNamespace(rfilename=name) for name in json.loads((material/'material_manifest.json').read_text())['files']]+[SimpleNamespace(rfilename='material_manifest.json')])
        hardware = patch('hardware_profile.read_gpu',return_value=options.get('gpu_selection',{}).get('observed'))
        with hardware, patch('os.path.ismount',return_value=True),patch('huggingface_hub.snapshot_download',side_effect=fetch), \
                patch('huggingface_hub.hf_hub_download',side_effect=fetch),patch('huggingface_hub.HfApi.repo_info',return_value=info):
            session=runtime.prepare(release,hf_token='unit-private-value',content_root=fixture.base/'content',**options)
        if automatic:
            chosen=session['root']/'evidence/gpu_selection.json'
            self.assertEqual(json.loads(chosen.read_text(encoding='utf-8')),options['gpu_selection'])
            self.assertIn('evidence/gpu_selection.json',json.loads((session['root']/'bundle_manifest.json').read_text())['files'])
        self.assertFalse((session['root']/'evidence/tmux_start.json').exists())
        self.assertEqual((session['root']/'inputs/approval.json').read_bytes(),entries['inputs/approval.json'])
        saved=(session['root']/'evidence/notebook_session.json').read_text()
        self.assertNotIn('unit-private-value',saved)
        from phase2_job import claim_runtime
        claim_runtime(session['root'],session['drive_run'],fixture.base/'content/.ariadne_phase2_owner.json')
        session['drive_run'].mkdir(parents=True)
        (session['drive_run']/'OWNER.json').write_text(json.dumps({'run_id':session['run_id'],
            'bundle_manifest_sha256':session['release']['sha256']}))
        observed={**options['gpu_selection']['observed'],'free_mib':100} if automatic else None
        with patch('hardware_profile.read_gpu',return_value=observed),patch('os.path.ismount',return_value=True),patch('huggingface_hub.snapshot_download',side_effect=AssertionError('resume must not redownload')):
            resumed=runtime.prepare(release,resume_run_id=session['run_id'],content_root=fixture.base/'content')
        self.assertTrue(resumed['resumed']);self.assertEqual(resumed['root'],session['root'])
        self.assertFalse((session['root']/'evidence/tmux_start.json').exists())
