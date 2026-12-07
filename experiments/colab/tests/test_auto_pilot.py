"""自动试跑仍消费原准入、固定阶段与字节绑定的硬件选择。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def selection():
    import hardware_profile as gpu
    return gpu.recommend_gpu({'index': 0, 'name': 'NVIDIA L4', 'uuid': 'GPU-12345678-1234-1234-1234-123456789012',
        'total_mib': 23034, 'free_mib': 22500, 'compute_capability': [8, 9],
        'mig_mode': 'N/A', 'observed_at': '2026-11-30T00:00:00+00:00'})


class AutoPilotTests(unittest.TestCase):
    def test_recommended_parameters_match_the_real_native_pilot_recipe(self):
        from paired_job import paired_recipe
        chosen=selection()['recipe']
        actual=paired_recipe(8)
        self.assertEqual(chosen['method'],actual['method'])
        for key in set(chosen)-{'method','dev_records'}:
            self.assertEqual(chosen[key],actual['parameters'][key],key)

    def test_pilot_accepts_concrete_cards_and_keeps_seven_stages(self):
        import phase2_job as job
        for gpu in ('A100', 'L4'):
            with self.subTest(gpu=gpu):
                job.validate_request('pilot', gpu, None, None)
                stages = job.stage_plan(Path('/fixture'), 'pilot', gpu, [])
                self.assertEqual([name for name, _ in stages],
                    ['snapshot_inputs', 'setup', 'calibration', 'seal', 'prepare', 'resource', 'native_gate'])
        with self.assertRaises(ValueError):job.validate_request('pilot', 'auto', None, None)
        with self.assertRaises(ValueError):job.validate_request('pilot', 'L4', '/old', 'a'*64)

    def test_completed_pilot_can_supply_calibration_but_incomplete_pilot_cannot(self):
        import phase2_job as job
        from test_phase2_job import Phase2JobTests
        fixture = Phase2JobTests()
        for complete in (True, False):
            with self.subTest(complete=complete), tempfile.TemporaryDirectory() as tmp:
                root, old, drive, sha, sealed = fixture.calibration_fixture(Path(tmp), mode='l4_test')
                request = old / 'evidence/phase2_request.json'
                from hardware_profile import encoded_selection
                chosen=encoded_selection(selection());chosen_sha=hashlib.sha256(chosen).hexdigest()
                (old/'evidence/gpu_selection.json').write_bytes(chosen)
                (old/'bundle_manifest.json').write_text(json.dumps({'files':{'evidence/gpu_selection.json':{
                    'sha256':chosen_sha,'bytes':len(chosen)}}}))
                (drive/'OWNER.json').write_text(json.dumps({'run_id':'old','bundle_manifest_sha256':job.file_hash(old/'bundle_manifest.json')}))
                value = json.loads(request.read_text());value.update(mode='pilot',gpu_selection_sha256=chosen_sha);request.write_text(json.dumps(value))
                if not complete:
                    for path in (old/'evidence/supervisor.json', drive/'supervisor_exit.json'):
                        state=json.loads(path.read_text());state['completed_stages'].remove('native_gate');path.write_text(json.dumps(state))
                def child(root_, name, package, args, timeout=300):
                    output=Path(args[args.index('--output')+1])
                    if name.endswith('assess'):output.write_text('{}')
                    else:output.mkdir();(output/'confirmation.seal.json').write_text(json.dumps(sealed))
                with patch('phase2_archive.inspect_archive',return_value={'original_root':str(old),'files':{}}),patch.object(job,'module',side_effect=child):
                    if complete:job.import_calibration(root,drive,sha)
                    else:
                        with self.assertRaises(ValueError):job.import_calibration(root,drive,sha)
                self.assertEqual((job.outputs(root)/'calibration_import.json').exists(),complete)

    def test_hardware_selection_is_part_of_original_input_and_archive(self):
        from test_phase2_material import Phase2MaterialTests
        import phase2_material as material
        from paired_job import verify_bundle
        from phase2_archive import archive_results
        import zipfile
        fixture=Phase2MaterialTests();fixture.setUp();self.addCleanup(fixture.tearDown)
        source, archive, _ = fixture.fixture()
        data=material.build_material(archive,fixture.base/'material')
        target=fixture.base/'ariadne_paired_auto'
        chosen=selection()
        material.materialize(source,data,target,provenance=fixture.provenance(),gpu_selection=chosen)
        manifest=verify_bundle(target)
        evidence=target/'evidence/gpu_selection.json'
        self.assertEqual(json.loads(evidence.read_text(encoding='utf-8')),chosen)
        self.assertEqual(manifest['files']['evidence/gpu_selection.json']['sha256'],hashlib.sha256(evidence.read_bytes()).hexdigest())
        with zipfile.ZipFile(archive_results(target)) as stored:
            self.assertEqual(stored.read('evidence/gpu_selection.json'),evidence.read_bytes())
        changed=json.loads(evidence.read_text(encoding='utf-8'));changed['expected_gpu']='A100';evidence.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):verify_bundle(target)

    def auto_session(self,tmp):
        from test_notebook_runtime import NotebookRuntimeTests
        from hardware_profile import encoded_selection
        session=NotebookRuntimeTests().session(tmp,mode='pilot',expected_gpu='auto')
        path=session['root']/'evidence/gpu_selection.json';path.write_bytes(encoded_selection(selection()))
        manifest_path=session['root']/'bundle_manifest.json'
        manifest=json.loads(manifest_path.read_text());manifest['files']['evidence/gpu_selection.json']={
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        manifest_path.write_text(json.dumps(manifest))
        session['release']['sha256']=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        stored={k:str(v) if isinstance(v,Path) else v for k,v in session.items() if k!='resumed'}
        (session['root']/'evidence/notebook_session.json').write_text(json.dumps(stored))
        return session

    def test_auto_start_resolves_concrete_gpu_and_rechecks_identity(self):
        import notebook_runtime as runtime
        with tempfile.TemporaryDirectory() as tmp,patch('shutil.which',return_value='tmux'):
            session=self.auto_session(tmp)
            with patch('hardware_profile.read_gpu',return_value=selection()['observed']):
                self.assertEqual(runtime.start(session)['expected_gpu'],'L4')
            observed=json.loads((session['root']/'evidence/observed.json').read_text())
            self.assertIn('pilot',observed['argv']);self.assertIn('L4',observed['argv']);self.assertNotIn('auto',observed['argv'])

    def test_changed_gpu_refused_before_start_and_resume_never_checks_free_memory(self):
        import notebook_runtime as runtime
        with tempfile.TemporaryDirectory() as tmp:
            session=self.auto_session(tmp)
            changed={**selection()['observed'],'uuid':'GPU-99999999-1234-1234-1234-123456789012'}
            with patch('hardware_profile.read_gpu',return_value=changed),self.assertRaises(ValueError):runtime.start(session)
            self.assertFalse((session['root']/'evidence/observed.json').exists())
            session['resumed']=True
            busy={**selection()['observed'],'free_mib':100}
            with patch('hardware_profile.read_gpu',return_value=busy):
                self.assertEqual(runtime.start(session)['status'],'observing_existing_run')
            self.assertFalse((session['root']/'evidence/observed.json').exists())

    def test_auto_is_only_a_notebook_pilot_request(self):
        from test_notebook_runtime import config
        from notebook_runtime import validate_release
        self.assertEqual(validate_release(config(mode='pilot',expected_gpu='auto'))['mode'],'pilot')
        for mode in ('sft','calibration','l4_test'):
            with self.assertRaises(ValueError):validate_release(config(mode=mode,expected_gpu='auto'))

    def test_setup_rejects_a_replaced_physical_gpu_before_installing(self):
        import remote_job
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'evidence').mkdir()
            (root/'evidence/gpu_selection.json').write_text(json.dumps(selection()))
            changed={**selection()['observed'],'uuid':'GPU-99999999-1234-1234-1234-123456789012'}
            with patch('hardware_profile.read_gpu',return_value=changed),patch('subprocess.run',return_value=SimpleNamespace(stdout='NVIDIA L4, 23034 MiB, 555\n')):
                with self.assertRaises(ValueError):remote_job.check_gpu(root,expected_gpu='L4')

    def test_setup_runs_isolated_cuda_view_probe_before_weights_download(self):
        import remote_job
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'evidence').mkdir()
            (root/'evidence/gpu_selection.json').write_text(json.dumps(selection()))
            calls=[]
            with patch('hardware_profile.read_gpu',return_value=selection()['observed']),patch('shutil.which',return_value='python3.12'), \
                    patch('subprocess.run',return_value=SimpleNamespace(stdout='NVIDIA L4, 23034 MiB, 555\n')), \
                    patch.object(remote_job,'command',side_effect=lambda root,name,argv,**kw:calls.append((name,argv))):
                remote_job.setup(root,expected_gpu='L4')
            names=[name for name,_ in calls]
            self.assertIn('selected_gpu_cuda',names)
            self.assertLess(names.index('selected_gpu_cuda'),names.index('model_download'))
            probe=dict(calls)['selected_gpu_cuda']
            self.assertEqual(probe[0],root/'.venv/bin/python')
            self.assertIn('--cuda-check',probe)
