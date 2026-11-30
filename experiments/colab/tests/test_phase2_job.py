import json
import os
import signal
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Phase2JobTests(unittest.TestCase):
    def test_a100_board_variants_are_accepted_without_accepting_other_models(self):
        import remote_job
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(remote_job.subprocess, 'run', return_value=SimpleNamespace(stdout='NVIDIA A100-SXM4-40GB, 40960 MiB, 555\n')):
                remote_job.check_gpu(Path(tmp), expected_gpu='A100')

    def test_hardware_mismatch_rejects_before_setup(self):
        import remote_job
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(remote_job.subprocess, 'run', return_value=SimpleNamespace(stdout='NVIDIA L4, 23034 MiB, 555\n')):
                with self.assertRaises(ValueError):
                    remote_job.check_gpu(Path(tmp), expected_gpu='A100')
                remote_job.check_gpu(Path(tmp), expected_gpu='L4')
            self.assertEqual(json.loads((Path(tmp)/'evidence/gpu.json').read_text())['expected'], 'one NVIDIA L4')

    def test_unknown_gpu_and_mismatched_l4_test_are_rejected(self):
        from phase2_job import validate_request
        for mode, gpu in [('calibration', 'H100'), ('l4_test', 'A100')]:
            with self.assertRaises(ValueError):
                validate_request(mode, gpu, None, None)

    def test_l4_sft_requires_reference_but_l4_test_calibrates_itself(self):
        from phase2_job import validate_request
        validate_request('l4_test','L4',None,None)
        validate_request('sft','L4','/content/drive/MyDrive/Ariadne/experiments/calibrated','a'*64)
        with self.assertRaises(ValueError):validate_request('sft','L4',None,None)

    def test_l4_native_gate_failure_prevents_formal_training(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);marker=root/'formal_training_started'
            with patch.object(p,'snapshot_inputs'),patch.object(p,'setup'),patch.object(p,'import_calibration'), \
                 patch.object(p,'prepare'),patch.object(p,'resource_probe'), \
                 patch.object(p,'native_gate',side_effect=ValueError('realSWIFT OOM')), \
                 patch.object(p.job,'train',side_effect=lambda *a:marker.touch()):
                with self.assertRaisesRegex(ValueError,'OOM'):
                    for name,action in p.stage_plan(root,'sft','L4',[],Path(tmp)/'calibration','a'*64):action()
            self.assertFalse(marker.exists())

    def test_l4_test_only_verifies_native_training_without_formal_benchmark(self):
        from phase2_job import stage_plan
        names=[name for name,_ in stage_plan(Path('/fixture'),'l4_test','L4',[])]
        self.assertEqual(names,['snapshot_inputs','setup','calibration','seal','prepare','resource','native_gate'])
        self.assertFalse(any(x.startswith('train_') or x.startswith('eval_') for x in names))

    def test_sft_requires_exact_calibration_reference(self):
        from phase2_job import validate_request
        with self.assertRaises(ValueError):
            validate_request('sft', 'A100', None, None)
        with self.assertRaises(ValueError):
            validate_request('sft', 'A100', '/content/drive/MyDrive/Ariadne/experiments/../elsewhere', 'a'*64)
        validate_request('sft', 'A100', '/content/drive/MyDrive/Ariadne/experiments/calibration_123', 'a'*64)

    def test_pending_or_missing_reviews_cannot_start_sft(self):
        from phase2_job import training_preflight
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'inputs').mkdir()
            (root/'inputs/approval.json').write_text(json.dumps({'scope':'internal_sft_only', 'files':{}}))
            with self.assertRaises(ValueError):
                training_preflight(root)
            self.assertFalse((root/'experiments/ms_swift/.cache/paired').exists())

    def test_failed_calibration_never_reaches_training(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            marker=root/'trained'
            with patch.object(p, 'snapshot_inputs'), patch.object(p, 'setup'), patch.object(p, 'calibrate', side_effect=ValueError('no eligible profile')), \
                 patch.object(p, 'resource_probe'), patch.object(p.job, 'train', side_effect=lambda *a: marker.touch()):
                for name, action in p.stage_plan(root, 'calibration', 'A100', []):
                    try:
                        action()
                    except ValueError:
                        break
            self.assertFalse(marker.exists())
            self.assertFalse((root/'experiments/ms_swift/.cache/paired/phase2/sealed_confirmation').exists())

    def test_status_has_dynamic_stage_progress_and_training_observations(self):
        from phase2_job import status
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'evidence').mkdir()
            (root/'evidence/supervisor.json').write_text(json.dumps({'stage':'calibration','stage_names':['setup','calibration'],
                'total_stages':2,'completed_stages':['setup'],'status':'running'}))
            (root/'evidence/runner.log').write_text('real log\n')
            (root/'evidence/native_sft_gate.json').write_text(json.dumps({'status':'passed','best_step':1}))
            observed=status(root)
            self.assertEqual(observed['supervisor']['total_stages'],2)
            self.assertEqual(observed['supervisor']['completed_stages'],['setup'])
            self.assertEqual(observed['recent_log'],'real log\n')
            self.assertEqual(observed['native_sft_gate']['status'],'passed')

    def test_vm_claim_is_exclusive_across_distinct_runs(self):
        from phase2_job import claim_runtime
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); claim=base/'vm_owner.json'
            for name in ('one','two'):
                root=base/('ariadne_paired_'+name); root.mkdir()
                (root/'bundle_manifest.json').write_text('{}')
            claim_runtime(base/'ariadne_paired_one',base/'drive_one',claim)
            before=claim.read_bytes()
            with self.assertRaises(ValueError):
                claim_runtime(base/'ariadne_paired_two',base/'drive_two',claim)
            self.assertEqual(claim.read_bytes(),before)

    def calibration_fixture(self, base, *, failed=False, mode='calibration'):
        import phase2_job as p
        root=base/'ariadne_paired_new'; old=base/'ariadne_paired_old'; drive=base/'drive'
        for x in (root,old,drive): x.mkdir()
        for name in ['sources.jsonl','evaluation/source.lock.json','evaluation/confirmation.preseal.json',
                     *[f'evaluation/{role}/records.jsonl' for role in ('calibration','development','demonstration','confirmation')]]:
            for folder in (root,old):
                path=folder/'inputs'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}\n')
        (old/'bundle_manifest.json').write_text('{}')
        (old/'evidence').mkdir()
        terminal={'status':'failed' if failed else 'succeeded','exit_code':1 if failed else 0,
            'persistence_status':'persisted','unpublished_checkpoints':[], 'drive_run':str(drive),
            'completed_stages':['snapshot_inputs','setup','calibration','seal','resource']}
        if mode == 'l4_test':
            terminal['completed_stages']=['snapshot_inputs','setup','calibration','seal','prepare','resource','native_gate']
        for target in (old/'evidence/supervisor.json',drive/'supervisor_exit.json'):
            target.write_text(json.dumps(terminal))
        (old/'evidence/phase2_request.json').write_text(json.dumps({'mode':mode,'expected_gpu':'L4' if mode=='l4_test' else 'A100',
            'run_id':'old','drive_run':str(drive)}))
        (old/'evidence/resource_summary.json').write_text(json.dumps({'points':[
            {'kind':kind,'length':length,'process_status':'succeeded','result_status':'succeeded'}
            for kind,length in [('train',8192),('infer',16384)]]}))
        (drive/'OWNER.json').write_text(json.dumps({'run_id':'old','bundle_manifest_sha256':p.file_hash(old/'bundle_manifest.json')}))
        sha='a'*64
        (drive/'latest_archive.json').write_text(json.dumps({'sha256':sha,'relative_path':'artifacts/'+sha+'.zip'}))
        sealed={'records_sha256':'b'*64,'calibration_receipt_sha256':'c'*64,'selected_profile':'zero_8','final_sources':{'passed':True}}
        path=p.outputs(old)/'sealed_confirmation/confirmation.seal.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(sealed))
        return root,old,drive,sha,sealed

    def test_import_creates_new_output_and_preserves_old_paths(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root,old,drive,sha,sealed=self.calibration_fixture(Path(tmp))
            def child(root_,name,package,args,timeout=300):
                destination=Path(args[args.index('--output')+1])
                if name.endswith('assess'):
                    destination.write_text('{}')  # 与cpt.write_json相同，不自动建父目录。
                else:
                    destination.mkdir();(destination/'confirmation.seal.json').write_text(json.dumps(sealed))
            with patch('phase2_archive.inspect_archive',return_value={'original_root':str(old),'files':{}}),patch.object(p,'module',side_effect=child):
                p.import_calibration(root,drive,sha)
            self.assertTrue((p.outputs(root)/'calibration_import.json').exists())
            self.assertEqual(json.loads((old/'evidence/phase2_request.json').read_text())['run_id'],'old')

    def test_failed_resource_calibration_archive_cannot_enter_sft(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root,old,drive,sha,sealed=self.calibration_fixture(Path(tmp),failed=True)
            with patch('phase2_archive.inspect_archive',return_value={'original_root':str(old),'files':{}}),patch.object(p,'module'):
                with self.assertRaises(ValueError):
                    p.import_calibration(root,drive,sha)
            self.assertFalse((p.outputs(root)/'calibration_import.json').exists())

    def test_l4_test_archive_can_supply_calibration_after_exact_seven_stages(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root,old,drive,sha,sealed=self.calibration_fixture(Path(tmp),mode='l4_test')
            def child(root_,name,package,args,timeout=300):
                destination=Path(args[args.index('--output')+1])
                if name.endswith('assess'):destination.write_text('{}')
                else:
                    destination.mkdir();(destination/'confirmation.seal.json').write_text(json.dumps(sealed))
            with patch('phase2_archive.inspect_archive',return_value={'original_root':str(old),'files':{}}),patch.object(p,'module',side_effect=child):
                p.import_calibration(root,drive,sha)
            self.assertTrue((p.outputs(root)/'calibration_import.json').exists())

    def test_l4_test_archive_with_skipped_native_stage_cannot_enter_sft(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root,old,drive,sha,sealed=self.calibration_fixture(Path(tmp),mode='l4_test')
            for target in (old/'evidence/supervisor.json',drive/'supervisor_exit.json'):
                value=json.loads(target.read_text());value['completed_stages'].pop();target.write_text(json.dumps(value))
            with patch('phase2_archive.inspect_archive',return_value={'original_root':str(old),'files':{}}),patch.object(p,'module'):
                with self.assertRaises(ValueError):p.import_calibration(root,drive,sha)
            self.assertFalse((p.outputs(root)/'calibration_import.json').exists())

    def test_complete_failed_case_validation_runs_in_training_python(self):
        import phase2_job as p
        import builtins
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            actual_import=builtins.__import__
            def importing(name,*a,**kw):
                if name=='gemma_eval.core':
                    raise AssertionError('supervisor must not import training package')
                return actual_import(name,*a,**kw)
            def module(root_,name,package,args,timeout=300):
                if package=='gemma_eval.bounded': raise RuntimeError('one empty answer')
            boundary=[]
            with patch.object(p,'module',side_effect=module),patch.object(p.job,'command',side_effect=lambda r,n,argv,**kw:boundary.append(argv)),patch('builtins.__import__',side_effect=importing):
                p.evaluate(root,'base','regression')
            self.assertEqual(str(boundary[0][0]),str(root/'.venv/bin/python'))
            self.assertIn('eval-outcome',boundary[0])

    def test_start_failure_keeps_claim_and_surfaces_recoverable_status(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'ariadne_paired_fixture';root.mkdir();drive=base/'drive'
            (root/'bundle_manifest.json').write_text('{"files":{}}')
            claim=base/'vm_claim.json'
            def tmux(args,**kwargs):
                if args[0]=='has-session':return SimpleNamespace(returncode=1)
                raise OSError('simulated tmux start failure')
            with patch.object(p.runner,'tmux',side_effect=tmux):
                with self.assertRaises(OSError):p.start(root,drive,'calibration','A100',[],claim_path=claim)
                observed=p.status(root)
            self.assertTrue(claim.exists())
            self.assertEqual(observed['runner_liveness']['status'],'start_failed')
            self.assertFalse((root/'evidence/supervisor_exit.json').exists())

    def test_dead_supervisor_without_exit_is_visible_without_waiting_budget(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(p.runner,'tmux',return_value=SimpleNamespace(returncode=1,stdout='')):
                self.assertEqual(p.status(root)['runner_liveness']['status'],'dead')

    def test_running_detached_worker_prevents_release_receipt(self):
        from phase2_job import outputs,unconfirmed_workers
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=outputs(root)/'calibration_run/run_manifest.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'schema_version':'gemma-bounded-run-v1','status':'running','worker_pid':os.getpid()}))
            self.assertEqual(unconfirmed_workers(root),[str(path)])

    @unittest.skipUnless(hasattr(signal,'SIGALRM'),'POSIX supervisor signal contract')
    def test_interrupted_supervisor_never_emits_releasable_failed_state(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'ariadne_paired_fixture';root.mkdir();drive=base/'drive';drive.mkdir()
            (root/'evidence').mkdir();(root/'bundle_manifest.json').write_text('{"files":{}}')
            (drive/'OWNER.json').write_text(json.dumps({'run_id':'fixture','bundle_manifest_sha256':p.file_hash(root/'bundle_manifest.json')}))
            claim=base/'vm_owner.json';p.claim_runtime(root,drive,claim)
            def interrupted():raise InterruptedError('fixture interruption')
            handlers={sig:signal.getsignal(sig) for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
            try:
                with patch.object(p,'VM_CLAIM',claim),patch.object(p,'stage_plan',return_value=[('fixture',interrupted)]),patch.object(p,'persist'):
                    self.assertEqual(p.supervise(root,drive,'calibration','A100',[]),1)
            finally:
                for sig,handler in handlers.items():signal.signal(sig,handler)
            final=json.loads((root/'evidence/supervisor_exit.json').read_text())
            self.assertEqual(final['status'],'interrupted')
            self.assertNotIn(final['status'],('succeeded','failed'))

    def test_supervisor_refuses_foreign_vm_claim_before_work(self):
        import phase2_job as p
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'ariadne_paired_fixture';root.mkdir();drive=base/'drive';drive.mkdir()
            (root/'bundle_manifest.json').write_text('{"files":{}}')
            (drive/'OWNER.json').write_text(json.dumps({'run_id':'fixture','bundle_manifest_sha256':p.file_hash(root/'bundle_manifest.json')}))
            claim=base/'claim.json';claim.write_text('{"run_id":"other"}')
            with patch.object(p,'VM_CLAIM',claim):
                with self.assertRaisesRegex(ValueError,'claim|owner'):
                    p.supervise(root,drive,'calibration','A100',[])
