"""普通函数直接操作临时收据，防止迁移后绕过持久化与所有权检查。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class NotebookLifecycleTests(unittest.TestCase):
    def test_unassign_interrupt_after_dispatch_is_unknown_and_never_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            session=self.session(tmp)
            with self.assertRaises(KeyboardInterrupt):self.release(session,unassign_error=KeyboardInterrupt('after dispatch'))
            with self.assertRaises(RuntimeError):self.release(session,mounted=False)
            self.assertTrue((Path(tmp)/'.ariadne_phase2_owner.json').exists())

    def test_missing_worker_completion_state_never_allows_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            session=self.session(tmp)
            for path in (session['root']/'evidence/supervisor_exit.json',session['drive_run']/'supervisor_exit.json'):
                final=json.loads(path.read_text());final.pop('unconfirmed_workers',None);path.write_text(json.dumps(final))
            with self.assertRaises(RuntimeError):self.release(session)

    def session(self, directory, *, status='succeeded'):
        base = Path(directory)
        root = base / 'ariadne_paired_fixture'
        drive = base / 'drive/fixture'
        (root / 'evidence').mkdir(parents=True)
        drive.mkdir(parents=True)
        manifest = b'{"files": {}}'
        digest = hashlib.sha256(manifest).hexdigest()
        (root / 'bundle_manifest.json').write_bytes(manifest)
        claim = {'run_id': 'fixture', 'root': str(root), 'drive_run': str(drive),
                 'bundle_manifest_sha256': digest}
        (base / '.ariadne_phase2_owner.json').write_text(json.dumps(claim))
        (drive / 'OWNER.json').write_text(json.dumps({'run_id': 'fixture', 'bundle_manifest_sha256': digest}))
        final = {'status': status, 'exit_code': 0 if status == 'succeeded' else 1,
                 'drive_run': str(drive), 'persistence_status': 'persisted', 'unpublished_checkpoints': [], 'unconfirmed_workers': []}
        for path in [root / 'evidence/supervisor_exit.json', drive / 'supervisor_exit.json']:
            path.write_text(json.dumps(final))
        (drive / 'artifacts').mkdir()
        (drive / 'artifacts/test.zip').write_bytes(b'archive')
        (drive / 'latest_archive.json').write_text(json.dumps({'relative_path': 'artifacts/test.zip',
            'sha256': hashlib.sha256(b'archive').hexdigest(), 'bytes': 7, 'best_stored_separately': True}))
        return {'root': root, 'drive_run': drive, 'run_id': 'fixture',
                'driver': root / 'experiments/colab/phase2_job.py', 'release': {'sha256': 'a' * 64}}

    def best(self, session, *, native=True):
        relative = 'native_gate/long' if native else 'short'
        plan = session['root'] / ('experiments/ms_swift/.cache/paired/' + relative + '/plan/launch_plan.json')
        checkpoint = plan.parent / 'checkpoints/checkpoint-1'
        checkpoint.mkdir(parents=True)
        plan.write_text(json.dumps({'output_dir': str(plan.parent), 'checkpoint_dir': str(checkpoint.parent)}))
        plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
        store = session['drive_run'] / ('native_gate/best/long-seed17' if native else 'best/short-seed17')
        published = store / 'checkpoint-1'
        published.mkdir(parents=True)
        (store / 'OWNER.json').write_text(json.dumps({'owner': 'plan-' + plan_sha}))
        files = {}
        for name in ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                     'scheduler.pt', 'rng_state.pth', 'trainer_state.json']:
            raw = (json.dumps({'global_step': 1, 'best_global_step': 1, 'best_metric': 1.0}).encode()
                   if name == 'trainer_state.json' else b'x')
            for path in [checkpoint / name, published / name]:
                path.write_bytes(raw)
            files[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
        complete = {'schema_version': 'complete-best-v1', 'owner': 'plan-' + plan_sha, 'step': 1,
                    'eval_loss': 1.0, 'files': files, 'provenance': {'plan_sha256': plan_sha}}
        (published / 'COMPLETE.json').write_text(json.dumps(complete))
        (plan.parent / 'training_audit').mkdir()
        (plan.parent / 'training_audit/best.json').write_text(json.dumps(complete))
        return store, checkpoint

    def release(self, session, *, mounted=True, flush_error=None, unassign_error=None, flush_hook=None):
        from notebook_lifecycle import release_runtime
        actions = []
        state = {'mounted': mounted}
        def flush(**kwargs):
            self.assertEqual(kwargs, {'timeout_ms': 60000})
            actions.append('flush')
            if flush_error:
                raise flush_error
            if flush_hook:
                flush_hook()
            state['mounted'] = False
        def unassign():
            actions.append('unassign')
            if unassign_error:
                raise unassign_error
        def command(argv, **kwargs):
            self.assertEqual(argv, ['tmux', 'kill-session', '-t', '=ariadne-phase2-fixture'])
            actions.append('tmux')
            return SimpleNamespace(returncode=0)
        google = ModuleType('google')
        google.__path__ = []
        colab = ModuleType('google.colab')
        colab.drive = SimpleNamespace(flush_and_unmount=flush)
        colab.runtime = SimpleNamespace(unassign=unassign)
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
             patch('os.path.ismount', side_effect=lambda _: state['mounted']), \
             patch('subprocess.run', side_effect=command):
            try:
                result = release_runtime(session, claim_path=session['root'].parent / '.ariadne_phase2_owner.json')
            except BaseException as exc:
                exc.lifecycle_actions = actions
                raise
        return result, actions

    def test_unmounted_without_validation_never_reads_or_creates_drive_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            owner = session['drive_run'] / 'OWNER.json'
            owner.unlink()
            with self.assertRaisesRegex(RuntimeError, '挂载') as caught:
                self.release(session, mounted=False)
            self.assertEqual(caught.exception.lifecycle_actions, [])
            self.assertFalse(owner.exists())

    def test_valid_setup_failure_without_models_can_release_after_verified_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp, status='failed')
            result, actions = self.release(session)
            self.assertEqual(result['status'], 'unassign_requested')
            self.assertFalse(result['service_release_confirmed'])
            self.assertEqual(actions, ['flush', 'tmux', 'unassign'])
            proof = json.loads((session['root'] / 'evidence/browser_release_validation.json').read_text())
            self.assertEqual(proof['schema_version'], 'phase2-browser-release-v2')
            self.assertEqual(proof['input_identity_sha256'], 'a' * 64)
            self.assertNotIn('input_bundle_sha256', proof)

    def test_repeated_release_with_drive_gone_never_repeats_destructive_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            def unmount():
                session['drive_run'].rename(session['drive_run'].with_name('unmounted'))
            result, first = self.release(session, flush_hook=unmount)
            again, second = self.release(session, mounted=False)
            self.assertEqual(first, ['flush', 'tmux', 'unassign'])
            self.assertEqual(second, [])
            self.assertEqual(result, again)

    def test_sdk_error_keeps_claim_and_unknown_dispatch_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            def unmount():
                session['drive_run'].rename(session['drive_run'].with_name('unmounted'))
            with self.assertRaisesRegex(OSError, 'SDK') as caught:
                self.release(session, flush_hook=unmount, unassign_error=OSError('SDK failed'))
            claim = session['root'].parent / '.ariadne_phase2_owner.json'
            self.assertTrue(claim.exists())
            self.assertEqual(caught.exception.lifecycle_actions, ['flush', 'tmux', 'unassign'])
            with self.assertRaisesRegex(RuntimeError,'未知') as repeated:self.release(session,mounted=False)
            self.assertEqual(repeated.exception.lifecycle_actions,[])
            self.assertTrue(claim.exists())

    def test_foreign_claim_or_missing_full_best_stops_before_any_release_action(self):
        for mutation in ['foreign', 'native_missing', 'formal_missing', 'local_corrupt']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                session = self.session(tmp)
                if mutation == 'foreign':
                    (session['root'].parent / '.ariadne_phase2_owner.json').write_text('{"run_id":"other"}')
                else:
                    store, local = self.best(session, native=mutation != 'formal_missing')
                    if mutation == 'local_corrupt':
                        (local / 'optimizer.pt').write_bytes(b'changed')
                    else:
                        store.rename(store.with_name('missing'))
                with self.assertRaises((ValueError, FileNotFoundError, RuntimeError)) as caught:
                    self.release(session)
                self.assertEqual(caught.exception.lifecycle_actions, [])

    def test_native_full_best_is_verified_and_post_unmount_mutation_blocks_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            _, local = self.best(session)
            with self.assertRaises(OSError):
                self.release(session, unassign_error=OSError('SDK failed'))
            proof = json.loads((session['root'] / 'evidence/browser_release_validation.json').read_text())
            self.assertEqual(proof['best_proofs'][0]['relative_path'], 'native_gate/best/long-seed17/checkpoint-1/COMPLETE.json')
            (local / 'adapter_model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError) as caught:
                self.release(session, mounted=False)
            self.assertEqual(caught.exception.lifecycle_actions, [])

    def test_flush_failure_and_unknown_unassign_never_allow_unverified_release(self):
        for mutation in ['flush', 'unknown']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                session = self.session(tmp)
                if mutation == 'flush':
                    with self.assertRaises(TimeoutError) as caught:
                        self.release(session, flush_error=TimeoutError('flush timeout'))
                    self.assertEqual(caught.exception.lifecycle_actions, ['flush'])
                else:
                    with self.assertRaises(OSError):
                        self.release(session, unassign_error=OSError('SDK failed'))
                    (session['root'] / 'evidence/browser_unassign_unknown.json').unlink()
                    with self.assertRaisesRegex(RuntimeError, '未知') as caught:
                        self.release(session, mounted=False)
                    self.assertEqual(caught.exception.lifecycle_actions, [])

    def test_disabled_release_returns_retained_without_reading_any_files(self):
        from notebook_lifecycle import release_runtime
        result = release_runtime({'run_id': 'not_started'}, enabled=False)
        self.assertEqual(result, {'status': 'retained', 'run_id': 'not_started'})

    def test_monitor_escapes_logs_and_exposes_native_progress_before_returning_terminal(self):
        from notebook_lifecycle import monitor
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            state = {'supervisor': {'completed_stages': ['setup'], 'total_stages': 7},
                     'native_sft_gate': {'status': 'passed', 'best_step': 1, 'checkpoint_reload_verified': True},
                     'recent_log': '<script>alert(1)</script>'}
            rendered = []
            ipython = ModuleType('IPython')
            ipython.__path__ = []
            display = ModuleType('IPython.display')
            display.HTML = lambda value: value
            display.clear_output = lambda **kwargs: None
            display.display = rendered.append
            with patch.dict(sys.modules, {'IPython': ipython, 'IPython.display': display}), \
                 patch('subprocess.run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(state))):
                result = monitor(session, max_seconds=1, interval=0)
            self.assertEqual(result['status'], 'succeeded')
            self.assertIn('&lt;script&gt;', rendered[0])
            self.assertNotIn('<script>', rendered[0])
            self.assertIn('checkpoint_reload_verified', rendered[0])

    def test_monitor_dead_or_unknown_runner_stops_without_poll_sleep(self):
        from notebook_lifecycle import monitor
        for status in ['dead', 'unknown', 'start_failed']:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                session = self.session(tmp)
                (session['root'] / 'evidence/supervisor_exit.json').unlink()
                display = SimpleNamespace(HTML=lambda v: v, clear_output=lambda **kw: None, display=lambda value: None)
                with patch.dict(sys.modules, {'IPython.display': display}), \
                     patch('subprocess.run', return_value=SimpleNamespace(returncode=0,
                        stdout=json.dumps({'runner_liveness': {'status': status}}))), \
                     patch('time.sleep', side_effect=AssertionError('must stop instead of sleeping')):
                    with self.assertRaisesRegex(RuntimeError, 'supervisor'):
                        monitor(session, max_seconds=1, interval=0)

    def test_monitor_persistence_failure_interruption_and_unknown_terminal_are_not_success(self):
        from notebook_lifecycle import monitor
        for status in ['persistence_failed', 'interrupted', 'unknown']:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                session = self.session(tmp, status=status)
                display = SimpleNamespace(HTML=lambda value: value, clear_output=lambda **kw: None, display=lambda value: None)
                with patch.dict(sys.modules, {'IPython.display': display}), \
                     patch('subprocess.run', return_value=SimpleNamespace(returncode=0, stdout='{}')):
                    with self.assertRaises(RuntimeError):
                        monitor(session, max_seconds=1, interval=0)

    def test_terminal_claimed_native_gate_without_plan_or_best_blocks_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.session(tmp)
            for path in [session['root'] / 'evidence/supervisor_exit.json', session['drive_run'] / 'supervisor_exit.json']:
                receipt = json.loads(path.read_text())
                receipt['completed_stages'] = ['snapshot_inputs', 'setup', 'calibration', 'seal', 'prepare', 'resource', 'native_gate']
                path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'plan') as caught:
                self.release(session)
            self.assertEqual(caught.exception.lifecycle_actions, [])

    def test_unmounted_retry_rejects_changed_input_identity_and_foreign_claim(self):
        for mutation in ['input', 'claim']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                session = self.session(tmp)
                with self.assertRaises(OSError):
                    self.release(session, unassign_error=OSError('SDK failed'))
                if mutation == 'input':
                    session['release']['sha256'] = 'f' * 64
                else:
                    (session['root'].parent / '.ariadne_phase2_owner.json').write_text('{"run_id":"other"}')
                with self.assertRaises(ValueError) as caught:
                    self.release(session, mounted=False)
                self.assertEqual(caught.exception.lifecycle_actions, [])


if __name__ == '__main__':
    unittest.main()
