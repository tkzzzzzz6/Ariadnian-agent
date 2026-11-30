"""执行生成单元格，验证边界，而不把源码字符串当成功依据。"""
import builtins
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Phase2NotebookTests(unittest.TestCase):
    def test_explicit_notebooks_check_fixed_inputs_before_drive_mount(self):
        for mode in ('calibration', 'sft'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                options = {'mode': mode, 'expected_gpu': 'L4'}
                if mode == 'sft':
                    options['allow_pending_calibration'] = True
                _, data = self.notebook(directory, **options)
                position = {c['id']: i for i, c in enumerate(data['cells'])}
                self.assertLess(position['bootstrap'], position['mount'])

    def test_pending_hf_template_never_downloads_code_or_installs_before_real_revision(self):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'pending.ipynb'
            build_hub_notebook({**self.hub_release(),'dataset_revision':None},target,allow_pending_material=True)
            data=json.loads(target.read_text(encoding='utf-8'))
            cells={c['metadata']['tags'][0]:''.join(c['source']) for c in data['cells'] if c['cell_type']=='code'}
            scope={};exec(cells['parameters'],scope);commands=[]
            with patch('subprocess.run',side_effect=lambda *a,**kw:commands.append(a)):
                with self.assertRaisesRegex(ValueError,'HF'):
                    exec(cells['bootstrap'],scope)
            self.assertEqual(commands,[]);self.assertIsNone(scope['RELEASE']['dataset_revision'])

    def hub_release(self):
        return {'code_repo': 'https://github.com/tkzzzzzz6/Ariadnian-agent.git',
                'code_revision': 'a' * 40, 'dataset_repo': 'research/phase2-internal',
                'dataset_revision': 'b' * 40, 'material_manifest_sha256': 'c' * 64,
                'model_revision': '433813a669639fd7eaa83155828e9000ed357d53'}

    def test_hub_notebook_has_pinned_inputs_and_short_compilable_cells(self):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'new.ipynb'
            build_hub_notebook(self.hub_release(), target)
            data = json.loads(target.read_text(encoding='utf-8'))
            cells = [cell for cell in data['cells'] if cell['cell_type'] == 'code']
            self.assertLessEqual(sum(len(''.join(c['source']).splitlines()) for c in cells), 100)
            for cell in cells:
                source = ''.join(cell['source'])
                self.assertLessEqual(len(source.splitlines()), 25)
                compile(source, '<hub-cell>', 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
            parameters = next(c for c in cells if c['metadata']['tags'] == ['parameters'])
            config = {}
            exec(''.join(parameters['source']), config)
            self.assertEqual(config['RELEASE']['code_revision'], 'a' * 40)
            self.assertEqual(config['RELEASE']['dataset_revision'], 'b' * 40)
            self.assertFalse(config['RELEASE_RUNTIME'])
            self.assertFalse(b'\r\n' in target.read_bytes())

    def test_notebook_bytes_use_lf_before_the_release_hash_is_bound(self):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'phase2.ipynb'
            build_hub_notebook(self.hub_release(),target)
            self.assertFalse(b'\r\n' in target.read_bytes())

    def notebook(self, directory, **kwargs):
        from phase2_notebook import build_hub_notebook
        output = Path(directory) / 'phase2.ipynb'
        build_hub_notebook(self.hub_release(), output, **kwargs)
        data = json.loads(output.read_text(encoding='utf-8'))
        return {cell['metadata']['tags'][0]: ''.join(cell['source'])
                for cell in data['cells'] if cell['cell_type'] == 'code'}, data

    def execute(self, source, scope, *, flush=None, mounted=None, subprocess_run=None, pathlib=None, unassign=None):
        from pathlib import PurePosixPath
        if pathlib is None and 'root' in scope:
            def local_path(value):
                return (scope['root'].parent / '.ariadne_phase2_owner.json'
                        if str(value) == '/content/.ariadne_phase2_owner.json' else Path(value))
            pathlib = SimpleNamespace(Path=local_path, PurePosixPath=PurePosixPath)
        if 'root' in scope:
            scope['SESSION'] = {'root': scope['root'], 'drive_run': scope['drive_run'],
                'run_id': scope['run_id'], 'driver': scope['driver'], 'release': scope['RELEASE']}
        actual_import = builtins.__import__
        scope.setdefault('rendered', [])
        scope.setdefault('lifecycle', [])
        scope.setdefault('_mounted', True)

        def flushing(**kwargs):
            result = flush(**kwargs)
            if mounted is None:
                scope['_mounted'] = False
            return result

        def unassigning():
            scope['lifecycle'].append('unassign')
            return unassign() if unassign is not None else None

        def importing(name, *args, **kwargs):
            if name == 'pathlib' and pathlib is not None:
                return pathlib
            if name == 'IPython.display':
                return SimpleNamespace(HTML=lambda value: value, clear_output=lambda **kw: None,
                                       display=scope['rendered'].append)
            if name == 'google.colab':
                return SimpleNamespace(drive=SimpleNamespace(flush_and_unmount=flushing),
                    runtime=SimpleNamespace(unassign=unassigning))
            return actual_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=importing), \
                patch('os.path.ismount', side_effect=lambda _: scope['_mounted'] if mounted is None else mounted), \
                patch('subprocess.run', side_effect=subprocess_run or (lambda *a, **kw: SimpleNamespace(returncode=0))):
            exec(compile(source, '<generated-cell>', 'exec'), scope)

    def scope(self, directory, *, status='succeeded', persistence='persisted', unpublished=None):
        root = Path(directory) / 'ariadne_paired_fixture'
        drive_run = Path(directory) / 'drive' / 'fixture'
        (root / 'evidence').mkdir(parents=True)
        drive_run.mkdir(parents=True)
        manifest = b'{"files": {}}'
        (root / 'bundle_manifest.json').write_bytes(manifest)
        (drive_run / 'OWNER.json').write_text(json.dumps({'run_id': 'fixture',
            'bundle_manifest_sha256': hashlib.sha256(manifest).hexdigest()}))
        (root.parent / '.ariadne_phase2_owner.json').write_text(json.dumps({'run_id': 'fixture',
            'root': str(root), 'drive_run': str(drive_run),
            'bundle_manifest_sha256': hashlib.sha256(manifest).hexdigest()}))
        receipt = {'status': status, 'exit_code': 0 if status == 'succeeded' else 1,
            'drive_run': str(drive_run), 'persistence_status': persistence,
            'unpublished_checkpoints': [] if unpublished is None else unpublished, 'unconfirmed_workers': []}
        (root / 'evidence/supervisor_exit.json').write_text(json.dumps(receipt))
        (drive_run / 'supervisor_exit.json').write_text(json.dumps(receipt))
        (drive_run / 'artifacts').mkdir()
        (drive_run / 'artifacts' / 'fixture.zip').write_bytes(b'fixture')
        (drive_run / 'latest_archive.json').write_text(json.dumps({'relative_path': 'artifacts/fixture.zip',
            'sha256': hashlib.sha256(b'fixture').hexdigest(), 'bytes': 7,
            'best_stored_separately': True}))
        return {'root': root, 'drive_run': drive_run, 'run_id': 'fixture',
                'driver': root / 'experiments/colab/phase2_job.py', 'RELEASE_RUNTIME': True,
                'RELEASE': {'sha256': 'a' * 64}}

    def test_generates_compilable_calibration_and_sft_configuration(self):
        for mode, gpu in [('calibration', 'L4'), ('calibration', 'A100'), ('sft', 'A100'), ('sft', 'L4'), ('l4_test', 'L4')]:
            with self.subTest(mode=mode, gpu=gpu), tempfile.TemporaryDirectory() as directory:
                options = {'mode': mode, 'expected_gpu': gpu}
                if mode == 'sft':
                    options.update(calibration_run='MyDrive/Ariadne/experiments/calibrated', calibration_sha256='b' * 64)
                cells, data = self.notebook(directory, **options)
                for source in cells.values():
                    compile(source, '<phase2-cell>', 'exec')
                config = {}
                exec(cells['parameters'], config)
                self.assertEqual(config['RELEASE']['mode'], mode)
                self.assertEqual(config['RELEASE']['expected_gpu'], gpu)
                self.assertEqual(data['metadata']['colab']['gpuType'], gpu)
                self.assertEqual(config['RESUME_RUN_ID'], None)

    def test_rejects_mutable_revisions_secrets_and_unsealed_sft_without_writing(self):
        from phase2_notebook import build_hub_notebook
        for mutation in ['code_revision', 'dataset_revision', 'code_repo', 'dot_owner', 'dataset_repo', 'secret', 'model']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                release = self.hub_release()
                if mutation in ('code_revision', 'dataset_revision'):
                    release[mutation] = 'main'
                elif mutation == 'code_repo':
                    release['code_repo'] = 'https://secret@github.com/org/repo.git'
                elif mutation == 'dot_owner':
                    release['code_repo'] = 'https://github.com/../repo.git'
                elif mutation == 'dataset_repo':
                    release['dataset_repo'] = '../other'
                elif mutation == 'secret':
                    release['HF_TOKEN'] = 'not-for-the-notebook'
                else:
                    release['model_revision'] = 'd' * 40
                output = Path(directory) / 'invalid.ipynb'
                with self.assertRaises(ValueError):
                    build_hub_notebook(release, output)
                self.assertFalse(output.exists())
        for options in [{'mode': 'unknown'}, {'expected_gpu': 'T4'}, {'mode': 'l4_test', 'expected_gpu': 'A100'},
                        {'mode': 'l4_test', 'expected_gpu': 'L4', 'calibration_run': 'MyDrive/sealed', 'calibration_sha256': 'b' * 64},
                        {'mode': 'sft'}, {'mode': 'sft', 'calibration_run': 'MyDrive/sealed', 'calibration_sha256': 'b' * 64},
                        {'mode': 'sft', 'calibration_run': 'MyDrive/Ariadne/experiments/calibrated', 'calibration_sha256': 'bad'}]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.notebook(directory, **options)

    def test_existing_notebook_is_preserved_instead_of_overwritten(self):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing.ipynb'
            output.write_bytes(b'original notebook')
            with self.assertRaises(FileExistsError):
                build_hub_notebook(self.hub_release(), output)
            self.assertEqual(output.read_bytes(), b'original notebook')

    def test_pending_sft_stops_before_install_unpack_or_start(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory, mode='sft', allow_pending_calibration=True)
            scope, commands = {}, []
            exec(cells['parameters'], scope)
            with self.assertRaisesRegex(ValueError, '校准'):
                self.execute(cells['bootstrap'], scope, mounted=True,
                             subprocess_run=lambda *a, **kw: commands.append(a))
            self.assertEqual(commands, [])

    def test_cached_runtime_from_another_commit_requires_kernel_restart_before_import(self):
        from pathlib import PurePosixPath
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = {}
            exec(cells['parameters'], scope)
            content = Path(directory) / 'content'
            source = content / ('ariadne_code_' + 'a' * 40)
            source.mkdir(parents=True)
            def local_path(value):
                return content if str(value) == '/content' else Path(value)
            def run(argv, **kwargs):
                return SimpleNamespace(returncode=0, stdout='a' * 40 if argv[-1] == 'HEAD' else '')
            cached = SimpleNamespace(__file__=str(content / 'ariadne_code_other/experiments/colab/notebook_runtime.py'))
            before = list(sys.path)
            with patch.dict(sys.modules, {'notebook_runtime': cached}), self.assertRaisesRegex(RuntimeError, '重启'):
                self.execute(cells['bootstrap'], scope, subprocess_run=run,
                    pathlib=SimpleNamespace(Path=local_path, PurePosixPath=PurePosixPath))
            self.assertEqual(sys.path, before)
            self.assertNotIn('source_dir', scope['RELEASE'])




    def test_monitor_waits_for_real_exit_and_escapes_status_html(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            exit_path = scope['root'] / 'evidence/supervisor_exit.json'
            receipt = exit_path.read_text()
            exit_path.unlink()
            sleeps, commands = [], []
            clock = SimpleNamespace(monotonic=lambda: len(sleeps) * 20,
                sleep=lambda seconds: (sleeps.append(seconds), exit_path.write_text(receipt)))
            actual_import = builtins.__import__
            def importing(name, *args, **kwargs):
                return clock if name == 'time' else actual_import(name, *args, **kwargs)
            def run(argv, **kwargs):
                commands.append(argv)
                return SimpleNamespace(returncode=0, stdout=json.dumps({'supervisor': {'status': 'running',
                    'stage': '<script>stage</script>', 'completed_stages': ['setup'], 'total_stages': 3},
                    'short': {'optimizer_steps': 2, 'dev_evaluations': [{'loss': 1.2}], 'best': {'step': 2}},
                    'native_sft_gate': {'schema_version': 'native-sft-resource-gate-v1', 'status': 'passed',
                        'stage': 'completed', 'training_audit': {'optimizer_steps': 2, 'consumed_sequences': 16},
                        'best_step': 1, 'checkpoint_reload_verified': True, 'formal_training_completed': False,
                        'formal_training_requires_fresh_base': True, 'quality_improvement_measured': False},
                    'runner_liveness': {'status': 'running'},
                    'recent_log': '<script>unsafe</script>'}), stderr='')
            with patch('builtins.__import__', side_effect=importing):
                self.execute(cells['monitor'], scope, subprocess_run=run)
            self.assertEqual(sleeps, [20])
            self.assertEqual(len(commands), 2)
            self.assertTrue(all(argv[argv.index('--action') + 1] == 'status' for argv in commands))
            self.assertIn('&lt;script&gt;unsafe&lt;/script&gt;', scope['rendered'][-1])
            self.assertNotIn('<script>', scope['rendered'][-1])
            import html
            displayed = json.loads(html.unescape(scope['rendered'][-1].split('<pre>', 1)[1].split('</pre>', 1)[0]))
            self.assertEqual(displayed['native_sft_gate']['training_audit']['optimizer_steps'], 2)
            self.assertEqual(displayed['native_sft_gate']['best_step'], 1)
            self.assertTrue(displayed['native_sft_gate']['checkpoint_reload_verified'])
            self.assertFalse(displayed['native_sft_gate']['formal_training_completed'])
            self.assertEqual(scope['lifecycle'], [])

    def test_monitor_timeout_or_interrupt_never_releases(self):
        for interrupt in [False, True]:
            with self.subTest(interrupt=interrupt), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                (scope['root'] / 'evidence/supervisor_exit.json').unlink()
                ticks = iter([0, 1, 21801])
                def sleep(_):
                    if interrupt:
                        raise KeyboardInterrupt()
                clock = SimpleNamespace(monotonic=lambda: next(ticks), sleep=sleep)
                actual_import = builtins.__import__
                def importing(name, *args, **kwargs):
                    return clock if name == 'time' else actual_import(name, *args, **kwargs)
                with patch('builtins.__import__', side_effect=importing), \
                        self.assertRaises(KeyboardInterrupt if interrupt else TimeoutError):
                    self.execute(cells['monitor'], scope, subprocess_run=lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout='{"supervisor":{"status":"running"},"runner_liveness":{"status":"running"}}', stderr=''))
                self.assertEqual(scope['lifecycle'], [])

    def test_monitor_stops_when_supervisor_never_started_or_dies_between_observations(self):
        for statuses in [('start_failed',), ('unknown',), ('running', 'dead')]:
            with self.subTest(statuses=statuses), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                (scope['root'] / 'evidence/supervisor_exit.json').unlink()
                sleeps, observations = [], []
                readings = iter(statuses)
                ticks = iter([0, 1, 21, 21801])
                clock = SimpleNamespace(monotonic=lambda: next(ticks), sleep=sleeps.append)
                actual_import = builtins.__import__
                def importing(name, *args, **kwargs):
                    return clock if name == 'time' else actual_import(name, *args, **kwargs)
                def run(argv, **kwargs):
                    observations.append(argv)
                    status = next(readings)
                    return SimpleNamespace(returncode=0, stdout=json.dumps({
                        'supervisor': {'status': 'running', 'stage': 'setup', 'completed_stages': []}
                                      if status in ('running', 'dead') else None,
                        'runner_liveness': {'status': status}, 'recent_log': 'fixture process log'}), stderr='')
                with patch('builtins.__import__', side_effect=importing), self.assertRaisesRegex(RuntimeError, '接回'):
                    self.execute(cells['monitor'], scope, subprocess_run=run)
                self.assertEqual(len(observations), len(statuses))
                self.assertEqual(sleeps, [20] if statuses[0] == 'running' else [])
                self.assertEqual(scope['lifecycle'], [])

    def test_interrupted_final_receipt_stops_monitor_and_refuses_release(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory, status='interrupted')
            with self.assertRaises(RuntimeError):
                self.execute(cells['monitor'], scope, subprocess_run=lambda *a, **kw:
                    SimpleNamespace(returncode=0, stdout='{"runner_liveness":{"status":"terminal"}}', stderr=''))
            with self.assertRaises(RuntimeError):
                self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('flush'))
            self.assertEqual(scope['lifecycle'], [])

    def test_release_requires_terminal_persisted_owned_archive_and_complete_best(self):
        mutations = ['missing_exit', 'busy', 'persistence', 'unpublished', 'owner', 'drive_exit',
                     'sha', 'bytes', 'archive_path', 'missing_claim', 'foreign_claim',
                     'root_claim', 'drive_claim', 'hash_claim', 'extra_claim']
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                root, drive_run = scope['root'], scope['drive_run']
                if mutation == 'missing_claim':
                    (root.parent / '.ariadne_phase2_owner.json').unlink()
                elif mutation == 'foreign_claim':
                    (root.parent / '.ariadne_phase2_owner.json').write_text('{"run_id":"another-kernel"}')
                elif mutation.endswith('_claim'):
                    claim_path = root.parent / '.ariadne_phase2_owner.json'
                    claim = json.loads(claim_path.read_text())
                    key, value = {'root_claim': ('root', 'another-root'), 'drive_claim': ('drive_run', 'another-drive'),
                        'hash_claim': ('bundle_manifest_sha256', 'f' * 64), 'extra_claim': ('extra', True)}[mutation]
                    claim[key] = value
                    claim_path.write_text(json.dumps(claim))
                elif mutation == 'missing_exit':
                    (root / 'evidence/supervisor_exit.json').unlink()
                elif mutation in ('busy', 'persistence', 'unpublished'):
                    receipt = json.loads((root / 'evidence/supervisor_exit.json').read_text())
                    key, value = {'busy': ('status', 'running'), 'persistence': ('persistence_status', 'failed'),
                                  'unpublished': ('unpublished_checkpoints', ['short/checkpoint-2'])}[mutation]
                    receipt[key] = value
                    (root / 'evidence/supervisor_exit.json').write_text(json.dumps(receipt))
                elif mutation == 'owner':
                    (drive_run / 'OWNER.json').write_text('{"run_id":"unrelated"}')
                elif mutation == 'drive_exit':
                    (drive_run / 'supervisor_exit.json').write_text('{}')
                else:
                    archive = json.loads((drive_run / 'latest_archive.json').read_text())
                    archive[{'sha': 'sha256', 'bytes': 'bytes', 'archive_path': 'relative_path'}[mutation]] = \
                        {'sha': 'f' * 64, 'bytes': 999, 'archive_path': '../elsewhere.zip'}[mutation]
                    (drive_run / 'latest_archive.json').write_text(json.dumps(archive))
                with self.assertRaises((RuntimeError, ValueError, FileNotFoundError)):
                    self.execute(cells['release'], scope,
                        flush=lambda **kw: scope['lifecycle'].append('flush'))
                self.assertEqual(scope['lifecycle'], [])
                if mutation != 'missing_claim':
                    self.assertTrue((root.parent / '.ariadne_phase2_owner.json').exists())

    def test_flush_failure_or_still_mounted_records_failure_and_keeps_runtime(self):
        for failure in ['timeout', 'interrupt', 'still_mounted']:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                def flush(**kwargs):
                    scope['lifecycle'].append(('flush', kwargs))
                    if failure == 'timeout':
                        raise TimeoutError('Drive did not flush')
                    if failure == 'interrupt':
                        raise KeyboardInterrupt()
                with self.assertRaises((TimeoutError, RuntimeError, KeyboardInterrupt)):
                    self.execute(cells['release'], scope, flush=flush, mounted=True if failure == 'still_mounted' else None)
                self.assertEqual(scope['lifecycle'], [('flush', {'timeout_ms': 60000})])
                evidence = scope['root'] / 'evidence'
                self.assertEqual(json.loads((evidence / 'browser_flush_started.json').read_text())['status'], 'started')
                self.assertEqual(json.loads((evidence / 'browser_flush_failed.json').read_text(encoding='utf-8'))['status'], 'failed')
                self.assertFalse((evidence / 'browser_flush_succeeded.json').exists())
                self.assertTrue((scope['root'].parent / '.ariadne_phase2_owner.json').exists())

    def test_claim_changed_during_flush_is_preserved_and_never_releases_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            claim_path = scope['root'].parent / '.ariadne_phase2_owner.json'
            def flush(**kwargs):
                scope['lifecycle'].append(('flush', kwargs))
                claim_path.write_text('{"run_id":"another-kernel"}')
            with self.assertRaisesRegex(ValueError, 'VM ownership'):
                self.execute(cells['release'], scope, flush=flush)
            self.assertEqual(scope['lifecycle'], [('flush', {'timeout_ms': 60000})])
            self.assertEqual(json.loads(claim_path.read_text()), {'run_id': 'another-kernel'})

    def test_verified_success_or_failed_experiment_releases_only_owned_session_after_flush(self):
        for status in ['succeeded', 'failed']:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory, status=status)
                def flush(**kwargs):
                    scope['lifecycle'].append(('flush', kwargs))
                def run(argv, **kwargs):
                    scope['lifecycle'].append(('command', argv))
                    return SimpleNamespace(returncode=0)
                self.execute(cells['release'], scope, flush=flush, subprocess_run=run)
                self.assertEqual(scope['lifecycle'], [('flush', {'timeout_ms': 60000}),
                    ('command', ['tmux', 'kill-session', '-t', '=ariadne-phase2-fixture']), 'unassign'])
                self.assertFalse((scope['root'].parent / '.ariadne_phase2_owner.json').exists())
                self.assertEqual(json.loads((scope['root'] / 'evidence/browser_flush_succeeded.json').read_text())['status'], 'succeeded')

    def test_unmounted_without_verified_local_receipt_fails_before_reading_missing_owner(self):
        for orphan_receipt in [False, True]:
            with self.subTest(orphan_receipt=orphan_receipt), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                (scope['drive_run'] / 'OWNER.json').unlink()
                if orphan_receipt:
                    (scope['root'] / 'evidence/browser_unassign_requested.json').write_text('{"status":"unassign_requested"}')
                with self.assertRaisesRegex(RuntimeError, '挂载'):
                    self.execute(cells['release'], scope, mounted=False,
                        flush=lambda **kw: scope['lifecycle'].append('flush'))
                self.assertEqual(scope['lifecycle'], [])
                self.assertFalse((scope['drive_run'] / 'OWNER.json').exists())

    def test_repeated_release_after_unassign_request_never_repeats_destructive_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            def flush(**kwargs):
                scope['lifecycle'].append('flush')
                scope['drive_run'].rename(scope['drive_run'].with_name('unmounted-drive'))
            def run(argv, **kwargs):
                scope['lifecycle'].append('kill-owned-tmux')
                return SimpleNamespace(returncode=0)
            self.execute(cells['release'], scope, flush=flush, subprocess_run=run)
            first = list(scope['lifecycle'])
            self.execute(cells['release'], scope, flush=flush, subprocess_run=run)
            self.assertEqual(scope['lifecycle'], first)
            self.assertEqual(scope['release_result']['status'], 'unassign_requested')
            self.assertFalse(scope['release_result']['service_release_confirmed'])
            evidence = scope['root'] / 'evidence'
            for name in ['browser_release_validation', 'browser_flush_succeeded', 'browser_tmux_succeeded',
                         'browser_unassign_requested', 'browser_claim_succeeded']:
                self.assertIsInstance(json.loads((evidence / (name + '.json')).read_text(encoding='utf-8')), dict)

    def test_unassign_exception_preserves_claim_and_never_replays_unknown_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            claim = scope['root'].parent / '.ariadne_phase2_owner.json'
            def flush(**kwargs):
                scope['lifecycle'].append('flush')
                scope['drive_run'].rename(scope['drive_run'].with_name('unmounted-drive'))
            def run(argv, **kwargs):
                scope['lifecycle'].append('kill-owned-tmux')
                return SimpleNamespace(returncode=0)
            def fail_unassign():
                raise OSError('SDK request failed')
            with self.assertRaisesRegex(OSError, 'SDK'):
                self.execute(cells['release'], scope, flush=flush, subprocess_run=run, unassign=fail_unassign)
            self.assertTrue(claim.exists())
            failed = json.loads((scope['root'] / 'evidence/browser_unassign_unknown.json').read_text(encoding='utf-8'))
            self.assertEqual(failed['error_type'], 'OSError')
            with self.assertRaisesRegex(RuntimeError,'未知'):
                self.execute(cells['release'], scope, flush=flush, subprocess_run=run)
            self.assertEqual(scope['lifecycle'], ['flush', 'kill-owned-tmux', 'unassign'])
            self.assertTrue(claim.exists())

    def test_unmounted_retry_rejects_tampered_validation_or_foreign_claim(self):
        for mutation in ['validation', 'foreign_claim', 'missing_flush', 'flush_attempt', 'terminal', 'input_bundle', 'unknown_request']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                def fail_unassign():
                    raise OSError('retry fixture')
                with self.assertRaises(OSError):
                    self.execute(cells['release'], scope, flush=lambda **kw: None, unassign=fail_unassign)
                first = list(scope['lifecycle'])
                evidence = scope['root'] / 'evidence'
                if mutation == 'validation':
                    path = evidence / 'browser_release_validation.json'
                    validation = json.loads(path.read_text(encoding='utf-8'))
                    validation['archive']['bytes'] = 999
                    path.write_text(json.dumps(validation), encoding='utf-8')
                elif mutation == 'foreign_claim':
                    (scope['root'].parent / '.ariadne_phase2_owner.json').write_text('{"run_id":"another"}')
                elif mutation == 'missing_flush':
                    (evidence / 'browser_flush_succeeded.json').unlink()
                elif mutation == 'flush_attempt':
                    path = evidence / 'browser_flush_succeeded.json'
                    receipt = json.loads(path.read_text(encoding='utf-8'))
                    receipt['attempt_id'] = 'foreign-flush'
                    path.write_text(json.dumps(receipt), encoding='utf-8')
                elif mutation == 'terminal':
                    path = evidence / 'supervisor_exit.json'
                    path.write_bytes(path.read_bytes() + b' ')
                elif mutation == 'input_bundle':
                    scope['RELEASE']['sha256'] = 'f' * 64
                else:
                    (evidence / 'browser_unassign_unknown.json').unlink()
                with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
                    self.execute(cells['release'], scope, flush=lambda **kw: None)
                self.assertEqual(scope['lifecycle'], first)

    def test_postflush_tmux_failure_is_recorded_and_retry_does_not_touch_unmounted_drive(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            def flush(**kwargs):
                scope['lifecycle'].append('flush')
                scope['drive_run'].rename(scope['drive_run'].with_name('unmounted-drive'))
            def fail_tmux(argv, **kwargs):
                scope['lifecycle'].append('tmux-failed')
                raise OSError('tmux unavailable')
            with self.assertRaisesRegex(OSError, 'tmux'):
                self.execute(cells['release'], scope, flush=flush, subprocess_run=fail_tmux)
            failed = json.loads((scope['root'] / 'evidence/browser_tmux_failed.json').read_text(encoding='utf-8'))
            self.assertEqual(failed['status'], 'failed')
            self.assertTrue((scope['root'].parent / '.ariadne_phase2_owner.json').exists())
            self.execute(cells['release'], scope, flush=flush)
            self.assertEqual(scope['lifecycle'], ['flush', 'tmux-failed', 'unassign'])

    def test_claim_cleanup_failure_retries_only_cleanup_after_unassign_returned(self):
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope = self.scope(directory)
            claim = scope['root'].parent / '.ariadne_phase2_owner.json'
            actual_unlink = Path.unlink
            def unlink(path, *args, **kwargs):
                if path == claim:
                    raise OSError('claim cleanup unavailable')
                return actual_unlink(path, *args, **kwargs)
            with patch('pathlib.Path.unlink', new=unlink), self.assertRaisesRegex(OSError, 'claim cleanup'):
                self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('flush'))
            self.assertTrue(claim.exists())
            requested = json.loads((scope['root'] / 'evidence/browser_unassign_requested.json').read_text(encoding='utf-8'))
            failed = json.loads((scope['root'] / 'evidence/browser_claim_failed.json').read_text(encoding='utf-8'))
            self.assertEqual(requested['status'], 'unassign_requested')
            self.assertEqual(failed['error_type'], 'OSError')
            first = list(scope['lifecycle'])
            self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('unexpected-flush'))
            self.assertEqual(scope['lifecycle'], first)
            self.assertFalse(claim.exists())

    def test_native_gate_best_manifest_and_all_state_files_are_verified_before_flush(self):
        for mutation in ['valid', 'corrupt_adapter', 'missing_complete']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory)
                _, folder, _, _ = self.best_fixture(scope)
                if mutation == 'corrupt_adapter':
                    (folder / 'adapter_model.safetensors').write_bytes(b'tampered')
                elif mutation == 'missing_complete':
                    (folder / 'COMPLETE.json').unlink()
                if mutation == 'valid':
                    self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('flush'))
                    proof = json.loads((scope['root'] / 'evidence/browser_release_validation.json').read_text(encoding='utf-8'))
                    self.assertEqual(len(proof['best_proofs']), 1)
                    self.assertEqual(proof['best_proofs'][0]['relative_path'],
                        'native_gate/best/long-seed17/checkpoint-1/COMPLETE.json')
                    self.assertEqual(proof['best_proofs'][0]['files']['optimizer.pt']['bytes'], 1)
                else:
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('flush'))
                    self.assertEqual(scope['lifecycle'], [])

    def best_fixture(self, scope, *, native=True):
        relative = 'native_gate/long' if native else 'short'
        plan_path = scope['root'] / ('experiments/ms_swift/.cache/paired/' + relative + '/plan/launch_plan.json')
        local = plan_path.parent / 'checkpoints/checkpoint-1'
        local.mkdir(parents=True)
        plan_path.write_text(json.dumps({'checkpoint_dir': str(local.parent), 'output_dir': str(plan_path.parent)}))
        plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        owner = 'plan-' + plan_sha
        store = scope['drive_run'] / ('native_gate/best/long-seed17' if native else 'best/short-seed17')
        folder = store / 'checkpoint-1'
        folder.mkdir(parents=True)
        (store / 'OWNER.json').write_text(json.dumps({'owner': owner}))
        files = {}
        for name in ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                     'scheduler.pt', 'rng_state.pth', 'trainer_state.json']:
            data = (json.dumps({'global_step': 1, 'best_global_step': 1, 'best_metric': 1.0}).encode()
                    if name == 'trainer_state.json' else b'x')
            (folder / name).write_bytes(data)
            (local / name).write_bytes(data)
            files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
        complete = {'schema_version': 'complete-best-v1', 'owner': owner, 'step': 1, 'eval_loss': 1.0,
                    'files': files, 'provenance': {'plan_sha256': plan_sha}}
        (folder / 'COMPLETE.json').write_text(json.dumps(complete))
        audit = plan_path.parent / 'training_audit'
        audit.mkdir()
        (audit / 'best.json').write_text(json.dumps(complete))
        return store, folder, plan_path, local

    def test_missing_native_or_formal_store_and_incomplete_local_checkpoint_block_release(self):
        for mutation in ['missing_native_best', 'missing_formal_store', 'incomplete_local', 'wrong_provenance']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                cells, _ = self.notebook(directory)
                scope = self.scope(directory, status='failed' if mutation == 'incomplete_local' else 'succeeded')
                store, folder, plan, local = self.best_fixture(scope, native=mutation != 'missing_formal_store')
                if mutation == 'missing_native_best':
                    store.parent.rename(store.parent.with_name('missing-native-best'))
                elif mutation == 'missing_formal_store':
                    store.rename(store.with_name('missing-short-store'))
                elif mutation == 'incomplete_local':
                    (local / 'optimizer.pt').unlink()
                else:
                    for path in [folder / 'COMPLETE.json', plan.parent / 'training_audit/best.json']:
                        record = json.loads(path.read_text())
                        record['provenance']['plan_sha256'] = 'f' * 64
                        path.write_text(json.dumps(record))
                with self.assertRaises((ValueError, FileNotFoundError, RuntimeError)):
                    self.execute(cells['release'], scope, flush=lambda **kw: scope['lifecycle'].append('flush'))
                self.assertEqual(scope['lifecycle'], [])
                self.assertTrue((scope['root'].parent / '.ariadne_phase2_owner.json').exists())


if __name__ == '__main__':
    unittest.main()
