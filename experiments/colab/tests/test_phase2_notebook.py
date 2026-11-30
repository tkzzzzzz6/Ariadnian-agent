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
    def test_notebook_bytes_use_lf_before_the_release_hash_is_bound(self):
        from phase2_notebook import build_notebook
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'phase2.ipynb'
            build_notebook('MyDrive/Ariadne/release/bundle.zip','a'*64,target)
            self.assertFalse(b'\r\n' in target.read_bytes())

    def notebook(self, directory, **kwargs):
        from phase2_notebook import build_notebook
        output = Path(directory) / 'phase2.ipynb'
        build_notebook('MyDrive/Ariadne/release/bundle.zip', 'a' * 64, output, **kwargs)
        data = json.loads(output.read_text(encoding='utf-8'))
        return {cell['metadata']['tags'][0]: ''.join(cell['source'])
                for cell in data['cells'] if cell['cell_type'] == 'code'}, data

    def execute(self, source, scope, *, flush=None, mounted=False, subprocess_run=None, pathlib=None):
        from pathlib import PurePosixPath
        if pathlib is None and 'root' in scope:
            def local_path(value):
                return (scope['root'].parent / '.ariadne_phase2_owner.json'
                        if str(value) == '/content/.ariadne_phase2_owner.json' else Path(value))
            pathlib = SimpleNamespace(Path=local_path, PurePosixPath=PurePosixPath)
        actual_import = builtins.__import__
        scope.setdefault('rendered', [])
        scope.setdefault('lifecycle', [])

        def importing(name, *args, **kwargs):
            if name == 'pathlib' and pathlib is not None:
                return pathlib
            if name == 'IPython.display':
                return SimpleNamespace(HTML=lambda value: value, clear_output=lambda **kw: None,
                                       display=scope['rendered'].append)
            if name == 'google.colab':
                return SimpleNamespace(drive=SimpleNamespace(flush_and_unmount=flush),
                    runtime=SimpleNamespace(unassign=lambda: scope['lifecycle'].append('unassign')))
            return actual_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=importing), \
                patch('os.path.ismount', return_value=mounted), \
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
            'unpublished_checkpoints': [] if unpublished is None else unpublished}
        (root / 'evidence/supervisor_exit.json').write_text(json.dumps(receipt))
        (drive_run / 'supervisor_exit.json').write_text(json.dumps(receipt))
        (drive_run / 'artifacts').mkdir()
        (drive_run / 'artifacts' / 'fixture.zip').write_bytes(b'fixture')
        (drive_run / 'latest_archive.json').write_text(json.dumps({'relative_path': 'artifacts/fixture.zip',
            'sha256': hashlib.sha256(b'fixture').hexdigest(), 'bytes': 7,
            'best_stored_separately': True}))
        return {'root': root, 'drive_run': drive_run, 'run_id': 'fixture',
                'driver': root / 'experiments/colab/phase2_job.py', 'RELEASE_RUNTIME': True}

    def test_generates_compilable_calibration_and_sft_configuration(self):
        for mode, gpu in [('calibration', 'L4'), ('calibration', 'A100'), ('sft', 'A100')]:
            with self.subTest(mode=mode, gpu=gpu), tempfile.TemporaryDirectory() as directory:
                options = {'mode': mode, 'expected_gpu': gpu}
                if mode == 'sft':
                    options.update(calibration_run='MyDrive/Ariadne/calibration/sealed', calibration_sha256='b' * 64)
                cells, data = self.notebook(directory, **options)
                for source in cells.values():
                    compile(source, '<phase2-cell>', 'exec')
                config = {}
                exec(cells['parameters'], config)
                self.assertEqual(config['RELEASE']['mode'], mode)
                self.assertEqual(config['RELEASE']['expected_gpu'], gpu)
                self.assertEqual(data['metadata']['colab']['gpuType'], gpu)
                self.assertEqual(config['RESUME_RUN_ID'], None)

    def test_rejects_unsafe_paths_gpu_and_unsealed_sft_without_writing(self):
        from phase2_notebook import build_notebook
        for path in ['../bundle.zip', '/MyDrive/a.zip', 'MyDrive/../a.zip', 'MyDrive\\a.zip',
                     'MyDrive/a:evil', 'MyDrive//a.zip', 'MyDrive/./a.zip', 'MyDrive/a\n.zip']:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'invalid.ipynb'
                with self.assertRaises(ValueError):
                    build_notebook(path, 'a' * 64, output)
                self.assertFalse(output.exists())
        for options in [{'mode': 'unknown'}, {'expected_gpu': 'T4'}, {'mode': 'sft', 'expected_gpu': 'L4'},
                        {'mode': 'sft'}, {'mode': 'sft', 'calibration_run': 'MyDrive/sealed', 'calibration_sha256': 'bad'}]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.notebook(directory, **options)

    def test_existing_notebook_is_preserved_instead_of_overwritten(self):
        from phase2_notebook import build_notebook
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing.ipynb'
            output.write_bytes(b'original notebook')
            with self.assertRaises(FileExistsError):
                build_notebook('MyDrive/Ariadne/bundle.zip', 'a' * 64, output)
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

    def test_fresh_verified_bundle_starts_once_and_resume_only_observes_original_root(self):
        from pathlib import PurePosixPath
        with tempfile.TemporaryDirectory() as directory:
            cells, _ = self.notebook(directory)
            scope, commands = {}, []
            exec(cells['parameters'], scope)
            content = Path(directory) / 'content'
            bundle = content / 'drive/MyDrive/Ariadne/release/bundle.zip'
            bundle.parent.mkdir(parents=True)
            files = {'experiments/colab/remote_job.py':
                     (Path(__file__).resolve().parents[1] / 'remote_job.py').read_bytes(),
                     'experiments/colab/phase2_job.py': b'# fixture driver\n'}
            manifest = {'schema_version': 'colab-sft-bundle-v1', 'files': {
                name: {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                for name, data in files.items()}}
            with zipfile.ZipFile(bundle, 'w') as archive:
                for name, data in files.items():
                    archive.writestr(name, data)
                archive.writestr('bundle_manifest.json', json.dumps(manifest))
            scope['RELEASE']['sha256'] = hashlib.sha256(bundle.read_bytes()).hexdigest()
            def path(value):
                value = str(value)
                return content / value.removeprefix('/content/') if value.startswith('/content/') else \
                    (content if value == '/content' else Path(value))
            startup_output = io.StringIO()
            def run(argv, **kwargs):
                commands.append(argv)
                self.assertEqual(argv[argv.index('--action') + 1], 'start')
                for label, value in [('run_id:', scope['run_id']), ('root:', scope['root']), ('Drive:', scope['drive_run'])]:
                    self.assertIn(label + ' ' + str(value), startup_output.getvalue())
                claimed = Path(argv[argv.index('--drive-run') + 1])
                claimed.mkdir(parents=True)
                (claimed / 'OWNER.json').write_text(json.dumps({'run_id': argv[argv.index('--run-id') + 1],
                    'bundle_manifest_sha256': hashlib.sha256((scope['root'] / 'bundle_manifest.json').read_bytes()).hexdigest()}))
                (content / '.ariadne_phase2_owner.json').write_text(json.dumps({
                    'run_id': argv[argv.index('--run-id') + 1], 'root': str(scope['root']),
                    'drive_run': str(claimed), 'bundle_manifest_sha256': hashlib.sha256(
                        (scope['root'] / 'bundle_manifest.json').read_bytes()).hexdigest()}))
                return SimpleNamespace(returncode=0)
            paths = SimpleNamespace(Path=path, PurePosixPath=PurePosixPath)
            with patch('shutil.which', return_value='/usr/bin/tmux'):
                with redirect_stdout(startup_output):
                    self.execute(cells['bootstrap'], scope, mounted=True, subprocess_run=run, pathlib=paths)
                original_root, original_id = scope['root'], scope['run_id']
                self.assertEqual((original_root / 'experiments/colab/phase2_job.py').read_bytes(), b'# fixture driver\n')
                self.assertEqual(commands[0][commands[0].index('--mode') + 1], 'calibration')
                self.assertEqual(commands[0][commands[0].index('--expected-gpu') + 1], 'A100')
                with self.assertRaisesRegex(RuntimeError, '接回'):
                    self.execute(cells['bootstrap'], scope, mounted=True, subprocess_run=run, pathlib=paths)
                other_kernel = {}
                exec(cells['parameters'], other_kernel)
                other_kernel['RELEASE']['sha256'] = scope['RELEASE']['sha256']
                with self.assertRaisesRegex(RuntimeError, original_id):
                    self.execute(cells['bootstrap'], other_kernel, mounted=True,
                                 subprocess_run=run, pathlib=paths)
                self.assertNotIn('root', other_kernel)
                self.assertEqual(len(commands), 1)
                scope['RESUME_RUN_ID'] = original_id
                self.execute(cells['bootstrap'], scope, mounted=True, subprocess_run=run, pathlib=paths)
                self.assertEqual(scope['root'], original_root)
                self.assertEqual(len(commands), 1)
                claim_path = content / '.ariadne_phase2_owner.json'
                original_claim = claim_path.read_bytes()
                changed_claim = json.loads(original_claim)
                changed_claim['root'] = str(content / 'different-root')
                claim_path.write_text(json.dumps(changed_claim))
                with self.assertRaisesRegex(ValueError, 'VM ownership'):
                    self.execute(cells['bootstrap'], scope, mounted=True, subprocess_run=run, pathlib=paths)
                self.assertEqual(len(commands), 1)
                claim_path.write_bytes(original_claim)
                bundle.write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    self.execute(cells['bootstrap'], scope, mounted=True, subprocess_run=run, pathlib=paths)
                self.assertEqual(len(commands), 1)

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
                    'runner_liveness': {'status': 'running'},
                    'recent_log': '<script>unsafe</script>'}), stderr='')
            with patch('builtins.__import__', side_effect=importing):
                self.execute(cells['monitor'], scope, subprocess_run=run)
            self.assertEqual(sleeps, [20])
            self.assertEqual(len(commands), 2)
            self.assertTrue(all(argv[argv.index('--action') + 1] == 'status' for argv in commands))
            self.assertIn('&lt;script&gt;unsafe&lt;/script&gt;', scope['rendered'][-1])
            self.assertNotIn('<script>', scope['rendered'][-1])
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
                    self.execute(cells['release'], scope, flush=flush, mounted=failure == 'still_mounted')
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


if __name__ == '__main__':
    unittest.main()
