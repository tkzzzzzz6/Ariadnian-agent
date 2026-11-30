"""执行自动入口单元格；硬件探测只替换外部边界，不申请 GPU。"""
import builtins
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class AutoNotebookTests(unittest.TestCase):
    def release(self, **changes):
        return {'code_repo': 'https://github.com/example/experiment.git', 'code_revision': 'a' * 40,
                'dataset_repo': 'example/internal', 'dataset_revision': 'b' * 40,
                'material_manifest_sha256': 'c' * 64,
                'model_revision': '433813a669639fd7eaa83155828e9000ed357d53', **changes}

    def notebook(self, **options):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'auto.ipynb'
            try:
                build_hub_notebook(self.release(**options.pop('release', {})), output,
                                   mode='pilot', expected_gpu=options.pop('expected_gpu', 'auto'), **options)
            except ValueError as error:
                self.fail('pilot 自动入口尚未实现：' + str(error))
            data = json.loads(output.read_text(encoding='utf-8'))
        cells = {cell['metadata']['tags'][0]: ''.join(cell['source'])
                 for cell in data['cells'] if cell['cell_type'] == 'code'}
        return cells, data

    def hardware(self, source, scope, *, supported=True, gpu='L4'):
        selection = {'supported': supported, 'expected_gpu': gpu,
                     'reason': 'Fixed 8K BF16 LoRA' if supported else 'Insufficient free memory',
                     'observed': {'name': 'NVIDIA ' + gpu, 'total_mib': 23034, 'free_mib': 22000}}
        calls = []
        def recommend():
            calls.append('detect')
            return selection
        def validate(value):
            calls.append('validate')
            if not value['supported']:
                raise ValueError(value['reason'])
        module = SimpleNamespace(recommend_gpu=recommend, validate_selection=validate)
        original = builtins.__import__
        def importing(name, *args, **kwargs):
            return module if name == 'hardware_profile' else original(name, *args, **kwargs)
        output = io.StringIO()
        with patch('builtins.__import__', side_effect=importing), redirect_stdout(output):
            exec(source, scope)
        return selection, calls, output.getvalue()

    def test_auto_preview_precedes_drive_secrets_and_all_dependency_installation(self):
        cells, data = self.notebook()
        tags = list(cells)
        self.assertLess(tags.index('bootstrap'), tags.index('hardware'))
        self.assertLess(tags.index('hardware'), tags.index('mount'))
        self.assertLess(tags.index('hardware'), tags.index('dependencies'))
        scope = {}
        exec(cells['parameters'], scope)
        selection, calls, printed = self.hardware(cells['hardware'], scope)
        self.assertEqual(calls, ['detect', 'validate'])
        self.assertEqual(scope['GPU_SELECTION'], selection)
        self.assertIn('NVIDIA L4', printed)
        self.assertIn('22000', printed)
        self.assertIn('8K BF16 LoRA', printed)
        self.assertEqual(scope['RELEASE']['mode'], 'pilot')
        self.assertEqual(scope['RELEASE']['expected_gpu'], 'auto')
        self.assertNotIn('gpuType', data['metadata']['colab'])

    def test_pending_material_allows_hardware_preview_but_blocks_before_drive_or_install(self):
        cells, _ = self.notebook(release={'dataset_revision': None}, allow_pending_material=True)
        scope = {}
        exec(cells['parameters'], scope)
        self.hardware(cells['hardware'], scope)
        with self.assertRaisesRegex(ValueError, 'HF'), patch('subprocess.run') as commands:
            exec(cells['material-check'], scope)
        self.assertFalse(commands.called)
        with self.assertRaisesRegex(ValueError, 'HF'), patch('subprocess.run') as commands:
            scope.update(subprocess=__import__('subprocess'), sys=sys, git_env={})
            exec(cells['dependencies'], scope)
        self.assertFalse(commands.called)

    def test_unsupported_device_prints_reason_then_stops(self):
        cells, _ = self.notebook()
        scope = {}
        exec(cells['parameters'], scope)
        with self.assertRaisesRegex(ValueError, 'Insufficient free memory'):
            self.hardware(cells['hardware'], scope, supported=False)
        self.assertFalse(scope['GPU_SELECTION']['supported'])

    def test_resume_uses_bound_original_selection_without_recommending_busy_gpu(self):
        cells, _ = self.notebook()
        scope = {}
        exec(cells['parameters'], scope)
        scope['RESUME_RUN_ID'] = 'phase2_existing'
        selection, calls, printed = self.hardware(cells['hardware'], scope, supported=False)
        self.assertEqual(calls, [])
        self.assertIsNone(scope['GPU_SELECTION'])
        self.assertIn('接回', printed)

    def test_concrete_pilot_does_not_silently_accept_another_gpu(self):
        cells, _ = self.notebook(expected_gpu='A100')
        scope = {}
        exec(cells['parameters'], scope)
        with self.assertRaisesRegex(ValueError, 'GPU|显卡'):
            self.hardware(cells['hardware'], scope, gpu='L4')

    def test_preparation_passes_selection_to_versioned_runtime_and_drops_token(self):
        cells, _ = self.notebook()
        scope = {}
        exec(cells['parameters'], scope)
        selection, _, _ = self.hardware(cells['hardware'], scope)
        calls = []
        def prepare(release, **kwargs):
            calls.append((release, kwargs))
            return {'run_id': 'unit', 'drive_run': '/unit/drive'}
        module = SimpleNamespace(prepare=prepare, start=lambda *a, **kw: None)
        original = builtins.__import__
        def importing(name, *args, **kwargs):
            return module if name == 'notebook_runtime' else original(name, *args, **kwargs)
        scope['HF_TOKEN'] = 'never-print-unit-token'
        with patch('builtins.__import__', side_effect=importing), redirect_stdout(io.StringIO()):
            exec(cells['prepare'], scope)
        self.assertEqual(calls[0][1]['gpu_selection'], selection)
        self.assertIsNone(scope['HF_TOKEN'])

    def test_auto_cells_are_compilable_thin_and_unexecuted(self):
        cells, data = self.notebook()
        self.assertLessEqual(sum(len(source.splitlines()) for source in cells.values()), 70)
        for cell in data['cells']:
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                compile(source, '<auto-cell>', 'exec')
                self.assertLessEqual(len(source.splitlines()), 30)
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
        self.assertIn('hardware_profile', cells['bootstrap'])

    def bootstrap(self, source, scope, *, cached_hardware=None):
        commands = []
        def git(argv, **kwargs):
            commands.append(argv)
            return SimpleNamespace(stdout='a' * 40 + '\n', returncode=0)
        cached = {name: None for name in ('notebook_runtime', 'notebook_lifecycle', 'phase2_material', 'hub_auth')}
        cached['hardware_profile'] = cached_hardware
        with patch.dict(sys.modules, cached), patch.object(sys, 'path', list(sys.path)), \
                patch('subprocess.run', side_effect=git):
            exec(source, scope)
        return commands

    def test_pending_material_bootstrap_can_fetch_only_fixed_public_code_for_preview(self):
        cells, _ = self.notebook(release={'dataset_revision': None}, allow_pending_material=True)
        scope = {}
        exec(cells['parameters'], scope)
        commands = self.bootstrap(cells['bootstrap'], scope)
        self.assertTrue(any('rev-parse' in argv for argv in commands))
        self.assertFalse(any('pip' in argv or 'huggingface_hub' in argv for argv in commands))
        self.assertEqual(scope['RELEASE']['source_dir'], str(scope['SOURCE']))

    def test_other_commit_hardware_module_in_kernel_prevents_reuse(self):
        cells, _ = self.notebook()
        scope = {}
        exec(cells['parameters'], scope)
        with self.assertRaisesRegex(RuntimeError, 'kernel'):
            self.bootstrap(cells['bootstrap'], scope,
                           cached_hardware=SimpleNamespace(__file__='/different-commit/hardware_profile.py'))

    def test_auto_gpu_is_rejected_for_full_sft(self):
        from phase2_notebook import build_hub_notebook
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_hub_notebook(self.release(), Path(tmp)/'bad.ipynb', mode='sft', expected_gpu='auto',
                    calibration_run='MyDrive/Ariadne/experiments/old', calibration_sha256='d'*64)

    def test_hf_web_auth_runs_after_dependencies_before_drive_and_does_not_embed_token(self):
        cells, _=self.notebook()
        tags=list(cells)
        self.assertIn('hf-auth',tags)
        self.assertLess(tags.index('dependencies'),tags.index('hf-auth'))
        self.assertLess(tags.index('hf-auth'),tags.index('mount'))
        scope={};exec(cells['parameters'],scope)
        authenticate=__import__('unittest.mock',fromlist=['Mock']).Mock(return_value='unit-ephemeral-secret')
        module=SimpleNamespace(authenticate=authenticate)
        original=builtins.__import__
        def importing(name,*args,**kwargs):return module if name=='hub_auth' else original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=importing),redirect_stdout(io.StringIO()) as output:
            exec(cells['hf-auth'],scope)
        self.assertEqual(scope['HF_TOKEN'],'unit-ephemeral-secret')
        authenticate.assert_called_once_with(scope['RELEASE'])
        self.assertNotIn('unit-ephemeral-secret',output.getvalue())
        self.assertNotIn('userdata',cells['mount'])
        self.assertIn('hub_auth',cells['bootstrap'])

    def test_resume_never_requests_fresh_hf_credentials_or_browser_authorization(self):
        cells, _=self.notebook()
        scope={};exec(cells['parameters'],scope);scope['RESUME_RUN_ID']='phase2_existing'
        authenticate=__import__('unittest.mock',fromlist=['Mock']).Mock(return_value='unit-unused-secret')
        original=builtins.__import__
        def importing(name,*args,**kwargs):
            return SimpleNamespace(authenticate=authenticate) if name=='hub_auth' else original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=importing),redirect_stdout(io.StringIO()):
            exec(cells['hf-auth'],scope)
        authenticate.assert_not_called()
        self.assertIsNone(scope['HF_TOKEN'])
