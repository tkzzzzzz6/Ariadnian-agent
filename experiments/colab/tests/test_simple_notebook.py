"""简版入口只传显式数据；无需HF发布、原正式校准或硬编码显卡分支。"""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))

class SimpleNotebookTests(unittest.TestCase):
    def api(self):
        spec=importlib.util.spec_from_file_location('simple_notebook',HERE/'simple_notebook.py')
        self.assertTrue((HERE/'simple_notebook.py').exists(),'missing simple notebook entry')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def test_data_pack_preserves_only_explicit_original_bytes(self):
        module=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);assets=root/'assets';assets.mkdir()
            for name in module.ASSET_NAMES:(assets/name).write_bytes(b'{"fixture":true}\r\n')
            sources={role:root/(role+'.jsonl') for role in ('records','sources','reviews','source_reviews')}
            for path in sources.values():path.write_bytes(b'{"original":"bytes"}\r\n')
            (root/'.env').write_text('not part of the data pack')
            archive=root/'inputs.zip';receipt=module.pack_inputs(archive,assets=assets,**sources)
            self.assertEqual(receipt['sha256'],hashlib.sha256(archive.read_bytes()).hexdigest())
            with zipfile.ZipFile(archive) as packed:
                self.assertEqual(packed.read('inputs/records.jsonl'),sources['records'].read_bytes())
                self.assertFalse(any('.env' in name or name.endswith('.py') for name in packed.namelist()))
            out=module.extract_inputs(archive,receipt['sha256'],root/'restored')
            self.assertEqual((out/'assets/tokenizer.json').read_bytes(),b'{"fixture":true}\r\n')
            with self.assertRaises(FileExistsError):module.extract_inputs(archive,receipt['sha256'],out)
            with self.assertRaises(ValueError):module.extract_inputs(archive,'0'*64,root/'bad')
            self.assertFalse((root/'bad').exists())

    def test_notebook_keeps_one_config_and_visible_foreground_steps(self):
        module=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'simple.ipynb'
            module.build_notebook(path,code_revision='a'*40,input_path='MyDrive/Ariadne/test/inputs.zip',input_sha256='b'*64)
            raw=path.read_bytes();data=json.loads(raw)
            self.assertEqual(len({c['id'] for c in data['cells']}),len(data['cells']))
            for cell in data['cells']:
                if cell['cell_type']=='markdown':
                    self.assertIn('\n',''.join(cell['source']))
                    self.assertNotIn('\\n',''.join(cell['source']))
            cells=[c for c in data['cells'] if c['cell_type']=='code']
            text='\n'.join(''.join(c['source']) for c in cells)
            for cell in cells:
                compile(''.join(cell['source']),'<simple-notebook>','exec')
                self.assertEqual(cell['outputs'],[])
            self.assertNotIn(b'\r',raw)
            self.assertLessEqual(len(text.splitlines()),100)
            self.assertEqual(data['metadata']['colab']['gpuType'],'T4')
            self.assertIn('configs/t4_smoke.json',text)
            self.assertIn('simple_sft.py',text)
            self.assertNotIn('phase2_job',text);self.assertNotIn('authenticate',text)
            self.assertNotIn('min_free_mib',text);self.assertNotIn('native_gate',text)
            self.assertIn('drive.mount',text)
            self.assertIn('drive.flush_and_unmount(timeout_ms=60_000)',text)
            with self.assertRaises(FileExistsError):module.build_notebook(path,code_revision='a'*40,input_path='MyDrive/a.zip',input_sha256='b'*64)

    def gpu_notebook(self, path, gpu):
        self.api().build_notebook(path,code_revision='a'*40,input_path='MyDrive/a.zip',input_sha256='b'*64,
                                  expected_gpu=gpu)
        return json.loads(path.read_text(encoding='utf-8'))

    def execute_gpu_connection(self, data, actual, mounted):
        cells=[''.join(cell['source']) for cell in data['cells'] if cell['cell_type']=='code']
        namespace={}
        def query(command, *, text):
            self.assertEqual(command,['nvidia-smi','--query-gpu=name','--format=csv,noheader'])
            self.assertIs(text,True)
            self.assertEqual(mounted,[])
            return actual
        drive=SimpleNamespace(mount=lambda path:mounted.append(path))
        with patch('subprocess.check_output',side_effect=query), patch.dict(sys.modules,{
                'google':SimpleNamespace(), 'google.colab':SimpleNamespace(drive=drive)}):
            exec(cells[0],namespace)
            exec(cells[1],namespace)
        return namespace

    def test_each_gpu_choice_is_checked_before_drive_and_reuses_the_fp32_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index,(gpu,actual) in enumerate([('T4','Tesla T4\n'),('L4','NVIDIA L4\n'),
                    ('A100','NVIDIA A100-SXM4-40GB\n'),('A100','NVIDIA A100-PCIE-40GB\n')]):
                with self.subTest(gpu=gpu,actual=actual):
                    data=self.gpu_notebook(Path(tmp)/f'{index}.ipynb',gpu)
                    mounted=[]
                    namespace=self.execute_gpu_connection(data,actual,mounted)
                    self.assertEqual(mounted,['/content/drive'])
                    self.assertTrue(namespace['RUN_ID'].startswith(gpu.lower()+'_smoke_'))
                    self.assertEqual(data['metadata']['colab']['gpuType'],gpu)
                    self.assertIn(f'Gemma · {gpu}', ''.join(data['cells'][0]['source']))
                    text='\n'.join(''.join(cell['source']) for cell in data['cells'] if cell['cell_type']=='code')
                    self.assertIn("CONFIG = CODE/'experiments/colab/configs/t4_smoke.json'",text)
                    self.assertLessEqual(len(text.splitlines()),65)

    def test_mismatched_or_multiple_gpu_names_stop_before_drive_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index,(expected,actual) in enumerate([('T4','NVIDIA L4\n'),('L4','Tesla T4\n'),
                    ('A100','NVIDIA L4\n'),('T4','Tesla T40\n'),('L4','NVIDIA L40\n'),
                    ('A100','NVIDIA A1000\n'),('T4',''),('A100','NVIDIA A100-SXM4-40GB\nNVIDIA A100-SXM4-40GB\n')]):
                with self.subTest(expected=expected,actual=actual):
                    data=self.gpu_notebook(Path(tmp)/f'{index}.ipynb',expected)
                    mounted=[]
                    with self.assertRaises(RuntimeError):
                        self.execute_gpu_connection(data,actual,mounted)
                    self.assertEqual(mounted,[])

    def test_unsupported_gpu_choice_is_rejected_before_creating_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.ipynb'
            with self.assertRaises(ValueError):self.gpu_notebook(path,'H100')
            self.assertFalse(path.exists())
