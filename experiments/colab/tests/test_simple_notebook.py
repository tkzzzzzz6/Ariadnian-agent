"""简版入口只传显式数据；无需HF发布、原正式校准或硬编码显卡分支。"""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import sys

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
