"""硬件推荐不能替代真实资源验证；控制器测试不安装 Torch。"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def snapshot(**changes):
    return {"index": 0, "name": "NVIDIA L4", "uuid": "GPU-11111111-2222-3333-4444-555555555555",
            "total_mib": 23034, "free_mib": 22500, "compute_capability": [8, 9],
            "mig_mode": "N/A", "observed_at": "2026-11-30T00:00:00+00:00", **changes}


class HardwareProfileTests(unittest.TestCase):
    def api(self):
        spec = importlib.util.find_spec("hardware_profile")
        self.assertIsNotNone(spec, "missing hardware detection and recommendation module")
        return __import__("hardware_profile")

    def test_real_csv_query_uses_bounded_timeout_and_preserves_mib(self):
        module = self.api()
        output = "0, NVIDIA L4, GPU-11111111-2222-3333-4444-555555555555, 23034, 22500, 8.9, [N/A]\n"
        with patch.dict(os.environ, {}, clear=True), patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=output)) as run:
            observed = module.read_gpu()
        self.assertEqual(observed["total_mib"], 23034)
        self.assertEqual(observed["free_mib"], 22500)
        self.assertEqual(observed["compute_capability"], [8, 9])
        self.assertEqual(observed["mig_mode"], "N/A")
        self.assertEqual(run.call_args.kwargs["timeout"], 15)
        self.assertIn("--format=csv,noheader,nounits", run.call_args.args[0])

    def test_bad_or_multiple_rows_fail_closed_without_installing_anything(self):
        module = self.api()
        row = "0,NVIDIA L4,GPU-11111111-2222-3333-4444-555555555555,23034,22500,8.9,N/A"
        for output in ["", row + "\n" + row, row.replace("23034", "unknown"),
                       row.replace("22500", "nan"), row.replace("22500", "24000"),
                       row.replace("8.9", "unknown"), row.replace("GPU-11111111", "MIG-11111111"),
                       row + ",extra"]:
            with self.subTest(output=output), patch.dict(os.environ, {}, clear=True), \
                    patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=output)):
                with self.assertRaises(ValueError):
                    module.read_gpu()

    def test_cpu_driver_and_query_failures_have_a_clear_detection_reason(self):
        module=self.api()
        for error in [FileNotFoundError('nvidia-smi'), subprocess.CalledProcessError(9,['nvidia-smi']),
                      subprocess.TimeoutExpired(['nvidia-smi'],15)]:
            with self.subTest(error=type(error).__name__),patch.object(subprocess,'run',side_effect=error):
                with self.assertRaisesRegex(ValueError,'GPU检测失败'):
                    module.read_gpu()

    def test_cuda_visibility_must_expose_the_unique_physical_device(self):
        module = self.api()
        row = "0,NVIDIA L4,GPU-11111111-2222-3333-4444-555555555555,23034,22500,8.9,N/A"
        for key in ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"]:
            for value in ["", "-1", "1", "0,1", "MIG-hidden", "GPU-different"]:
                with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}, clear=True), \
                        patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=row)):
                    with self.assertRaises(ValueError):
                        module.read_gpu()
        for value in ["0", snapshot()["uuid"]]:
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": value}, clear=True), \
                    patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=row)):
                self.assertEqual(module.read_gpu()["index"], 0)

    def test_supported_a100_variants_and_l4_keep_one_recipe(self):
        module = self.api()
        l4 = module.recommend_gpu(snapshot())
        for name, total, cc in [("NVIDIA A100-SXM4-40GB", 40536, [8, 0]),
                                ("NVIDIA A100 80GB PCIe", 81159, [8, 0])]:
            a100 = module.recommend_gpu(snapshot(name=name, total_mib=total, compute_capability=cc, mig_mode="Disabled"))
            self.assertTrue(a100["supported"])
            self.assertEqual(a100["expected_gpu"], "A100")
            self.assertEqual(a100["recipe"], l4["recipe"])
            self.assertEqual(a100["recipe_sha256"], l4["recipe_sha256"])
        self.assertTrue(l4["supported"])
        self.assertEqual(l4["mode"], "pilot")
        self.assertEqual(l4["recipe"]["max_length"], 8192)
        self.assertEqual(l4["recipe"]["max_steps"], 2)
        self.assertEqual(l4["recipe"]["dev_records"], 32)

    def test_unknown_low_memory_mig_and_insufficient_bf16_are_recommendations_only(self):
        module = self.api()
        for changes in [{"name": "NVIDIA L40"}, {"name": "NVIDIA H100 80GB HBM3"},
                        {"name": "Tesla T4", "total_mib": 15360, "free_mib": 15000, "compute_capability": [7, 5]},
                        {"free_mib": 21503}, {"total_mib": 22527, "free_mib": 22000},
                        {"compute_capability": [7, 5]}, {"mig_mode": "Enabled"},
                        {"name": "NVIDIA A100-SXM4-40GB", "mig_mode": "N/A"}]:
            with self.subTest(changes=changes):
                selected = module.recommend_gpu(snapshot(**changes))
                self.assertFalse(selected["supported"])
                self.assertTrue(selected["reason"])
                with self.assertRaises(ValueError):
                    module.validate_selection(selected)

    def test_tampered_recipe_profile_or_observation_cannot_be_validated(self):
        module = self.api()
        selected = module.recommend_gpu(snapshot())
        for field, value in [("profile", "qlora"), ("expected_gpu", "A100"), ("mode", "sft"),
                             ("supported", 1), ("policy_version", "future"), ("reason", "forged")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.validate_selection({**selected, field: value})
        changed = copy.deepcopy(selected)
        changed["recipe"]["max_length"] = 4096
        with self.assertRaises(ValueError):
            module.validate_selection(changed)
        with self.assertRaises(ValueError):
            module.validate_selection({**selected, "token": "not-a-config"})
        encoded = module.encoded_selection(selected)
        self.assertEqual(json.loads(encoded), selected)
        self.assertNotIn(b"\r", encoded)

    def test_resuming_observation_allows_used_memory_but_not_another_gpu(self):
        module = self.api()
        selected = module.recommend_gpu(snapshot())
        busy = snapshot(free_mib=1000, observed_at="2026-11-30T01:00:00+00:00")
        with self.assertRaises(ValueError):
            module.verify_selection(selected, busy)
        self.assertEqual(module.verify_selection(selected, busy, require_free=False), busy)
        for changes in [{"uuid": "GPU-99999999-2222-3333-4444-555555555555"}, {"name": "NVIDIA A100"},
                        {"total_mib": 23033}, {"compute_capability": [8, 0]}, {"mig_mode": "Disabled"}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                module.verify_selection(selected, snapshot(**changes), require_free=False)

    def test_cuda_view_must_match_physical_memory_and_real_native_bf16(self):
        module = self.api()
        selected = module.recommend_gpu(snapshot())
        details = {"name": "NVIDIA L4", "uuid":snapshot()['uuid'][4:], "count": 1, "capability": [8, 9],
                   "total_bytes": 23034 * 1024**2, "free_bytes": 22000 * 1024**2,
                   "bf16_supported": True, "matmul_passed": True}
        self.assertEqual(module.validate_cuda(selected, details), details)
        for changes in [{"count": 2}, {"name": "NVIDIA L40"}, {"capability": [7, 5]},
                        {"uuid":"99999999-2222-3333-4444-555555555555"}, {"uuid":"MIG-other"},
                        {"total_bytes": 10 * 1024**3}, {"free_bytes": 20 * 1024**3},
                        {"bf16_supported": False}, {"matmul_passed": False}, {"count": True}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                module.validate_cuda(selected, {**details, **changes})

    def test_cuda_reservation_difference_is_allowed_for_the_same_uuid_and_sufficient_capacity(self):
        module=self.api()
        selected=module.recommend_gpu(snapshot())
        details={'name':'NVIDIA L4','uuid':snapshot()['uuid'][4:],'count':1,'capability':[8,9],
            'total_bytes':22700*1024**2,'free_bytes':22000*1024**2,'bf16_supported':True,'matmul_passed':True}
        self.assertEqual(module.validate_cuda(selected,details),details)
        with self.assertRaises(ValueError):
            module.validate_cuda(selected,{**details,'total_bytes':24000*1024**2})

    def test_non_string_mig_evidence_is_a_rejected_snapshot(self):
        module = self.api()
        with self.assertRaises(ValueError):
            module.recommend_gpu(snapshot(mig_mode=[]))

    def test_probe_uses_isolated_torch_native_bf16_and_actual_matmul(self):
        module = self.api()
        from unittest.mock import Mock
        selected = module.recommend_gpu(snapshot())
        class Tensor:
            is_cuda = True
            dtype = "bf16"
            def __matmul__(self, other):
                return Tensor()
            def __eq__(self, other):
                return self
            def all(self):
                return self
            def item(self):
                return True
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
            get_device_properties=lambda i: SimpleNamespace(total_memory=23034 * 1024**2,uuid=snapshot()['uuid'][4:]),
            mem_get_info=lambda i: (22000 * 1024**2, 23034 * 1024**2),
            is_bf16_supported=Mock(return_value=True), synchronize=Mock(),
            get_device_name=lambda i: "NVIDIA L4", get_device_capability=lambda i: (8, 9))
        fake = SimpleNamespace(cuda=cuda, bfloat16="bf16", ones=Mock(return_value=Tensor()))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertTrue(module.probe_cuda(selected)["matmul_passed"])
        cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        fake.ones.assert_called_once_with((16, 16), device="cuda", dtype="bf16")
        cuda.synchronize.assert_called_once()
        cuda.is_bf16_supported.return_value = False
        fake.ones.reset_mock()
        with patch.dict(sys.modules, {"torch": fake}), self.assertRaises(ValueError):
            module.probe_cuda(selected)
        fake.ones.assert_not_called()


if __name__ == "__main__":
    unittest.main()
