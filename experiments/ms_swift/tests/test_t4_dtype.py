"""Explicit CUDA precision choices; authored fixtures, no GPU or model loading."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from cpt import core, launch, schema, sft, swift_verify


def _qlora_recipe(dtype, method="sft_qlora"):
    recipe = schema.default_recipe(method, sequence_length=1024)
    recipe["parameters"].update(torch_dtype=dtype, bnb_4bit_compute_dtype=dtype)
    if dtype == "float32":
        recipe["parameters"].update(fp16=False, bf16=False)
    return recipe


# Method snapshot from the pinned SWIFT source, executed without importing Torch:
# https://github.com/modelscope/ms-swift/blob/ad818a2cdfafaf4305ac40c4acd892a211978bc2/swift/arguments/base_args/model_args.py
# This weight-free source-contract fixture detects the otherwise implicit FP16
# training default; it is not an installed-SWIFT or CUDA integration test.
_PINNED_MIXED_PRECISION = """\
def _init_mixed_precision(self):
    if is_torch_mps_available():
        fp16, bf16 = False, False
    elif self.torch_dtype in {torch.float16, torch.float32}:
        fp16, bf16 = True, False
    elif self.torch_dtype == torch.bfloat16:
        fp16, bf16 = False, True
    else:
        raise ValueError(f'args.torch_dtype: {self.torch_dtype}')
    if self.fp16 is None:
        self.fp16 = fp16
    if self.bf16 is None:
        self.bf16 = bf16
"""


def _effective_swift_precision(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--torch_dtype", required=True)
    for flag in ("--fp16", "--bf16"):
        parser.add_argument(flag, choices=("true", "false"))
    args, _ = parser.parse_known_args(argv)
    for flag in ("fp16", "bf16"):
        raw = getattr(args, flag)
        setattr(args, flag, None if raw is None else raw == "true")
    namespace = {"torch": SimpleNamespace(float16="float16", float32="float32", bfloat16="bfloat16"),
                 "is_torch_mps_available": lambda: False}
    exec(compile(_PINNED_MIXED_PRECISION, "pinned-swift/model_args.py", "exec"), namespace)
    namespace["_init_mixed_precision"](args)
    return args


def test_pinned_swift_float32_defaults_to_fp16_when_flags_are_omitted():
    effective = _effective_swift_precision(["--torch_dtype", "float32"])
    assert effective.fp16 is True and effective.bf16 is False


@pytest.mark.parametrize("method", ["pt_qlora", "sft_qlora"])
def test_fp32_cli_disables_both_upstream_mixed_precision_flags(method):
    recipe = _qlora_recipe("float32", method)
    schema.validate_recipe(recipe)
    argv = launch._argv(recipe, {"train": "train.jsonl", "dev": "dev.jsonl"}, "checkpoints")
    assert argv[argv.index("--fp16") + 1] == "false"
    assert argv[argv.index("--bf16") + 1] == "false"
    effective = _effective_swift_precision(argv)
    assert effective.fp16 is False and effective.bf16 is False


@pytest.mark.parametrize("flag", ["fp16", "bf16"])
def test_fp32_qlora_rejects_missing_mixed_precision_flag(flag):
    recipe = _qlora_recipe("float32")
    del recipe["parameters"][flag]
    with pytest.raises(ValueError, match=flag):
        schema.validate_recipe(recipe)


def test_fp32_qlora_rejects_both_mixed_precision_flags_omitted():
    recipe = _qlora_recipe("float32")
    for flag in ("fp16", "bf16"):
        del recipe["parameters"][flag]
    with pytest.raises(ValueError, match="missing.*fp16|missing.*bf16"):
        schema.validate_recipe(recipe)


@pytest.mark.parametrize("flag", ["fp16", "bf16"])
@pytest.mark.parametrize("value", [True, 0, "false", None])
def test_fp32_qlora_rejects_enabled_or_nonboolean_mixed_precision_flags(flag, value):
    recipe = _qlora_recipe("float32")
    recipe["parameters"][flag] = value
    with pytest.raises(ValueError, match=flag):
        schema.validate_recipe(recipe)


def test_t4_config_keeps_effective_fp32_training_without_autocast():
    path = Path(__file__).resolve().parents[2] / "colab/configs/t4_smoke.json"
    recipe = json.loads(path.read_text(encoding="utf-8"))["recipe"]
    schema.validate_recipe(recipe)
    assert recipe["parameters"]["torch_dtype"] == "float32"
    argv = launch._argv(recipe, {"train": "train.jsonl", "dev": "dev.jsonl"}, "checkpoints")
    effective = _effective_swift_precision(argv)
    assert effective.fp16 is False and effective.bf16 is False


@pytest.mark.parametrize("method", ["pt_qlora", "sft_qlora"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_explicit_qlora_precision_is_validated_and_hashed(method, dtype):
    recipe = _qlora_recipe(dtype, method)
    schema.validate_recipe(recipe)
    assert schema.recipe_sha256(recipe) != schema.recipe_sha256(
        schema.default_recipe(method, sequence_length=1024))
    argv = launch._argv(recipe, {"train": "train.jsonl", "dev": "dev.jsonl"}, "checkpoints")
    assert argv[argv.index("--torch_dtype") + 1] == dtype
    assert argv[argv.index("--bnb_4bit_compute_dtype") + 1] == dtype


@pytest.mark.parametrize("dtype,compute", [("float16", "bfloat16"), ("bfloat16", "float16"),
                                          ("float32", "float16"), ("float16", "float32"),
                                          ("float64", "float64"), ("auto", "auto")])
def test_qlora_mixed_and_unknown_precision_is_rejected(dtype, compute):
    recipe = _qlora_recipe(dtype)
    recipe["parameters"]["bnb_4bit_compute_dtype"] = compute
    with pytest.raises(ValueError, match="dtype"):
        schema.validate_recipe(recipe)


@pytest.mark.parametrize("method", ["pt_lora", "sft_lora"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_nonquantized_lora_remains_bf16(method, dtype):
    recipe = schema.default_recipe(method)
    recipe["parameters"]["torch_dtype"] = dtype
    with pytest.raises(ValueError, match="torch_dtype"):
        schema.validate_recipe(recipe)


@pytest.mark.parametrize("method", sorted(schema.METHODS))
def test_default_recipes_still_emit_bf16(method):
    recipe = schema.default_recipe(method)
    argv = launch._argv(recipe, {"train": "train.jsonl", "dev": "dev.jsonl"}, "checkpoints")
    assert argv[argv.index("--torch_dtype") + 1] == "bfloat16"
    effective = _effective_swift_precision(argv)
    assert effective.fp16 is False and effective.bf16 is True
    assert "--fp16" not in argv and "--bf16" not in argv
    if method.endswith("qlora"):
        assert argv[argv.index("--bnb_4bit_compute_dtype") + 1] == "bfloat16"


class _Tensor:
    def __init__(self, shape, dtype, finite=True):
        self.shape, self.dtype, self.finite = shape, dtype, finite

    def __matmul__(self, other):
        assert self.dtype == other.dtype
        return _Tensor((self.shape[0], other.shape[-1]), self.dtype, self.finite and other.finite)


def _runtime(monkeypatch, *, capability=(7, 5), available=True, native_bf16=False, finite=True):
    versions = {"ms-swift": "4.6.0", "torch": "2.8.0", "transformers": "5.12.1",
                "peft": "0.20.0", "accelerate": "1.12.0", "datasets": "4.8.4", "trl": "0.29.1",
                "bitsandbytes": "0.50.0"}
    monkeypatch.setattr(launch.platform, "system", lambda: "Linux")
    monkeypatch.setattr(launch.importlib.metadata, "version", versions.__getitem__)

    def bf16_supported(**kwargs):
        assert kwargs == {"including_emulation": False}
        return native_bf16

    cuda = SimpleNamespace(is_available=lambda: available, get_device_capability=lambda _: capability,
                           is_bf16_supported=bf16_supported, get_device_name=lambda _: "Tesla T4",
                           device_count=lambda: 1, synchronize=lambda: None)
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8"),
                            bfloat16="bfloat16", float16="float16", float32="float32", no_grad=nullcontext)

    def ones(shape, *, device, dtype):
        assert device == "cuda"
        return _Tensor(shape, dtype, finite)

    torch.ones = ones
    torch.isfinite = lambda tensor: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: tensor.finite))
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def test_t4_default_bf16_is_rejected_even_with_emulation(monkeypatch):
    _runtime(monkeypatch, native_bf16=True)
    with pytest.raises(ValueError, match="native BF16"):
        launch._environment()


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_t4_explicit_precision_runs_cuda_probe_without_bf16_check(monkeypatch, dtype):
    torch = _runtime(monkeypatch)
    torch.cuda.is_bf16_supported = lambda **kwargs: pytest.fail("explicit precision must not probe BF16")
    observed = []
    ones = torch.ones

    def checked_ones(shape, *, device, dtype):
        observed.append(dtype)
        return ones(shape, device=device, dtype=dtype)

    torch.ones = checked_ones
    environment = launch._environment(torch_dtype=dtype)
    assert environment["gpu"] == "Tesla T4"
    assert observed == [dtype]


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("available,capability", [(False, (7, 5)), (True, (6, 1))])
def test_explicit_precision_still_requires_supported_cuda(monkeypatch, dtype, available, capability):
    _runtime(monkeypatch, available=available, capability=capability)
    with pytest.raises(ValueError, match="CUDA"):
        launch._environment(torch_dtype=dtype)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_nonfinite_precision_probe_denies_launch_environment(monkeypatch, dtype):
    _runtime(monkeypatch, finite=False)
    with pytest.raises(ValueError, match="finite|smoke"):
        launch._environment(torch_dtype=dtype)


def test_unknown_environment_precision_fails_closed(monkeypatch):
    _runtime(monkeypatch)
    with pytest.raises(ValueError, match="dtype"):
        launch._environment(torch_dtype="auto")


@pytest.mark.parametrize("dtype,label", [("bfloat16", "BF16"), ("float16", "FP16"), ("float32", "FP32")])
def test_nf4_probe_uses_explicit_compute_dtype_and_reports_it(monkeypatch, dtype, label):
    torch = _runtime(monkeypatch)

    def linspace(start, stop, steps, *, device, dtype):
        assert (start, stop, steps, device) == (-1, 1, 4096, "cuda")
        return _Tensor((steps,), dtype)

    def quantize(probe, *, quant_type, compress_statistics):
        assert probe.dtype == dtype
        assert quant_type == "nf4" and compress_statistics is True
        return probe, "nf4-state"

    torch.linspace = linspace
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace(
        nn=SimpleNamespace(Linear4bit=object), functional=SimpleNamespace(
            quantize_4bit=quantize, dequantize_4bit=lambda packed, *, quant_state: packed)))
    receipt = launch._quant_environment(_qlora_recipe(dtype))
    assert receipt["quantization"] == f"NF4 double quant; {label} compute"
    assert receipt["compute_dtype"] == dtype
    assert receipt["quantization_kernel_smoke_verified"] is True


def _prepare_sft(tmp_path, monkeypatch, *, mode, dtype):
    docs = [{"id": split, "family_id": split, "title": split, "language": "en", "domain": "fixture",
             "kind": "report", "split": split, "license": "CC0-1.0", "source_url": "https://example.test/" + split,
             "revision": "synthetic-test-only", "blocks": [{"id": "p", "type": "paragraph",
             "text": "Synthetic source " + split, "section_path": [], "page": None}]}
            for split in ("train", "dev")]
    rows = [{"id": split, "split": split, "source_document_ids": [split], "license": "CC0-1.0",
             "kind": "human_qa", "messages": [{"role": "user", "content": "Question " + split},
                                               {"role": "assistant", "content": "Answer " + split}]}
            for split in ("train", "dev")]
    source, records = tmp_path / "source.jsonl", tmp_path / "records.jsonl"
    core.write_jsonl(source, docs)
    core.write_jsonl(records, rows)
    reviews, source_reviews = tmp_path / "reviews.jsonl", tmp_path / "source_reviews.jsonl"
    approved = {"decision": "approved", "reviewer_type": "human", "reviewer": "SYNTHETIC FIXTURE ONLY",
                "reason": "Authored unit-test data", "license_decision": "approved",
                "license_evidence": ["https://example.test/license"]}
    core.write_jsonl(reviews, [{**approved, "record_id": r["id"], "record_sha256": core.digest(r),
                               "source_sha256": {r["id"]: core.digest(docs[i])}} for i, r in enumerate(rows)])
    core.write_jsonl(source_reviews, [{**approved, "document_id": d["id"], "document_sha256": core.digest(d)}
                                     for d in docs])
    lock_sha = "a" * 64
    monkeypatch.setattr(sft, "load_native_tokenizer", lambda _: SimpleNamespace(
        count=len, metadata={"model_lock_sha256": lock_sha}))
    monkeypatch.setattr(launch, "_locked_assets", lambda _: (
        {"repository": schema.MODEL_REPO, "revision": schema.MODEL_REVISION}, lock_sha))
    prepared = tmp_path / "prepared"
    sft.prepare_sft(records, source, tmp_path / "assets", prepared, allowed_licenses=["CC0-1.0"],
                    sequence_length=1024, mode=mode,
                    **({"reviews_path": reviews, "source_reviews_path": source_reviews} if mode == "training" else {}))
    recipe = tmp_path / "recipe.json"
    core.write_json(recipe, _qlora_recipe(dtype))
    plan_dir = tmp_path / "plan"
    result = launch.plan(prepared, recipe, plan_dir)
    return plan_dir / "launch_plan.json", result


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_explicit_precision_pending_sft_remains_denied_before_runtime(tmp_path, monkeypatch, dtype):
    plan_path, planned = _prepare_sft(tmp_path, monkeypatch, mode="preview", dtype=dtype)
    assert planned["training_ready"] is False
    assert "preview_or_unapproved_data" in planned["blockers"]
    monkeypatch.setattr(launch, "_environment", lambda **kwargs: pytest.fail("pending data must fail first"))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **kw: pytest.fail("must never spawn"))
    with pytest.raises(ValueError, match="training denied"):
        launch.launch(plan_path, execute=True)
    assert not (plan_path.parent / "launch_receipt.json").exists()


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_launch_records_selected_runtime_and_nf4_precision(tmp_path, monkeypatch, dtype):
    plan_path, _ = _prepare_sft(tmp_path, monkeypatch, mode="training", dtype=dtype)

    def environment(torch_dtype="bfloat16"):
        assert torch_dtype == dtype
        return {"gpu": "Tesla T4", "torch_dtype": torch_dtype}

    monkeypatch.setattr(launch, "_environment", environment)
    monkeypatch.setattr(launch, "_quant_environment", lambda recipe: {
        "compute_dtype": recipe["parameters"]["bnb_4bit_compute_dtype"]})
    monkeypatch.setattr(swift_verify, "verify_template", lambda _: {"verified": True})
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    receipt = launch.launch(plan_path, execute=True)
    saved = json.loads((plan_path.parent / "launch_receipt.json").read_text(encoding="utf-8"))
    assert saved == receipt
    assert saved["environment"]["torch_dtype"] == dtype
    assert saved["environment"]["quantization"]["compute_dtype"] == dtype
    assert saved["training_completed"] is False
