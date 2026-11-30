"""Authored CPU fixtures; external CUDA training/reload is simulated, never claimed."""
import importlib
import importlib.util
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
import shutil
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from cpt import assets, core, schema

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def smoke():
    assert importlib.util.find_spec("simple_sft"), "simple SFT runner has not been implemented"
    return importlib.import_module("simple_sft")


@pytest.fixture
def material(tmp_path, monkeypatch):
    # Real native-tokenizer/lock validation against an authored inert snapshot.
    from tokenizers import Tokenizer, models, pre_tokenizers
    root = tmp_path / "material"
    native = root / "assets"
    native.mkdir(parents=True)
    special = {0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>"}
    tokenizer = Tokenizer(models.WordLevel({special.get(i, f"t{i}"): i
        for i in range(schema.MODEL_VOCAB_SIZE)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    values = {"tokenizer.json": json.loads(tokenizer.to_str()),
        "config.json": {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {"model_type": "gemma4_text", "max_position_embeddings": 131072,
                "vocab_size": 262144, "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0}},
        "tokenizer_config.json": {"tokenizer_class": "GemmaTokenizer", "processor_class": "Gemma4Processor",
            "add_bos_token": True, "model_max_length": 131072, **schema.SPECIAL_TOKEN_TEXT},
        "generation_config.json": {"bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0},
        "processor_config.json": {"processor_class": "Gemma4Processor",
            **{key: {key + "_type": name} for key, name in (("feature_extractor", "Gemma4AudioFeatureExtractor"),
                ("image_processor", "Gemma4ImageProcessor"), ("video_processor", "Gemma4VideoProcessor"))}}}
    for name, value in values.items():
        core.write_json(native / name, value)
    monkeypatch.setattr(assets, "PINNED_FILES", {name: {"bytes": (native / name).stat().st_size,
        "git_blob_sha1": assets._git_blob_sha1(native / name)} for name in values})
    core.write_json(native / "model.lock.json", {"schema_version": schema.MODEL_LOCK_SCHEMA_VERSION,
        "repository": schema.MODEL_REPO, "revision": schema.MODEL_REVISION,
        "files": {name: {"sha256": core.file_hash(native / name), "bytes": (native / name).stat().st_size}
            for name in values}})
    inputs = root / "inputs"
    inputs.mkdir()
    docs = [{"id": split, "family_id": split, "title": split, "language": "en", "domain": "fixture",
        "kind": "report", "split": split, "license": "CC0-1.0", "source_url": "https://example.test/" + split,
        "revision": "authored-unit-test", "blocks": [{"id": "p", "type": "paragraph", "text": "Fixture " + split,
            "section_path": [], "page": None}]} for split in ("train", "dev")]
    rows = [{"id": f"qa-{i}", "split": split, "source_document_ids": [split], "license": "CC0-1.0",
        "kind": "reviewed_synthetic_qa", "messages": [{"role": "user", "content": f"Which fixture {i}?"},
            {"role": "assistant", "content": split}]} for i, split in enumerate(("train", "train", "dev"))]
    common = {"decision": "approved", "reviewer_type": "human", "reviewer": "AUTHORED TEST ONLY",
        "reason": "Synthetic unit-test receipt, not actual human approval", "license_decision": "approved",
        "license_evidence": ["https://example.test/license"]}
    reviews = [{**common, "record_id": row["id"], "record_sha256": core.digest(row),
        "source_sha256": {row["split"]: core.digest(next(d for d in docs if d["id"] == row["split"]))}}
        for row in rows]
    source_reviews = [{**common, "document_id": d["id"], "document_sha256": core.digest(d)} for d in docs]
    for name, data in (("records", rows), ("sources", docs), ("reviews", reviews), ("source_reviews", source_reviews)):
        core.write_jsonl(inputs / f"{name}.jsonl", data)
    recipe = schema.default_recipe("sft_qlora", sequence_length=1024, smoke=True)
    recipe["parameters"].update(torch_dtype="float32", bnb_4bit_compute_dtype="float32", fp16=False, bf16=False, max_steps=2,
        eval_steps=1, save_strategy="best", load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, add_version=False, save_only_model=False, use_flash_ckpt=False)
    config = tmp_path / "config.json"
    core.write_json(config, {"recipe": recipe, "allow_licenses": ["CC0-1.0"], "max_seconds": 900, "reload_seconds": 300})
    return SimpleNamespace(root=root, config=config, output=tmp_path / "run", drive=tmp_path / "drive", reviews=reviews)


def install_gpu_result(monkeypatch, runner, *, mutation=None):
    from cpt import profile

    def train(plan_path, output, *, execute, max_seconds, echo=False):
        assert execute is True and max_seconds == 900
        assert echo is True, "native metrics should be visible in the notebook"
        plan = json.loads(plan_path.read_text())
        core.new_output(output)
        report = {"status": "process_exited", "returncode": 0, "executed": True}
        core.write_json(output / "resource_summary.json", report)
        checkpoint_root = Path(plan["checkpoint_dir"])
        best = checkpoint_root / "checkpoint-1"
        best.mkdir(parents=True)
        state = {"global_step": 1, "best_global_step": 1, "best_metric": 0.123456789123,
            "best_model_checkpoint": str(best)}
        for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (best / name).write_bytes(b"authored fixture, no weights")
        core.write_json(best / "adapter_config.json", {"init_lora_weights": True})
        core.write_json(best / "trainer_state.json", state)
        history = [{"step": 1, "loss": 1.2, "grad_norm": .2}, {"step": 1, "eval_loss": .12345679},
            {"step": 2, "loss": 1.1, "grad_norm": .1}, {"step": 2, "eval_loss": .2}]
        terminal = {"global_step": 2, "best_metric": .12345679,
            "best_model_checkpoint": str(best), "log_history": history}
        receipt = {"status": "process_exited", "returncode": 0, "plan_sha256": core.file_hash(plan_path)}
        if mutation:
            mutation(terminal, receipt, report, best)
        core.write_json(plan_path.parent / "launch_receipt.json", receipt)
        core.write_json(plan_path.parent / "template_verification.json", {"verified": True,
            "splits": {"train": {"input_tokens": {"min": 25, "max": 27}}}})
        core.write_jsonl(checkpoint_root / "logging.jsonl", [{"event": "starting"}, terminal])
        return report

    def reload_process(argv, *, timeout, check, **kwargs):
        assert timeout == 300 and check is True
        assert argv[1:3] == [str(Path(runner.__file__).resolve()), "reload"]
        path = lambda flag: Path(argv[argv.index(flag) + 1])
        core.write_json(path("--output"), {"checkpoint_reload_verified": True, "finite_logits": True,
            "all_parameters_cuda": True, "adapter_update_verified": True,
            "plan_sha256": core.file_hash(path("--plan")), "checkpoint": str(path("--checkpoint"))})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(profile, "profile_training", train)
    monkeypatch.setattr(runner.subprocess, "run", reload_process)


def test_run_keeps_actual_total_steps_separate_from_earlier_best_and_publishes_full_state(material, monkeypatch):
    runner = smoke()
    install_gpu_result(monkeypatch, runner)
    result = runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert result["status"] == "passed"
    assert (result["actual_steps"], result["best_step"]) == (2, 1)
    best = material.drive / "best/checkpoint-1"
    assert json.loads((best / "COMPLETE.json").read_text())["eval_loss"] == .123456789123
    assert (best / "optimizer.pt").is_file()
    assert (material.drive / "plan/checkpoints/logging.jsonl").is_file()
    assert (material.drive / "plan/template_verification.json").is_file()
    assert not (material.drive / "plan/checkpoints/checkpoint-1").exists()
    assert result["quality_improvement_measured"] is False


def test_pending_record_cannot_silently_reduce_input_before_training(material):
    runner = smoke()
    material.reviews[0]["decision"] = "pending"
    core.write_jsonl(material.root / "inputs/reviews.jsonl", material.reviews)
    with pytest.raises(ValueError, match="all input records"):
        runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert not (material.output / "plan").exists()
    assert json.loads((material.drive / "summary.json").read_text())["status"] == "failed"
    assert (material.drive / "prepared/admission.jsonl").exists()


@pytest.mark.parametrize("mutation", [
    lambda t, r, p, b: t.update(global_step=1),
    lambda t, r, p, b: r.update(returncode=1),
    lambda t, r, p, b: r.update(plan_sha256="0" * 64),
    lambda t, r, p, b: p.update(status="timeout"),
    lambda t, r, p, b: t["log_history"][2].update(grad_norm=0),
    lambda t, r, p, b: t["log_history"][2].update(loss=None),
    lambda t, r, p, b: t["log_history"].pop(),
    lambda t, r, p, b: t.update(best_model_checkpoint=str(b.parent)),
    lambda t, r, p, b: t.update(best_model_checkpoint=str(b.parents[2] / "foreign")),
    lambda t, r, p, b: core.write_json(b / "trainer_state.json", {"global_step": 2, "best_global_step": 1,
        "best_metric": .123456789123}),
], ids=["truncated", "swift_failed", "foreign_receipt", "timeout", "zero_gradient", "invalid_loss",
    "missing_eval", "best_is_root", "best_escape", "best_state_is_terminal"])
def test_zero_exit_without_complete_finite_native_evidence_is_denied_and_persisted(material, monkeypatch, mutation):
    runner = smoke()
    install_gpu_result(monkeypatch, runner, mutation=mutation)
    with pytest.raises(ValueError):
        runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert json.loads((material.drive / "summary.json").read_text())["status"] == "failed"
    assert (material.drive / "profile/resource_summary.json").exists()
    assert (material.drive / "plan/checkpoints/logging.jsonl").exists()
    assert not (material.drive / "best").exists()


@pytest.mark.parametrize("existing", ["output", "drive"])
def test_existing_directory_is_never_adopted_or_overwritten(material, existing):
    runner = smoke()
    path = getattr(material, existing)
    path.mkdir()
    (path / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert (path / "keep").read_text() == "original"


def test_import_does_not_require_cloud_training_dependencies():
    runner = smoke()
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    assert callable(runner.run_smoke)


class Tensor:
    """Torch boundary double only; no model/optimizer behavior is emulated."""
    def __init__(self, values):
        self.values = values

    def isfinite(self):
        return Tensor([all(math.isfinite(value) for value in self.values)])

    def all(self):
        return self

    def item(self):
        return self.values[0]

    def count_nonzero(self):
        return Tensor([sum(value != 0 for value in self.values)])

    def to(self, device):
        assert device == "cuda"
        return self


@pytest.mark.parametrize("values,config", [
    ({"layer.lora_A.weight": [float("nan")], "layer.lora_B.weight": [.1]}, {}),
    ({"layer.lora_B.weight": [float("inf")]}, {}),
    ({"layer.lora_B.weight": [0, 0]}, {}),
    ({"layer.lora_A.weight": [.1]}, {}),
    ({}, {}),
    ({"layer.lora_B.weight": [.1]}, {"init_lora_weights": False}),
])
def test_nonfinite_or_unmodified_adapters_cannot_be_verified(values, config):
    runner = smoke()
    assert hasattr(runner, "verify_adapter"), "adapter update verification is missing"
    with pytest.raises(ValueError):
        runner.verify_adapter({name: Tensor(data) for name, data in values.items()}, config)


def test_finite_default_zero_b_initialization_has_verifiable_update():
    runner = smoke()
    assert hasattr(runner, "verify_adapter"), "adapter update verification is missing"
    runner.verify_adapter({"layer.lora_A.weight": Tensor([.1, .2]), "layer.lora_B.weight": Tensor([0, .01])}, {})


def test_failed_training_prints_original_stderr_before_propagating(material, monkeypatch, capsys):
    runner = smoke()
    def failed(plan_path, output, **kwargs):
        output.mkdir()
        (output / "training.stderr.log").write_text("original CUDA failure\n")
        return {"status": "process_failed", "returncode": 1}
    monkeypatch.setattr("cpt.profile.profile_training", failed)
    with pytest.raises(ValueError):
        runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert "original CUDA failure" in capsys.readouterr().err
    assert (material.drive / "profile/training.stderr.log").read_text() == "original CUDA failure\n"


def test_reload_timeout_preserves_complete_best_and_failed_summary(material, monkeypatch):
    import subprocess
    runner = smoke()
    install_gpu_result(monkeypatch, runner)
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 300)
    monkeypatch.setattr(runner.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run_smoke(material.root, material.output, material.drive, material.config)
    assert (material.drive / "best/checkpoint-1/COMPLETE.json").is_file()
    summary = json.loads((material.drive / "summary.json").read_text())
    assert (summary["status"], summary["stage"]) == ("failed", "reload")


def gpu_reload_modules(monkeypatch, material, *, invalid=None):
    """Only actual Torch/model loading is replaced; receipt/checkpoint logic remains real."""
    params = json.loads(material.config.read_text())["recipe"]["parameters"]
    base = json.loads(material.config.read_text())["recipe"]["model"]
    native_info, native_meta = object(), object()
    native_config = SimpleNamespace(llm_int8_skip_modules=["native.vision", "native.audio", "native.aligner", "lm_head"],
        to_dict=lambda: {"llm_int8_skip_modules": ["native.vision", "native.audio", "native.aligner", "lm_head"]})
    @dataclass
    class QuantizeArguments:
        quant_method: str = None
        quant_bits: int = None
        bnb_4bit_compute_dtype: str = None
        bnb_4bit_quant_type: str = "nf4"
        bnb_4bit_use_double_quant: bool = True
        bnb_4bit_quant_storage: str = None

        def get_quantization_config(self):
            assert self.model_info is native_info and self.model_meta is native_meta
            assert (self.quant_method, self.quant_bits, self.bnb_4bit_compute_dtype,
                self.bnb_4bit_quant_type, self.bnb_4bit_use_double_quant) == ("bnb", 4, "float32", "nf4", True)
            return native_config

    def model_info_meta(directory, **kwargs):
        assert Path(directory) == material.root / "assets"
        assert kwargs == {"torch_dtype": params["torch_dtype"], "model_type": params["model_type"],
            "use_hf": True, "download_model": False}
        return native_info, native_meta

    monkeypatch.setitem(sys.modules, "swift", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "swift.arguments", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "swift.arguments.base_args", SimpleNamespace(QuantizeArguments=QuantizeArguments))
    monkeypatch.setitem(sys.modules, "swift.model", SimpleNamespace(get_model_info_meta=model_info_meta))
    class Linear4bit:
        pass
    class Model:
        is_loaded_in_4bit = invalid != "unquantized"
        def modules(self):
            return [Linear4bit()]
        def eval(self):
            pass
        def parameters(self):
            return [SimpleNamespace(device=SimpleNamespace(type="cpu" if invalid == "cpu" else "cuda"))]
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=Tensor([float("nan") if invalid == "logits" else .5]))
    def quantization(**kwargs):
        assert kwargs == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": params["bnb_4bit_compute_dtype"]}
        return "checked-quantization"
    def model(repo, **kwargs):
        assert (repo, kwargs["revision"]) == (base["repo"], base["revision"])
        assert kwargs["torch_dtype"] == params["torch_dtype"]
        assert kwargs["quantization_config"] is native_config, "reload bypasses the native SWIFT exclusion policy"
        assert kwargs["device_map"] == {"": 0} and kwargs["local_files_only"] is True
        return Model()
    def load(path, *, device):
        assert Path(path).name == "adapter_model.safetensors" and device == "cpu"
        return {"layer.lora_A.weight": Tensor([.1]), "layer.lora_B.weight": Tensor([.01])}
    def adapter(model, checkpoint, **kwargs):
        assert kwargs == {"is_trainable": False, "local_files_only": True}
        return model
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32", float16="float16",
        bfloat16="bfloat16", inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None)))
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace(nn=SimpleNamespace(Linear4bit=Linear4bit)))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=adapter)))
    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=load))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(BitsAndBytesConfig=quantization,
        Gemma4ForConditionalGeneration=SimpleNamespace(from_pretrained=model),
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: "config"),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: lambda *a, **k: {"input_ids": Tensor([1, 2])})))


def test_reload_preserves_native_swift_quantization_exclusion_policy(material, monkeypatch):
    runner = smoke()
    install_gpu_result(monkeypatch, runner)
    runner.run_smoke(material.root, material.output, material.drive, material.config)
    gpu_reload_modules(monkeypatch, material)
    report = runner.reload_checkpoint(material.output / "plan/launch_plan.json",
        material.output / "plan/checkpoints/checkpoint-1", material.output / "policy-reload.json")
    assert report["checkpoint_reload_verified"] is True
    assert report["quantization"]["llm_int8_skip_modules"] == ["native.vision", "native.audio", "native.aligner", "lm_head"]


def test_reload_requires_exact_native_selected_best(material, monkeypatch):
    runner = smoke()
    install_gpu_result(monkeypatch, runner)
    runner.run_smoke(material.root, material.output, material.drive, material.config)
    chosen = material.output / "plan/checkpoints/checkpoint-1"
    foreign = material.output / "plan/checkpoints/checkpoint-2"
    shutil.copytree(chosen, foreign)
    gpu_reload_modules(monkeypatch, material)
    with pytest.raises(ValueError, match="selected best"):
        runner.reload_checkpoint(material.output / "plan/launch_plan.json", foreign, material.output / "foreign.json")


@pytest.mark.parametrize("invalid", [None, "unquantized", "cpu", "logits"])
def test_reload_checks_actual_quantization_cuda_and_finite_forward(material, monkeypatch, invalid):
    runner = smoke()
    install_gpu_result(monkeypatch, runner)
    runner.run_smoke(material.root, material.output, material.drive, material.config)
    gpu_reload_modules(monkeypatch, material, invalid=invalid)
    checkpoint = material.output / "plan/checkpoints/checkpoint-1"
    output = material.output / "actual-reload.json"
    if invalid:
        with pytest.raises(ValueError):
            runner.reload_checkpoint(material.output / "plan/launch_plan.json", checkpoint, output)
        assert not output.exists()
    else:
        report = runner.reload_checkpoint(material.output / "plan/launch_plan.json", checkpoint, output)
        assert report["checkpoint_reload_verified"] is True
        assert report["checkpoint"] == str(checkpoint)
        assert report["plan_sha256"] == core.file_hash(material.output / "plan/launch_plan.json")
