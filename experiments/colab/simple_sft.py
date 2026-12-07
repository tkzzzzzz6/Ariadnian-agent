"""独立环境中的小样本 SFT 工程试跑；不测量模型质量提升。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from best_checkpoint import BestStore, inspect_checkpoint, require_mounted_drive
from cpt.core import file_hash, read_jsonl, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def native_result(plan_path):
    """终态在异常退出时也会写出，必须同时核对进程收据。"""
    plan = read(plan_path)
    receipt = read(plan_path.parent / "launch_receipt.json")
    if (receipt.get("status") != "process_exited" or receipt.get("returncode") != 0
            or receipt.get("plan_sha256") != file_hash(plan_path)):
        raise ValueError("native launch did not finish with a matching successful receipt")
    root = Path(plan["checkpoint_dir"]).resolve()
    terminal = [r for r in read_jsonl(root / "logging.jsonl") if isinstance(r, dict) and "log_history" in r][-1]
    steps = plan["recipe"]["parameters"]["max_steps"]
    if type(terminal.get("global_step")) is not int or terminal["global_step"] != steps:
        raise ValueError("native terminal actual global_step differs from max_steps")
    history = terminal["log_history"]
    evaluations = {}
    for step in range(1, steps + 1):
        rows = [r for r in history if r.get("step", r.get("global_step")) == step]
        training = [r for r in rows if "loss" in r]
        dev = [r for r in rows if "eval_loss" in r]
        if (len(training) != 1 or len(dev) != 1 or not finite(training[0]["loss"])
                or not finite(training[0].get("grad_norm")) or training[0]["grad_norm"] <= 0
                or not finite(dev[0]["eval_loss"])):
            raise ValueError(f"step {step} requires finite loss/eval_loss and positive finite grad_norm")
        evaluations[step] = dev[0]["eval_loss"]
    best = Path(terminal["best_model_checkpoint"]).resolve()
    if best == root or not best.is_relative_to(root):
        raise ValueError("best checkpoint must be an owned child of the plan checkpoint directory")
    state = read(best / "trainer_state.json")
    best_step, loss = state["best_global_step"], state["best_metric"]
    if (best_step != min(evaluations, key=evaluations.get)
            or not finite(loss) or not finite(terminal.get("best_metric"))
            or not math.isclose(loss, terminal["best_metric"], abs_tol=1e-7)
            or not math.isclose(loss, evaluations[best_step], abs_tol=1e-7)):
        raise ValueError("native best state disagrees with finite minimum evaluation")
    inspect_checkpoint(best, best_step, loss)
    return best, {"actual_steps": steps, "best_step": best_step, "best_eval_loss": loss, "log_history": history}


def verify_adapter(tensors, config):
    # 默认 LoRA 初始化的 B 为零，故非零 B 是实际更新的必要证据。
    if config.get("init_lora_weights", True) is not True or not tensors:
        raise ValueError("update verification requires standard zero-B LoRA initialization")
    if any(not tensor.isfinite().all().item() for tensor in tensors.values()):
        raise ValueError("adapter contains nonfinite tensors")
    if not any("lora_B" in name and tensor.count_nonzero().item() > 0 for name, tensor in tensors.items()):
        raise ValueError("adapter has no nonzero LoRA-B update")


def reload_checkpoint(plan_path, checkpoint, output):
    """训练进程已退出；独立进程按相同固定 Base/量化参数重新加载 best。"""
    if Path(checkpoint).resolve() != native_result(plan_path)[0]:
        raise ValueError("reload requires the exact native selected best checkpoint")
    import torch
    import bitsandbytes as bnb
    from peft import PeftModel
    from safetensors.torch import load_file
    from swift.arguments.base_args import QuantizeArguments
    from swift.model import get_model_info_meta
    from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration

    plan = read(plan_path)
    params, base = plan["recipe"]["parameters"], plan["recipe"]["model"]
    verify_adapter(load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu"),
                   read(checkpoint / "adapter_config.json"))
    quant_keys = {field.name for field in fields(QuantizeArguments)}
    quant_args = QuantizeArguments(**{key: value for key, value in params.items() if key in quant_keys})
    quant_args.model_info, quant_args.model_meta = get_model_info_meta(plan["model_assets"],
        torch_dtype=getattr(torch, params["torch_dtype"]), model_type=params["model_type"],
        use_hf=True, download_model=False)
    quantization = quant_args.get_quantization_config()
    model = Gemma4ForConditionalGeneration.from_pretrained(base["repo"], revision=base["revision"],
        config=AutoConfig.from_pretrained(plan["model_assets"], local_files_only=True, trust_remote_code=False),
        local_files_only=True, trust_remote_code=False, torch_dtype=getattr(torch, params["torch_dtype"]),
        quantization_config=quantization, device_map={"": 0}, attn_implementation=params["attn_impl"])
    if not model.is_loaded_in_4bit or not any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()):
        raise ValueError("reload requires actual bitsandbytes 4-bit model modules")
    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False, local_files_only=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(plan["model_assets"], local_files_only=True, trust_remote_code=False)
    tokens = tokenizer("Independent adapter reload probe.", return_tensors="pt")["input_ids"].to("cuda")
    with torch.inference_mode():
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
    torch.cuda.synchronize()
    if not logits.isfinite().all().item() or any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("reload requires finite logits and all parameters on CUDA")
    report = {"checkpoint_reload_verified": True, "finite_logits": True, "all_parameters_cuda": True,
        "adapter_update_verified": True, "plan_sha256": file_hash(plan_path), "checkpoint": str(checkpoint),
        "quantization": quantization.to_dict()}
    write_json(output, report)
    return report


def persist(output, drive):
    """只复制小型证据；完整 best 由 BestStore 单独发布。"""
    require_mounted_drive(drive)
    files = [output / name for name in ("config.json", "recipe.json", "summary.json", "reload.json",
        "reload.stdout.log", "reload.stderr.log", "plan/checkpoints/logging.jsonl")]
    for folder in ("prepared", "plan", "profile"):
        files.extend(p for p in (output / folder).glob("*") if p.is_file())
    for source in files:
        if source.is_file():
            target = drive / source.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if file_hash(source) != file_hash(target):
                raise OSError("Drive evidence readback hash mismatch")


def run_smoke(inputs: Path, output: Path, drive_output: Path, config_path: Path):
    from cpt.launch import plan
    from cpt.profile import profile_training
    from cpt.schema import validate_recipe
    from cpt.sft import prepare_sft

    inputs, output, drive_output = (Path(p).resolve() for p in (inputs, output, drive_output))
    require_mounted_drive(drive_output)
    if output.exists() or drive_output.exists():
        raise FileExistsError("choose fresh local and Drive run directories")
    config = read(config_path)
    validate_recipe(config["recipe"])
    output.mkdir(parents=True)
    drive_output.mkdir(parents=True)
    summary = {"status": "failed", "stage": "preparation", "quality_improvement_measured": False,
        "scope": "Short synthetic samples; engineering smoke only, no long-document or quality claim."}
    try:
        print("Preparing approved inputs", flush=True)
        write_json(output / "config.json", config)
        write_json(output / "recipe.json", config["recipe"])
        manifest = prepare_sft(inputs / "inputs/records.jsonl", inputs / "inputs/sources.jsonl", inputs / "assets",
            output / "prepared", reviews_path=inputs / "inputs/reviews.jsonl",
            source_reviews_path=inputs / "inputs/source_reviews.jsonl", allowed_licenses=config["allow_licenses"],
            sequence_length=config["recipe"]["parameters"]["max_length"], mode="training")
        expected = Counter(r["split"] for r in read_jsonl(inputs / "inputs/records.jsonl"))
        if manifest["counts"] != dict(expected) or manifest["approved_records"] != sum(expected.values()):
            raise ValueError("all input records must pass training admission; refusing quiet drops")
        planned = plan(output / "prepared", output / "recipe.json", output / "plan")
        plan_path = output / "plan/launch_plan.json"
        summary.update(stage="training", counts=manifest["counts"], plan_sha256=file_hash(plan_path))
        print("Training; native logs:", output / "profile", flush=True)
        profile = profile_training(plan_path, output / "profile", execute=True,
            max_seconds=config["max_seconds"], echo=True)
        if profile.get("status") != "process_exited" or profile.get("returncode") != 0:
            stderr = output / "profile/training.stderr.log"
            if stderr.is_file():
                print(stderr.read_text(encoding="utf-8", errors="replace"), file=sys.stderr, flush=True)
            raise ValueError("bounded native training did not finish successfully")
        print("Verifying native steps and best checkpoint", flush=True)
        best, metrics = native_result(plan_path)
        print("Publishing complete best to Drive; independent reload still required", flush=True)
        summary["best"] = BestStore(drive_output / "best", "plan-" + file_hash(plan_path)).publish(
            best, metrics["best_step"], metrics["best_eval_loss"], provenance={"plan_sha256": file_hash(plan_path)})
        summary.update(stage="reload", **metrics)
        print("Reloading best from the pinned Base", flush=True)
        with (output / "reload.stdout.log").open("wb") as stdout, (output / "reload.stderr.log").open("wb") as stderr:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "reload", "--plan", str(plan_path),
                "--checkpoint", str(best), "--output", str(output / "reload.json")],
                timeout=config["reload_seconds"], check=True, stdout=stdout, stderr=stderr)
        reload = read(output / "reload.json")
        if (any(reload.get(k) is not True for k in ("checkpoint_reload_verified", "finite_logits",
                "all_parameters_cuda", "adapter_update_verified"))
                or reload.get("plan_sha256") != file_hash(plan_path) or reload.get("checkpoint") != str(best)):
            raise ValueError("independent best reload receipt is invalid")
        summary.update(status="passed", stage="completed", checkpoint_reload_verified=True,
            template_verification=read(Path(planned["output_dir"]) / "template_verification.json"))
        return summary
    finally:
        write_json(output / "summary.json", summary)
        persist(output, drive_output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    for flag in ("inputs", "output", "drive-output", "config"):
        run.add_argument("--" + flag, type=Path, required=True)
    reload = commands.add_parser("reload")
    for flag in ("plan", "checkpoint", "output"):
        reload.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    result = (run_smoke(args.inputs, args.output, args.drive_output, args.config) if args.command == "run"
        else reload_checkpoint(args.plan, args.checkpoint, args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
