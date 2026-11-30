"""用原批准长文执行独立原生 SWIFT 资源门；不产生正式训练收益结论。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import paired_job as job
from training_audit import file_hash, save


def gate_root(root):
    return Path(root) / "experiments/ms_swift/.cache/paired/native_gate"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def encoded_lengths(records, assets):
    """全量真实 SWIFT 已核验同一编码后，使用其独立期望掩码选压力样本。"""
    from transformers import AutoTokenizer
    from cpt.swift_verify import _sft_expected_ids
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    result = []
    for row in records:
        prompt, answer = _sft_expected_ids(row["messages"], tokenizer)
        result.append((len(prompt) + len(answer), len(answer)))
    return result


def select_train(records, lengths):
    if (len(records) < 8 or len(records) != len(lengths)
            or any(row.get("split") != "train" for row in records)
            or len({row["id"] for row in records}) != len(records)
            or any(len(pair) != 2 or any(type(n) is not int or n <= 0 for n in pair)
                   or pair[1] > pair[0] for pair in lengths)):
        raise ValueError("native gate requires at least eight unique train rows and valid encoded lengths")
    by_input = sorted(range(len(records)), key=lambda i: (-lengths[i][0], i))
    by_answer = sorted(range(len(records)), key=lambda i: (-lengths[i][1], i))
    chosen = set(by_input[:4]) | set(by_answer[:4])
    for index in by_input:
        if len(chosen) == 8:
            break
        chosen.add(index)
    # 选择依据可改变，原始相对顺序和每条问答均不改变。
    return [records[i] for i in sorted(chosen)]


def prepare_gate(root, licenses):
    from cpt.core import write_jsonl
    from cpt.launch import launch, plan
    from cpt.sft import prepare_sft
    from cpt.swift_verify import verify_template
    from phase2_job import training_preflight

    root = Path(root).resolve()
    destination = gate_root(root)
    if destination.exists() or destination.is_symlink():
        raise ValueError("native gate already prepared or attempted; preserve it and use a fresh run")
    training_preflight(root)
    pair = job.verified_pair(root)
    formal_path = Path(pair["arms"]["long"]["plan"])
    formal = _read(formal_path)
    if (not launch(formal_path, execute=False)["training_ready"] or formal.get("init_adapter")
            or formal["recipe"]["method"] != "sft_lora"
            or formal["recipe"]["parameters"]["max_length"] != 8192):
        raise ValueError("native gate requires the unchanged admitted fresh-Base long-arm plan")
    inputs = root / "inputs"
    original = _rows(inputs / "long_records.jsonl")
    manifest = _read(Path(formal["prepared_dir"]) / "prepare_manifest.json")
    bound = {"input_sha256": "long_records.jsonl", "reviews_sha256": "long_reviews.jsonl",
             "source_corpus_sha256": "sources.jsonl", "source_reviews_sha256": "source_reviews.jsonl"}
    if (manifest.get("counts") != {"train": 128, "dev": 32} or manifest.get("approved_records") != 160
            or any(manifest.get(key) != file_hash(inputs / name) for key, name in bound.items())):
        raise ValueError("formal preparation differs from the exact approved records and reviews")
    full_verification = verify_template(formal)
    if not full_verification.get("verified"):
        raise ValueError("full long-arm native SWIFT template verification did not pass")
    for split, count in (("train", 128), ("dev", 32)):
        observed = full_verification["datasets"][split]
        if observed["records"] != count or observed["dropped_records"]:
            raise ValueError("full native template verification changed approved record counts")
    train = [row for row in original if row["split"] == "train"]
    dev = [row for row in original if row["split"] == "dev"]
    lengths = encoded_lengths(train, formal["model_assets"])
    selected = select_train(train, lengths)
    ids = {row["id"] for row in selected + dev}
    reviews = [row for row in _rows(inputs / "long_reviews.jsonl") if row["record_id"] in ids]
    if len(dev) != 32 or len(reviews) != 40 or len({r["record_id"] for r in reviews}) != 40:
        raise ValueError("native gate requires all 32 original dev records and all 40 exact reviews")
    destination.mkdir(parents=True)
    record_path, review_path = destination / "long_records.jsonl", destination / "long_reviews.jsonl"
    write_jsonl(record_path, selected + dev)
    write_jsonl(review_path, reviews)
    recipe = job.paired_recipe(8)
    recipe["parameters"].update(eval_steps=1, save_steps=1)
    save(destination / "recipe.json", recipe)
    prepared = destination / "long/prepared"
    exported = prepare_sft(record_path, inputs / "sources.jsonl", formal["model_assets"], prepared,
        reviews_path=review_path, source_reviews_path=inputs / "source_reviews.jsonl",
        allowed_licenses=licenses, sequence_length=8192, mode="training")
    if exported["counts"] != {"train": 8, "dev": 32} or exported["approved_records"] != 40:
        raise ValueError("native gate cannot silently filter unapproved records")
    planned = plan(prepared, destination / "recipe.json", destination / "long/plan")
    if (not planned["training_ready"] or planned.get("init_adapter")
            or planned["dataset_sha256"]["dev"] != formal["dataset_sha256"]["dev"]):
        raise ValueError("native gate requires fresh Base and exactly the original full dev dataset")
    actual = verify_template(planned)
    if not actual.get("verified"):
        raise ValueError("native gate SWIFT template verification did not pass")
    for split, count in (("train", 8), ("dev", 32)):
        observed = actual["datasets"][split]
        if (observed["records"] != count or observed["dropped_records"]
                or observed["min_input_length"] < 4096 or observed["max_input_length"] > 8192):
            raise ValueError("native gate must retain real 4K..8K long records without drops")
    save(destination / "template_verification.json", actual)
    lengths_by_id = {row["id"]: length for row, length in zip(train, lengths)}
    report = {"schema_version": "native-sft-gate-preparation-v1", "verified": True,
        "counts": {"train": 8, "dev": 32}, "plan": str(destination / "long/plan/launch_plan.json"),
        "plan_sha256": file_hash(destination / "long/plan/launch_plan.json"),
        "source_plan_sha256": file_hash(formal_path), "approval_sha256": file_hash(inputs / "approval.json"),
        "selected_train": [{"record_id": row["id"], "input_tokens": lengths_by_id[row["id"]][0],
                            "supervised_tokens": lengths_by_id[row["id"]][1]} for row in selected],
        "selection": "top four native input lengths plus top four supervised lengths; fill by input length; original order",
        "full_dev_sha256": planned["dataset_sha256"]["dev"], "quality_improvement_measured": False,
        "formal_training_completed": False, "formal_training_requires_fresh_base": True}
    save(destination / "preparation.json", report)
    return report


def validate_audit(summary, steps, evaluations):
    if (summary.get("optimizer_steps") != 2 or summary.get("consumed_sequences") != 16
            or [row["optimizer_step"] for row in steps] != [1, 2]
            or any(row["sequences"] != 8 or row["microsteps"] != 8 or row["optimizer_step_skipped"] for row in steps)):
        raise ValueError("native gate requires two complete accum8 optimizer updates and sixteen sequences")
    if ([row["step"] for row in evaluations] != [1, 2]
            or any(type(row.get("eval_loss")) not in (int, float)
                   or not math.isfinite(row["eval_loss"]) for row in evaluations)):
        raise ValueError("native gate requires finite full-dev evaluations after both updates")


def _checkpoint(plan_path):
    from best_checkpoint import inspect_checkpoint
    plan_path = Path(plan_path)
    plan = _read(plan_path)
    output = Path(plan["checkpoint_dir"])
    if (Path(plan["output_dir"]) != plan_path.parent or output != plan_path.parent / "checkpoints"
            or output.is_symlink()):
        raise ValueError("native checkpoint must remain under its owned plan directory")
    best = _read(plan_path.parent / "training_audit/best.json")
    checkpoint = output / f"checkpoint-{best['step']}"
    if (best.get("owner") != "plan-" + file_hash(plan_path)
            or best.get("provenance", {}).get("plan_sha256") != file_hash(plan_path)
            or inspect_checkpoint(checkpoint, best["step"], best["eval_loss"]) != best["files"]
            or len(list(output.glob("checkpoint-*"))) != 1):
        raise ValueError("native gate best selection, complete files or plan ownership differ")
    return checkpoint, best


def unpublished(root, drive_run):
    from best_checkpoint import BestStore, inspect_checkpoint
    root, drive_run = Path(root), Path(drive_run)
    plan_path = gate_root(root) / "long/plan/launch_plan.json"
    if not plan_path.exists():
        return []
    try:
        plan = _read(plan_path)
        local = Path(plan["checkpoint_dir"])
        if not local.resolve().is_relative_to(root.resolve()) or local.is_symlink():
            raise ValueError("native checkpoint path outside the owned run")
        candidates = list(local.glob("checkpoint-*"))
        if not candidates:
            return []
        folder = drive_run / "native_gate/best/long-seed17"
        if not (folder / "OWNER.json").is_file():
            raise ValueError("native gate checkpoint has no owned published Drive store")
        best = BestStore(folder, "plan-" + file_hash(plan_path)).current()
        if not best:
            raise ValueError("native gate Drive store has no complete best")
        for candidate in candidates:
            if (candidate.name != f"checkpoint-{best['step']}"
                    or inspect_checkpoint(candidate, best["step"], best["eval_loss"]) != best["files"]):
                raise ValueError("native gate checkpoint is not fully published")
        return []
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [{"arm": "native_gate/long", "error_type": type(exc).__name__, "error": str(exc)}]


def reload_checkpoint(plan_path, output):
    """独立进程重新加载固定 Base 与本次 best；不作为正式训练初始化。"""
    report = {"schema_version": "native-sft-gate-reload-v1", "status": "starting",
              "plan_sha256": file_hash(plan_path), "checkpoint_reload_verified": False,
              "finite_logits": False, "all_parameters_cuda": False, "quality_improvement_measured": False}
    save(output, report)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration
        from gemma_eval.core import adapter_files
        checkpoint, _ = _checkpoint(plan_path)
        provenance = adapter_files(checkpoint)
        plan = _read(plan_path)
        assets = Path(plan["model_assets"])
        model = Gemma4ForConditionalGeneration.from_pretrained(plan["recipe"]["model"]["repo"],
            revision=plan["recipe"]["model"]["revision"],
            config=AutoConfig.from_pretrained(assets, local_files_only=True, trust_remote_code=False),
            local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False, local_files_only=True)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
        tokens = tokenizer("An independent native adapter reload test.", return_tensors="pt")["input_ids"].to("cuda")
        with torch.inference_mode():
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
        torch.cuda.synchronize()
        if not bool(torch.isfinite(logits).all().item()) or any(p.device.type != "cuda" for p in model.parameters()):
            raise ValueError("native best reload requires finite logits and all parameters on CUDA")
        report.update(status="succeeded", checkpoint=str(checkpoint), adapter_provenance=provenance,
            checkpoint_reload_verified=True, finite_logits=True, all_parameters_cuda=True)
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save(output, report)
        raise
    save(output, report)
    return report


def run_gate(root, drive_run, licenses):
    from best_checkpoint import require_mounted_drive
    root, drive_run = Path(root).resolve(), Path(drive_run).resolve()
    result_path = root / "evidence/native_sft_gate.json"
    if result_path.exists():
        raise ValueError("native gate already attempted; preserve its evidence and use a fresh run")
    result = {"schema_version": "native-sft-resource-gate-v1", "status": "starting", "stage": "preparation",
        "started_unix": time.time(), "checkpoint_reload_verified": False, "formal_training_completed": False,
        "formal_training_requires_fresh_base": True, "quality_improvement_measured": False}
    save(result_path, result)
    try:
        require_mounted_drive(drive_run)
        expected_owner = {"run_id": root.name.removeprefix("ariadne_paired_"),
                          "bundle_manifest_sha256": file_hash(root / "bundle_manifest.json")}
        if not drive_run.is_dir() or _read(drive_run / "OWNER.json") != expected_owner:
            raise ValueError("native gate requires this run's owned mounted Drive directory")
        preparation = prepare_gate(root, licenses)
        plan_path = Path(preparation["plan"])
        gate_drive = drive_run / "native_gate"
        gate_drive.mkdir(exist_ok=False)
        save(gate_drive / "OWNER.json", {**expected_owner, "parent_drive_run": str(drive_run),
                                       "plan_sha256": preparation["plan_sha256"]})
        # 子进程继承同一 owned process group，由外层1800秒监督器统一清理；不修改父环境。
        environment = {**job.legacy.environment(root), "ARIADNE_DRIVE_RUN": str(gate_drive)}
        python = root / ".venv/bin/python"
        argv = [str(python), str(root / "experiments/colab/training_audit.py"),
                "launch", "--plan", str(plan_path), "--execute"]
        result.update(stage="training", preparation=preparation, training_argv=argv)
        save(result_path, result)
        trained = subprocess.run(argv, cwd=root, env=environment, check=False)
        result["training_returncode"] = trained.returncode
        if trained.returncode:
            raise RuntimeError(f"native audited SWIFT exited {trained.returncode}")
        receipt = _read(plan_path.parent / "launch_receipt.json")
        if (file_hash(plan_path) != preparation["plan_sha256"]
                or receipt.get("plan_sha256") != preparation["plan_sha256"]
                or receipt.get("status") != "process_exited" or receipt.get("returncode") != 0):
            raise ValueError("native gate training process receipt or bound plan changed")
        audit = plan_path.parent / "training_audit"
        summary = _read(audit / "summary.json")
        optimizer_hash = file_hash(audit / "optimizer_steps.jsonl")
        dev_hash = file_hash(audit / "dev_evaluations.jsonl")
        steps, evaluations = _rows(audit / "optimizer_steps.jsonl"), _rows(audit / "dev_evaluations.jsonl")
        validate_audit(summary, steps, evaluations)
        if (summary.get("optimizer_steps_sha256") != optimizer_hash
                or optimizer_hash != file_hash(audit / "optimizer_steps.jsonl")
                or dev_hash != file_hash(audit / "dev_evaluations.jsonl")):
            raise ValueError("native optimizer audit summary hash mismatch")
        checkpoint, best = _checkpoint(plan_path)
        selected = min(evaluations, key=lambda row: row["eval_loss"])
        if best["step"] != selected["step"] or best["eval_loss"] != selected["eval_loss"]:
            raise ValueError("native best must match the first strictly minimal finite dev loss")
        problems = unpublished(root, drive_run)
        if problems:
            raise ValueError("native best publication failed: " + str(problems))
        reload_path = gate_root(root) / "reload.json"
        argv = [str(python), str(Path(__file__).resolve()), "--action", "reload",
                "--plan", str(plan_path), "--output", str(reload_path), "--execute"]
        result.update(stage="reload", training_audit=summary, best_step=best["step"], reload_argv=argv,
                      dev_evaluations_sha256=dev_hash, optimizer_steps_sha256=optimizer_hash)
        save(result_path, result)
        loaded = subprocess.run(argv, cwd=root, env=environment, check=False)
        result["reload_returncode"] = loaded.returncode
        if loaded.returncode:
            raise RuntimeError(f"native best reload exited {loaded.returncode}")
        reload = _read(reload_path)
        if (reload.get("schema_version") != "native-sft-gate-reload-v1" or reload.get("status") != "succeeded"
                or any(reload.get(key) is not True for key in ("checkpoint_reload_verified", "finite_logits", "all_parameters_cuda"))
                or reload.get("plan_sha256") != preparation["plan_sha256"]
                or reload.get("checkpoint") != str(checkpoint)):
            raise ValueError("native gate requires the independent successful CUDA best reload receipt")
        result.update(status="passed", stage="completed", checkpoint_reload_verified=True,
            reload_sha256=file_hash(reload_path), complete_best_files=best["files"],
            scope="Engineering gate only: eight real train rows, full32dev, two native updates. No formal model or quality gain.")
    except BaseException as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc), finished_unix=time.time())
        save(result_path, result)
        raise
    result["finished_unix"] = time.time()
    save(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--action", choices=["reload"], required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("native GPU reload requires --execute")
    print(json.dumps(reload_checkpoint(args.plan, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
