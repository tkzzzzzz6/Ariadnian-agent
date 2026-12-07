"""只为当前单卡推荐固定试跑配方；显存余量不等于真实训练通过。"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess


POLICY_VERSION = "phase2-auto-gpu-pilot-v1"
MIN_TOTAL_MIB = 22528
MIN_FREE_MIB = 21504
RECIPE = {"method": "sft_lora", "torch_dtype": "bfloat16", "max_length": 8192,
          "lora_rank": 16, "lora_alpha": 32, "per_device_train_batch_size": 1,
          "gradient_accumulation_steps": 8, "seed": 17, "max_steps": 2, "dev_records": 32}
SNAPSHOT_FIELDS = {"index", "name", "uuid", "total_mib", "free_mib", "compute_capability", "mig_mode", "observed_at"}
SELECTION_FIELDS = {"supported", "reason", "profile", "expected_gpu", "mode", "recipe", "recipe_sha256",
                    "policy_version", "observed"}


def _encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _snapshot(value):
    if not isinstance(value, dict) or set(value) != SNAPSHOT_FIELDS:
        raise ValueError("GPU检测字段不完整或出现额外字段")
    if (type(value["index"]) is not int or value["index"] < 0
            or any(type(value[key]) is not int for key in ("total_mib", "free_mib"))
            or not 0 <= value["free_mib"] <= value["total_mib"] or value["total_mib"] <= 0
            or not isinstance(value["name"], str) or not value["name"].strip() or len(value["name"]) > 160
            or any(ord(c) < 32 for c in value["name"])
            or not isinstance(value["uuid"], str)
            or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value["uuid"])
            or not isinstance(value["compute_capability"], list) or len(value["compute_capability"]) != 2
            or any(type(n) is not int or n < 0 for n in value["compute_capability"])
            or not isinstance(value["mig_mode"], str) or value["mig_mode"] not in {"Enabled", "Disabled", "N/A", "Unknown"}
            or not isinstance(value["observed_at"], str)):
        raise ValueError("无效GPU硬件检测值，不能猜测设备或容量")
    try:
        stamp = datetime.fromisoformat(value["observed_at"])
        if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
            raise ValueError("需要UTC检测时间")
    except (TypeError, ValueError, OverflowError):
        raise ValueError("无效GPU检测时间") from None
    return copy.deepcopy(value)


def _visible(snapshot):
    # nvidia-smi看到物理GPU不保证CUDA仍可见同一设备；不修改用户环境来绕过限制。
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if key not in os.environ:
            continue
        value = os.environ[key].strip()
        if key == "NVIDIA_VISIBLE_DEVICES" and value == "all":
            continue
        if value not in {str(snapshot["index"]), snapshot["uuid"]}:
            raise ValueError(key + "没有唯一暴露已检测的物理GPU")


def read_gpu():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.free,compute_cap,mig.mode.current",
                                 "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise ValueError('GPU检测失败：当前运行时没有可查询的NVIDIA显卡/驱动，或查询失败/超时；请选择GPU运行时后重试。') from None
    try:
        rows = [row for row in csv.reader(io.StringIO(result.stdout), strict=True) if row]
        if len(rows) != 1 or len(rows[0]) != 7:
            raise ValueError("需要唯一物理GPU及完整CSV字段")
        index, name, uuid, total, free, capability, mig = [item.strip() for item in rows[0]]
        if not re.fullmatch(r"\d+\.\d+", capability):
            raise ValueError("计算能力未知")
        observed = _snapshot({"index": int(index), "name": name, "uuid": uuid,
            "total_mib": int(total), "free_mib": int(free), "compute_capability": [int(n) for n in capability.split(".")],
            "mig_mode": "N/A" if mig in {"[N/A]", "N/A"} else mig,
            "observed_at": datetime.now(timezone.utc).isoformat()})
    except (csv.Error, TypeError, ValueError):
        raise ValueError("GPU检测失败：需要唯一设备、有效UUID/容量/计算能力及MIG状态") from None
    _visible(observed)
    return observed


def _model(name):
    tokens = name.split()
    if "L4" in tokens:
        return "L4"
    if any(token == "A100" or token.startswith("A100-") for token in tokens):
        return "A100"
    return None


def _decision(observed, *, require_free=True):
    gpu = _model(observed["name"])
    if gpu is None:
        return False, None, "当前策略仅支持单张A100/L4；请另建硬件适配实验，低显存设备可独立探索QLoRA，不自动改本批配方。"
    if observed["mig_mode"] == "Enabled" or (gpu == "A100" and observed["mig_mode"] != "Disabled"):
        return False, gpu, "MIG已启用或状态未知；物理显存不能代表CUDA可用分区，停止试跑。"
    if observed["mig_mode"] not in {"Disabled", "N/A"}:
        return False, gpu, "无法确认完整GPU可用状态，停止试跑。"
    if tuple(observed["compute_capability"]) < (8, 0):
        return False, gpu, "此设备不满足本批原生BF16计算能力要求；不自动改精度。"
    if observed["total_mib"] < MIN_TOTAL_MIB:
        return False, gpu, "总显存低于22528MiB起跑门槛；不缩短8K长文或改为QLoRA。"
    if require_free and observed["free_mib"] < MIN_FREE_MIB:
        return False, gpu, "当前可用显存低于21504MiB起跑门槛；请检查占用后重试，不终止其他进程。"
    return True, gpu, "推荐固定8K BF16 LoRA校准与两步试跑；显存余量仅为前提，仍须真实CUDA、资源门和原生SWIFT验证。"


def recommend_gpu(snapshot=None):
    observed = _snapshot(read_gpu() if snapshot is None else snapshot)
    supported, gpu, reason = _decision(observed)
    return {"policy_version": POLICY_VERSION, "mode": "pilot", "supported": supported,
            "expected_gpu": gpu, "profile": gpu.lower() + "_bf16_8k_pilot_v1" if supported else None,
            "reason": reason, "recipe": copy.deepcopy(RECIPE), "recipe_sha256": hashlib.sha256(_encoded(RECIPE)).hexdigest(),
            "observed": observed}


def validate_selection(selection):
    if not isinstance(selection, dict) or set(selection) != SELECTION_FIELDS or type(selection.get("supported")) is not bool:
        raise ValueError("GPU选择字段无效，不能用额外字段替换固定配方")
    expected = recommend_gpu(selection["observed"])
    if _encoded(selection) != _encoded(expected) or not expected["supported"]:
        raise ValueError("GPU选择或固定配方改变/不支持：" + expected["reason"])
    return copy.deepcopy(selection)


def encoded_selection(selection):
    return _encoded(validate_selection(selection))


def verify_selection(selection, current=None, *, require_free=True):
    selected = validate_selection(selection)
    observed = _snapshot(read_gpu() if current is None else current)
    original = selected["observed"]
    if any(observed[key] != original[key] for key in SNAPSHOT_FIELDS - {"free_mib", "observed_at"}):
        raise ValueError("GPU稳定身份/容量/计算能力或MIG状态改变，请新建实验而非改写原选择")
    supported, _, reason = _decision(observed, require_free=require_free)
    if not supported:
        raise ValueError(reason)
    return observed


def validate_cuda(selection, details):
    selected = validate_selection(selection)
    observed = selected["observed"]
    fields = {"name", "uuid", "count", "capability", "total_bytes", "free_bytes", "bf16_supported", "matmul_passed"}
    if (not isinstance(details, dict) or set(details) != fields
            or type(details["count"]) is not int or details["count"] != 1
            or details["name"] != observed["name"]
            or not isinstance(details['uuid'], str) or details['uuid'].lower() != observed['uuid'][4:].lower()
            or not isinstance(details["capability"], list) or len(details["capability"]) != 2
            or any(type(n) is not int for n in details["capability"])
            or details["capability"] != observed["compute_capability"]
            or any(type(details[key]) is not int for key in ("total_bytes", "free_bytes"))
            or not 0 <= details["free_bytes"] <= details["total_bytes"]
            # FB总量与CUDA可用全局内存口径不同；身份由UUID核对，容量按真实门槛检查。
            or not MIN_TOTAL_MIB * 1024**2 <= details['total_bytes'] <= (observed['total_mib'] + 1) * 1024**2
            or details["free_bytes"] < MIN_FREE_MIB * 1024**2
            or details["bf16_supported"] is not True or details["matmul_passed"] is not True):
        raise ValueError("训练环境CUDA视图、容量或真实BF16运算未通过；不下载模型或启动训练")
    return copy.deepcopy(details)


def probe_cuda(selection):
    # 仅在独立训练venv调用；控制器/应用后端无需Torch。
    import torch
    validate_selection(selection)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("训练环境需要唯一可用CUDA设备")
    properties = torch.cuda.get_device_properties(0)
    free, _ = torch.cuda.mem_get_info(0)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if not bf16:
        raise ValueError("训练环境不支持原生BF16")
    x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    details = {"name": torch.cuda.get_device_name(0), "uuid": str(getattr(properties, 'uuid', '')),
        "count": torch.cuda.device_count(),
        "capability": list(torch.cuda.get_device_capability(0)), "total_bytes": int(properties.total_memory),
        "free_bytes": int(free), "bf16_supported": bool(bf16),
        "matmul_passed": bool(y.is_cuda and y.dtype == torch.bfloat16 and (y == 16).all().item())}
    return validate_cuda(selection, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cuda-check", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.cuda_check.read_text(encoding="utf-8"))
    verify_selection(selection)
    details = probe_cuda(selection)
    print(json.dumps({'physical': selection['observed'], 'cuda': details,
        'physical_minus_cuda_total_bytes': selection['observed']['total_mib'] * 1024**2 - details['total_bytes']},
        ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
