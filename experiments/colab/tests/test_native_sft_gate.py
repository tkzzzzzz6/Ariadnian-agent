"""CPU contracts only; authored data do not prove an L4/SWIFT run succeeded."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_selection_preserves_original_train_rows_and_covers_both_stress_extremes():
    from native_sft_gate import select_train
    rows = [{"id": f"train-{i}", "split": "train", "messages": [str(i)]} for i in range(12)]
    lengths = [(900 - i, 10 + i) for i in range(12)]
    before = copy.deepcopy(rows)
    selected = select_train(rows, lengths)
    assert [r["id"] for r in selected] == ["train-0", "train-1", "train-2", "train-3",
                                           "train-8", "train-9", "train-10", "train-11"]
    assert rows == before
    assert all(any(row is original for original in rows) for row in selected)
    assert select_train(rows, lengths) == selected
    with pytest.raises(ValueError, match="train"):
        select_train([*rows[:11], {**rows[11], "split": "dev"}], lengths)
    with pytest.raises(ValueError):
        select_train(rows[:7], lengths[:7])


@pytest.fixture
def approved_root(tmp_path, monkeypatch):
    from cpt import core, launch, schema, sft
    import paired_job
    root = tmp_path / "ariadne_paired_fixture"
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    docs = [{"id": split, "family_id": split, "title": split, "language": "en", "domain": "fixture",
             "kind": "report", "split": split, "license": "CC0-1.0", "source_url": "https://example.test/" + split,
             "revision": "authored-test-only", "blocks": [{"id": "p", "type": "paragraph",
             "text": "Authored source " + split, "section_path": [], "page": None}]}
            for split in ("train", "dev")]
    core.write_jsonl(inputs / "sources.jsonl", docs)
    reviews_base = {"decision": "approved", "reviewer_type": "human", "reviewer": "AUTHORED TEST FIXTURE",
                    "reason": "No actual human approval", "license_decision": "approved",
                    "license_evidence": ["https://example.test/license"]}
    core.write_jsonl(inputs / "source_reviews.jsonl", [dict(reviews_base, document_id=d["id"],
                    document_sha256=core.digest(d)) for d in docs])
    records = [{"id": f"{split}-{i}", "split": split, "source_document_ids": [split],
                "license": "CC0-1.0", "kind": "human_qa", "messages": [
                {"role": "user", "content": f"<source_excerpts>{split} {i}</source_excerpts>\n\nQuestion: Q{split}{i}?"},
                {"role": "assistant", "content": f"Answer {i}."}]}
               for split, count in (("train", 128), ("dev", 32)) for i in range(count)]
    for arm in ("short", "long"):
        core.write_jsonl(inputs / f"{arm}_records.jsonl", records)
        core.write_jsonl(inputs / f"{arm}_reviews.jsonl", [dict(reviews_base, record_id=r["id"],
             record_sha256=core.digest(r), source_sha256={r["split"]: core.digest(docs[r["split"] == "dev"])})
             for r in records])
    names = ["sources.jsonl", "source_reviews.jsonl", "short_records.jsonl", "long_records.jsonl",
             "short_reviews.jsonl", "long_reviews.jsonl"]
    core.write_json(inputs / "approval.json", {"schema_version": "phase2-human-approval-v1",
        "scope": "internal_sft_only", "reviewer_type": "human", "user_statement": "Authored test only",
        "files": {name: core.file_hash(inputs / name) for name in names}})
    core.write_json(root / "bundle_manifest.json", {"files": {}})
    monkeypatch.setattr(sft, "load_native_tokenizer", lambda _: SimpleNamespace(
        count=len, metadata={"model_lock_sha256": "a" * 64}))
    monkeypatch.setattr(launch, "_locked_assets", lambda _: (
        {"repository": schema.MODEL_REPO, "revision": schema.MODEL_REVISION}, "a" * 64))
    paired = root / "experiments/ms_swift/.cache/paired"
    paired.mkdir(parents=True)
    core.write_json(paired / "recipe.json", paired_job.paired_recipe(128))
    for arm in ("short", "long"):
        sft.prepare_sft(inputs / f"{arm}_records.jsonl", inputs / "sources.jsonl", root / "assets",
            paired / arm / "prepared", reviews_path=inputs / f"{arm}_reviews.jsonl",
            source_reviews_path=inputs / "source_reviews.jsonl", allowed_licenses=["CC0-1.0"],
            sequence_length=8192, mode="training")
        launch.plan(paired / arm / "prepared", paired / "recipe.json", paired / arm / "plan")
    core.write_json(paired / "pair_verification.json", {"schema_version": "paired-pilot-preparation-v1",
        "verified": True, "counts": {"train": 128, "dev": 32}, "arms": {arm: {
            "plan": str(paired / arm / "plan/launch_plan.json"),
            "plan_sha256": core.file_hash(paired / arm / "plan/launch_plan.json")} for arm in ("short", "long")}})
    return root


def mock_encoding(monkeypatch):
    import native_sft_gate as gate
    from cpt import core, swift_verify
    monkeypatch.setattr(gate, "encoded_lengths", lambda rows, _: [
        (8000 - i, 100 + i) for i in range(len(rows))])

    def verify(plan):
        return {"verified": True, "datasets": {split: {"records": len(core.read_jsonl(path)),
            "dropped_records": 0, "sha256": core.file_hash(path), "min_input_length": 4096,
            "max_input_length": 8192} for split, path in plan["datasets"].items()}}
    monkeypatch.setattr(swift_verify, "verify_template", verify)


def test_prepare_uses_real_admission_without_changing_formal_plans_or_approval(approved_root, monkeypatch):
    import native_sft_gate as gate
    from cpt import core
    mock_encoding(monkeypatch)
    root = approved_root
    before = {p: p.read_bytes() for p in (root / "inputs").iterdir() if p.is_file()}
    formal = root / "experiments/ms_swift/.cache/paired/long/plan/launch_plan.json"
    formal_bytes = formal.read_bytes()
    result = gate.prepare_gate(root, ["CC0-1.0"])
    assert result["counts"] == {"train": 8, "dev": 32}
    selected = core.read_jsonl(root / "experiments/ms_swift/.cache/paired/native_gate/long_records.jsonl")
    train_ids = [r["id"] for r in selected if r["split"] == "train"]
    assert train_ids == ["train-0", "train-1", "train-2", "train-3", "train-124", "train-125", "train-126", "train-127"]
    assert [r for r in selected if r["split"] == "dev"] == core.read_jsonl(root / "inputs/long_records.jsonl")[128:]
    plan = json.loads(Path(result["plan"]).read_text())
    assert plan["recipe"]["parameters"]["max_steps"] == 2
    assert plan["recipe"]["parameters"]["eval_steps"] == 1
    assert plan["recipe"]["parameters"]["gradient_accumulation_steps"] == 8
    assert "init_adapter" not in plan
    assert plan["dataset_sha256"]["dev"] == json.loads(formal_bytes)["dataset_sha256"]["dev"]
    assert formal.read_bytes() == formal_bytes
    assert all(path.read_bytes() == original for path, original in before.items())
    with pytest.raises(ValueError):
        gate.prepare_gate(root, ["CC0-1.0"])


@pytest.mark.parametrize("mutation", ["missing", "pending", "ai", "stale"])
def test_missing_or_forged_approval_stops_before_gate_export(approved_root, monkeypatch, mutation):
    import native_sft_gate as gate
    from cpt import core
    mock_encoding(monkeypatch)
    path = approved_root / "inputs/long_reviews.jsonl"
    rows = core.read_jsonl(path)
    if mutation == "missing":
        rows.pop(0)
    elif mutation == "pending":
        rows[0]["decision"] = "pending"
    elif mutation == "ai":
        rows[0]["reviewer_type"] = "ai"
    else:
        rows[0]["record_sha256"] = "b" * 64
    core.write_jsonl(path, rows)
    # Hash renewal alone cannot turn bad per-record review claims into admission.
    approval = json.loads((approved_root / "inputs/approval.json").read_text())
    approval["files"][path.name] = core.file_hash(path)
    core.write_json(approved_root / "inputs/approval.json", approval)
    with pytest.raises(ValueError):
        gate.prepare_gate(approved_root, ["CC0-1.0"])
    assert not (approved_root / "experiments/ms_swift/.cache/paired/native_gate").exists()


def test_audit_rejects_missing_nonfinite_or_incomplete_dev_evaluations():
    from native_sft_gate import validate_audit
    summary = {"optimizer_steps": 2, "consumed_sequences": 16}
    steps = [{"optimizer_step": i, "sequences": 8, "microsteps": 8,
              "optimizer_step_skipped": False} for i in (1, 2)]
    dev = [{"step": 1, "eval_loss": 2.0}, {"step": 2, "eval_loss": 1.9}]
    validate_audit(summary, steps, dev)
    for broken in (dev[:1], [{"step": 1, "eval_loss": float("nan")}, dev[1]],
                   [{"step": 1, "eval_loss": 2.0}, {"step": 3, "eval_loss": 1.9}]):
        with pytest.raises(ValueError):
            validate_audit(summary, steps, broken)
    with pytest.raises(ValueError):
        validate_audit({**summary, "consumed_sequences": 8}, steps, dev)
    with pytest.raises(ValueError):
        validate_audit(summary, [{**steps[0], "optimizer_step_skipped": True}, steps[1]], dev)


def checkpoint_fixture(root, drive):
    from best_checkpoint import BestStore, inspect_checkpoint
    from cpt import core
    plan_path = root / "experiments/ms_swift/.cache/paired/native_gate/long/plan/launch_plan.json"
    checkpoint = plan_path.parent / "checkpoints/checkpoint-1"
    checkpoint.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"authored fixture")
    core.write_json(checkpoint / "trainer_state.json", {"global_step": 1, "best_global_step": 1,
            "best_metric": 2.0, "best_model_checkpoint": str(checkpoint)})
    core.write_json(plan_path, {"output_dir": str(plan_path.parent), "checkpoint_dir": str(checkpoint.parent)})
    store = BestStore(drive / "native_gate/best/long-seed17", "plan-" + core.file_hash(plan_path))
    best = store.publish(checkpoint, 1, 2.0, provenance={"plan_sha256": core.file_hash(plan_path)})
    (plan_path.parent / "training_audit").mkdir()
    core.write_json(plan_path.parent / "training_audit/best.json", best)
    return plan_path, checkpoint


def test_unpublished_finds_missing_or_corrupted_gate_best(tmp_path):
    import native_sft_gate as gate
    root, drive = tmp_path / "run", tmp_path / "drive"
    assert gate.unpublished(root, drive) == []
    plan, checkpoint = checkpoint_fixture(root, drive)
    assert gate.unpublished(root, drive) == []
    (drive / "native_gate/best/long-seed17/checkpoint-1/optimizer.pt").write_bytes(b"corrupted")
    assert gate.unpublished(root, drive)[0]["arm"] == "native_gate/long"
    (drive / "native_gate/best/long-seed17/OWNER.json").unlink()
    assert gate.unpublished(root, drive)
    assert not (drive / "native_gate/best/long-seed17/OWNER.json").exists()


def test_child_environment_is_scoped_and_probe_failure_retains_status(approved_root, monkeypatch):
    import native_sft_gate as gate
    from cpt import core
    mock_encoding(monkeypatch)
    drive = approved_root.parent / "drive"
    drive.mkdir()
    core.write_json(drive / "OWNER.json", {"run_id": "fixture",
                    "bundle_manifest_sha256": core.file_hash(approved_root / "bundle_manifest.json")})
    monkeypatch.setenv("ARIADNE_DRIVE_RUN", str(drive))
    observed = []

    def failing_child(argv, **kwargs):
        observed.append((argv, kwargs))
        assert kwargs["env"]["ARIADNE_DRIVE_RUN"] == str(drive / "native_gate")
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(gate.subprocess, "run", failing_child)
    with pytest.raises(RuntimeError):
        gate.run_gate(approved_root, drive, ["CC0-1.0"])
    assert len(observed) == 1
    assert os.environ["ARIADNE_DRIVE_RUN"] == str(drive)
    result = json.loads((approved_root / "evidence/native_sft_gate.json").read_text())
    assert result["status"] == "failed"
    assert result["stage"] == "training"
    assert not result["checkpoint_reload_verified"]
    assert not result["formal_training_completed"]
    assert not (drive / "best").exists()


def completed_training(root, drive, plan_path):
    from best_checkpoint import BestStore
    from cpt import core
    plan = json.loads(plan_path.read_text())
    checkpoint = Path(plan["checkpoint_dir"]) / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"authored fixture; not model weights")
    core.write_json(checkpoint / "trainer_state.json", {"global_step": 1, "best_global_step": 1,
            "best_metric": 2.0, "best_model_checkpoint": str(checkpoint)})
    audit = plan_path.parent / "training_audit"
    audit.mkdir()
    store = BestStore(drive / "native_gate/best/long-seed17", "plan-" + core.file_hash(plan_path))
    best = store.publish(checkpoint, 1, 2.0, provenance={"plan_sha256": core.file_hash(plan_path)})
    core.write_json(audit / "best.json", best)
    steps = [{"optimizer_step": i, "sequences": 8, "microsteps": 8,
              "optimizer_step_skipped": False} for i in (1, 2)]
    core.write_jsonl(audit / "optimizer_steps.jsonl", steps)
    core.write_jsonl(audit / "dev_evaluations.jsonl", [{"step": 1, "eval_loss": 2.0}, {"step": 2, "eval_loss": 2.1}])
    core.write_json(audit / "summary.json", {"optimizer_steps": 2, "consumed_sequences": 16,
                    "optimizer_steps_sha256": core.file_hash(audit / "optimizer_steps.jsonl")})
    core.write_json(plan_path.parent / "launch_receipt.json", {"status": "process_exited", "returncode": 0,
                    "plan_sha256": core.file_hash(plan_path)})
    return checkpoint


@pytest.mark.parametrize("mutation", [None, "missing_best", "failed_receipt", "wrong_best", "wrong_reload", "reload_failed"])
def test_success_requires_published_best_process_provenance_and_independent_reload(approved_root, monkeypatch, mutation):
    import native_sft_gate as gate
    from cpt import core
    mock_encoding(monkeypatch)
    drive = approved_root.parent / "drive"
    drive.mkdir()
    core.write_json(drive / "OWNER.json", {"run_id": "fixture",
                    "bundle_manifest_sha256": core.file_hash(approved_root / "bundle_manifest.json")})
    monkeypatch.setenv("ARIADNE_DRIVE_RUN", str(drive))
    calls = []

    def authored_gpu_boundary(argv, **kwargs):
        calls.append(argv)
        assert kwargs["env"]["ARIADNE_DRIVE_RUN"] == str(drive / "native_gate")
        plan_path = Path(argv[argv.index("--plan") + 1])
        if "training_audit.py" in str(argv[1]):
            checkpoint = completed_training(approved_root, drive, plan_path)
            if mutation == "missing_best":
                (plan_path.parent / "training_audit/best.json").unlink()
            if mutation == "failed_receipt":
                core.write_json(plan_path.parent / "launch_receipt.json", {"status": "starting", "returncode": 0,
                    "plan_sha256": core.file_hash(plan_path)})
            if mutation == "wrong_best":
                core.write_jsonl(plan_path.parent / "training_audit/dev_evaluations.jsonl",
                                [{"step": 1, "eval_loss": 2.0}, {"step": 2, "eval_loss": 1.5}])
        else:
            if mutation == "reload_failed":
                return SimpleNamespace(returncode=1)
            checkpoint = plan_path.parent / "checkpoints/checkpoint-1"
            core.write_json(Path(argv[argv.index("--output") + 1]), {"schema_version": "native-sft-gate-reload-v1",
                "status": "succeeded", "checkpoint_reload_verified": True, "finite_logits": True,
                "all_parameters_cuda": True, "checkpoint": str(checkpoint),
                "plan_sha256": "b" * 64 if mutation == "wrong_reload" else core.file_hash(plan_path)})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gate.subprocess, "run", authored_gpu_boundary)
    if mutation is None:
        result = gate.run_gate(approved_root, drive, ["CC0-1.0"])
        assert result["status"] == "passed" and result["checkpoint_reload_verified"]
        audit = Path(result["preparation"]["plan"]).parent / "training_audit"
        assert result["dev_evaluations_sha256"] == core.file_hash(audit / "dev_evaluations.jsonl")
        assert len(calls) == 2
    else:
        with pytest.raises((ValueError, RuntimeError, OSError)):
            gate.run_gate(approved_root, drive, ["CC0-1.0"])
        result = json.loads((approved_root / "evidence/native_sft_gate.json").read_text())
        assert result["status"] == "failed" and not result["checkpoint_reload_verified"]
        if mutation in {"missing_best", "failed_receipt", "wrong_best"}:
            assert len(calls) == 1
    assert os.environ["ARIADNE_DRIVE_RUN"] == str(drive)
    assert not (drive / "best").exists()
    assert not result["formal_training_completed"] and not result["quality_improvement_measured"]
