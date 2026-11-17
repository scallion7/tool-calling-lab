from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab import remediation_analysis as analysis
from tool_calling_lab.analysis import paired_clusters
from tool_calling_lab.evaluation import summarize
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "paired_clusters", lambda a, b: paired_clusters(a, b, repeats=100))
    config = tmp_path / "model.json"
    write_json(config, {"seed": 42, "input_token_budget": 200, "token_budget_tolerance": .01})
    files, tasks = {}, {}
    for split in analysis.SPLITS:
        rows = [{"id": f"{split}-{i}", "group": f"g{i // 2}", "category": "arithmetic" if i < 2 else "fields"}
                for i in range(4)]
        if split == "recovery_test":
            for i, row in enumerate(rows):
                row.update(state={"fault_plan": [{"tool": "t", "arguments": {}}]} if i % 2 else {},
                           recovery={"pair_id": f"p{i // 2}", "condition": "fault" if i % 2 else "clean"})
        tasks[split] = rows
        path = tmp_path / f"{split}.jsonl"
        write_jsonl(path, rows)
        files[split] = {"path": str(path), "sha256": sha256(path)}
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": files})
    spec = json.loads(Path("configs/remediation_campaign.json").read_text())
    spec.update(model_config=str(config), evaluation_manifest=str(manifest))
    spec_path = tmp_path / "campaign.json"
    write_json(spec_path, spec)

    def training(method, seed):
        run_id = f"E1-seed{seed}" if method == "original" else f"R3-{method}-train{seed}"
        directory = tmp_path / run_id
        strategy = "random" if method == "original" else method
        selection = {"seed": 42, "strategy": strategy, "train_seed": seed,
                     "actual_input_tokens": 200, "loss_tokens": 20}
        if method != "original":
            selection["source_summaries"] = {"original": {"actual_input_tokens": 100}, "added": {"actual_input_tokens": 100}}
        metrics = {"actual_input_tokens": 200, "actual_loss_tokens": 20, "optimizer_steps": 5,
                   "save_reload_verified": True}
        write_json(directory / "selection.json", selection)
        write_json(directory / "metrics.json", metrics)
        adapter = directory / "adapter"
        adapter.mkdir(exist_ok=True)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture, not a model")
        record = {"run_id": run_id, "kind": "train", "status": "completed", "seed": seed,
                  "selection_seed": 42, "strategy": strategy, "split": "dev", "protocol": "legacy",
                  "config": str(config), "config_sha256": sha256(config), "limit_tasks": None,
                  "campaign": {"name": spec["campaign"], "path": str(spec_path), "sha256": sha256(spec_path)},
                  "output_sha256": {name: sha256(directory / name) for name in ("metrics.json", "selection.json")}}
        write_json(directory / "run.json", record)
        return {**record, "record": str(directory / "run.json"), "summary": metrics}

    # Small equivalent budgets keep fixtures independent of production token counts.
    spec["mixture"].update(original_input_tokens=100, added_input_tokens=100)
    write_json(spec_path, spec)

    def evaluation(method="original", seed=42, split="test", successes=(True, False, True, False), protocol=None, injected=True):
        if protocol:
            run_id, strategy, adapter = f"R3-base-{protocol}-{split}", "random", None
        else:
            source = training(method, seed)
            adapter = str(Path(source["record"]).parent / "adapter")
            run_id, strategy = f"R3-{method}-train{seed}-{split}", source["strategy"]
        directory = tmp_path / run_id
        rows = []
        for task, success in zip(tasks[split], successes):
            row = {"task_id": task["id"], "group": task["group"], "family": task["group"], "success": success,
                   "format_valid": True, "failure": None if success else "wrong_answer", "calls": [], "call_count": 0,
                   "required_calls": 0, "matched_calls": 0, "unnecessary_calls": 0,
                   "clarification_task": False, "clarification_correct": False, "errors": []}
            if split == "recovery_test":
                fault = task["recovery"]["condition"] == "fault"
                exposed = fault and injected
                row["controlled_recovery"] = {**task["recovery"], "planned": int(fault), "injected": int(exposed),
                                              "observed_retries": int(exposed and success), "recovered": bool(exposed and success),
                                              "events": [{}] if exposed else []}
            rows.append(row)
        trajectory = directory / "trajectories.jsonl"
        write_jsonl(trajectory, rows)
        metrics = {**summarize(rows), "trajectories_sha256": sha256(trajectory)}
        write_json(directory / "metrics.json", metrics)
        record = {"run_id": run_id, "kind": "eval", "status": "completed", "seed": seed,
                  "selection_seed": 42, "strategy": strategy, "split": split, "protocol": protocol or "legacy",
                  "config": str(config), "config_sha256": sha256(config), "limit_tasks": None,
                  "campaign": {"name": spec["campaign"], "path": str(spec_path), "sha256": sha256(spec_path)},
                  "manifest": str(manifest), "manifest_sha256": sha256(manifest), "adapter": adapter,
                  "output_sha256": {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}}
        if adapter:
            record["adapter_sha256"] = {name: sha256(Path(adapter) / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
        write_json(directory / "run.json", record)
        return {**record, "record": str(directory / "run.json"), "summary": {key: metrics[key] for key in ("tasks", "successes", "task_success_rate")}}

    return spec_path, training, evaluation


def test_empty_and_unfinished_campaign_does_not_invent_results(campaign):
    spec, _, _ = campaign
    result = analysis.remediation_comparison([], spec)
    assert result["planned_runs"] == 50 and result["planned_evaluation_runs"] == 44
    assert result["completed_runs"] == 0 and not result["complete"]
    assert len(result["missing_or_incomplete_runs"]) == 50
    assert all(c["mean_difference"] is None for c in result["paired_comparisons"])
    # Unfinished artifact paths must never be opened.
    pending = {"run_id": "R3-base-legacy-dev", "status": "running", "record": "/missing/run.json"}
    result = analysis.remediation_comparison([pending], spec)
    assert result["missing_or_incomplete_runs"][0]["status"] == "running"
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.remediation_comparison([pending, pending], spec)


def test_complete_matrix_keeps_seed_and_category_denominators(campaign):
    spec, train, evaluate = campaign
    rows = [train(method, seed) for method in analysis.METHODS[1:] for seed in analysis.SEEDS]
    for protocol in ("legacy", "native"):
        rows.extend(evaluate(split=split, protocol=protocol) for split in analysis.SPLITS)
    patterns = {"original": (False, False, False, False), "random_added": (True, False, True, False),
                "targeted_added": (True, True, True, True)}
    for method in analysis.METHODS:
        for seed in analysis.SEEDS:
            rows.extend(evaluate(method, seed, split, patterns[method]) for split in analysis.SPLITS)
    result = analysis.remediation_comparison(rows, spec)
    assert result["complete"] and result["completed_runs"] == 50
    assert result["completed_new_training_runs"] == 6 and result["completed_evaluation_runs"] == 44
    assert len(result["training_budgets"]) == 9
    assert len(result["controlled_recovery"]["runs"]) == 11
    assert len(result["controlled_recovery"]["paired_fault_minus_clean"]) == 5
    for contrast in result["paired_comparisons"]:
        assert contrast["mean_difference"] == .5
        assert contrast["paired_seeds"] == [42, 43, 44]
    # The frozen plan makes content replacement auxiliary, even on the test split.
    assert [(c["contrast"], c["split"]) for c in result["paired_comparisons"] if c["primary"]] == [
        ("targeted_added-random_added", "test")]
    summary = result["methods"]["random_added"]["test"]
    assert summary["tasks_per_seed"] == 4 and summary["successes"] == [2, 2, 2]
    assert summary["by_category"]["arithmetic"] == {"tasks_per_seed": 2, "successes": [1, 1, 1], "mean_success_rate": .5}


def test_recovery_separates_assignment_from_exposure_and_zero_denominator(campaign):
    spec, _, evaluate = campaign
    row = evaluate(split="recovery_test", protocol="native", successes=(True, False, True, False), injected=False)
    result = analysis.remediation_comparison([row], spec)
    recovery = result["controlled_recovery"]["runs"][0]
    assert recovery["planned_faults"] == 2 and recovery["injected_faults"] == 0
    assert recovery["recovery_given_exposure"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert recovery["fault_assignment_success"] == {"numerator": 0, "denominator": 2, "rate": 0}
    contrast = result["controlled_recovery"]["paired_fault_minus_clean"][0]
    assert contrast["tasks"] == 2 and contrast["clusters"] == 2
    assert contrast["mean_difference"] == -1


@pytest.mark.parametrize("defect", ["duplicate_id", "trajectory_checksum", "summary", "record_seed", "adapter", "training_tokens", "recovery"])
def test_changed_or_inconsistent_evidence_fails_closed(campaign, defect):
    spec, _, evaluate = campaign
    row = evaluate(split="recovery_test" if defect == "recovery" else "test")
    directory = Path(row["record"]).parent
    if defect in {"duplicate_id", "trajectory_checksum", "recovery"}:
        path = directory / "trajectories.jsonl"
        data = read_jsonl(path)
        if defect == "recovery":
            data[1]["controlled_recovery"]["planned"] = 0
        else:
            data[0] = data[1]
        write_jsonl(path, data)
        if defect != "trajectory_checksum":
            metrics = json.loads((directory / "metrics.json").read_text())
            metrics["trajectories_sha256"] = sha256(path)
            write_json(directory / "metrics.json", metrics)
            record = json.loads(Path(row["record"]).read_text())
            record["output_sha256"].update({name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")})
            write_json(row["record"], record)
    elif defect == "summary":
        row["summary"]["successes"] = 4
    elif defect == "record_seed":
        record = json.loads(Path(row["record"]).read_text())
        record["selection_seed"] = 73
        write_json(row["record"], record)
    elif defect == "adapter":
        (Path(row["adapter"]) / "adapter_model.safetensors").write_bytes(b"changed")
    else:
        path = Path(row["adapter"]).parent / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["actual_input_tokens"] = 400
        write_json(path, metrics)
    with pytest.raises(ValueError):
        analysis.remediation_comparison([row], spec)


def test_partial_comparison_labels_missing_training_seeds(campaign):
    spec, _, evaluate = campaign
    rows = [evaluate("random_added", successes=(False,) * 4), evaluate("targeted_added", successes=(True,) * 4)]
    result = analysis.remediation_comparison(rows, spec)
    contrast = result["paired_comparisons"][1]
    assert contrast["split"] == "test" and contrast["mean_difference"] == 1
    assert not contrast["complete"] and contrast["missing_seeds"] == [43, 44]
