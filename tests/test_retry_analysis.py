from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab import retry_analysis as analysis
from tool_calling_lab.analysis import paired_clusters
from tool_calling_lab.evaluation import evaluate, summarize
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.sandbox import SEEN_TOOLS


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "paired_clusters", lambda a, b: paired_clusters(a, b, repeats=100))
    index = {}
    monkeypatch.setattr(analysis, "historical_index", lambda _: index)
    config = tmp_path / "model.json"
    write_json(config, {"seed": 42, "input_token_budget": 240, "token_budget_tolerance": .01})
    original_tasks = [{"id": f"old-{i}", "split": "train"} for i in range(12)]
    added_tasks = [{"id": f"train-{i}-{condition}", "split": "train",
                    "recovery": {"pair_id": f"train-pair-{i}", "condition": condition}}
                   for i in range(12) for condition in ("clean", "fault")]
    original_data = tmp_path / "original-train.jsonl"
    write_jsonl(original_data, original_tasks)
    original_manifest = tmp_path / "original.json"
    write_json(original_manifest, {"files": {"train": {"path": str(original_data), "sha256": sha256(original_data)}}})
    train_data = tmp_path / "train.jsonl"
    write_jsonl(train_data, added_tasks)
    files = {"train": {"path": str(train_data), "sha256": sha256(train_data)}}
    tasks = {}
    for split in analysis.SPLITS:
        tasks[split] = []
        for i in range(4):
            paired = split != "test"
            entity = i // 2 if paired else i
            condition = "fault" if paired and i % 2 else "clean"
            call = {"tool": "get_stock", "arguments": {"product_id": f"P{entity}"}}
            task = {"id": f"{split}-{i}", "group": f"{split}-g{i // 2}", "family": "stock", "split": split,
                    "category": "fields", "max_actions": 4, "user": f"Read stock P{entity}", "tools": SEEN_TOOLS,
                    "state": {"stock": {f"P{entity}": {"quantity": 10 + entity}}},
                    "goal": {"required_calls": [call], "terminal": {"type": "answer", "value": {"quantity": 10 + entity}}}}
            if paired:
                task["recovery"] = {"pair_id": f"{split}-p{entity}", "condition": condition}
                if condition == "fault":
                    task["state"]["fault_plan"] = [deepcopy(call)]
            tasks[split].append(task)
        path = tmp_path / (split + ".jsonl")
        write_jsonl(path, tasks[split])
        files[split] = {"path": str(path), "sha256": sha256(path)}
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": files})
    spec = json.loads(Path("configs/retry_campaign.json").read_text())
    spec.update(model_config=str(config), original_training_manifest=str(original_manifest), evaluation_manifest=str(manifest))
    spec["mixture"].update(original_input_tokens=120, added_input_tokens=120)
    spec["frozen_inputs"] = {str(path): sha256(path) for path in (config, original_manifest, manifest)}
    spec_path = tmp_path / "campaign.json"
    write_json(spec_path, spec)
    training_rows = {}

    def training(method, seed):
        key = method, seed
        if key in training_rows:
            return deepcopy(training_rows[key])
        run_id = analysis.training_id(method, seed)
        directory = tmp_path / run_id
        strategy = "random_added" if method == "r3_random" else method
        condition = "fault" if method == "retry_random" else "clean"
        count = 4 if method == "retry_random" else 6
        selection = {"seed": 42, "selection_seed": 42, "strategy": strategy, "train_seed": seed,
                     "actual_input_tokens": 240, "loss_tokens": 24, "tasks": 6 + count,
                     "task_ids": [f"old-{i}" for i in range(6)] + [f"train-{i}-{condition}" for i in range(count)],
                     "source_summaries": {"original": {"actual_input_tokens": 120, "loss_tokens": 12, "tasks": 6},
                                          "added": {"actual_input_tokens": 120, "loss_tokens": 12, "tasks": count, "condition": condition}}}
        if method != "r3_random":
            selection["selected_pair_ids"] = [f"train-pair-{i}" for i in range(count)]
            selection["source_provenance"] = {
                "original": {"manifest": str(original_manifest), "manifest_sha256": sha256(original_manifest),
                             "data_path": str(original_data), "data_sha256": sha256(original_data)},
                "added": {"manifest": str(manifest), "manifest_sha256": sha256(manifest),
                          "data_path": str(train_data), "data_sha256": sha256(train_data)}}
        metrics = {"actual_input_tokens": 240, "actual_loss_tokens": 24, "optimizer_steps": 5,
                   "save_reload_verified": True}
        write_json(directory / "selection.json", selection)
        write_json(directory / "metrics.json", metrics)
        adapter = directory / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture, not weights")
        source_manifest = original_manifest if method == "r3_random" else manifest
        record = {"run_id": run_id, "kind": "train", "status": "completed", "seed": seed, "selection_seed": 42,
                  "strategy": strategy, "split": "dev", "protocol": "legacy", "config": str(config),
                  "config_sha256": sha256(config), "limit_tasks": None, "adapter": None,
                  "manifest": str(source_manifest), "manifest_sha256": sha256(source_manifest),
                  "campaign": {"name": spec["campaign"], "path": str(spec_path), "sha256": sha256(spec_path)},
                  "output_sha256": {name: sha256(directory / name) for name in (
                      "metrics.json", "selection.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")}}
        write_json(directory / "run.json", record)
        if method == "r3_random":
            index[run_id] = {"files": [{"relative_path": str(path.relative_to(directory)),
                                        "sha256": sha256(path), "bytes": path.stat().st_size}
                                       for path in directory.rglob("*") if path.is_file()]}
        training_rows[key] = {**record, "record": str(directory / "run.json"), "summary": metrics}
        return deepcopy(training_rows[key])

    def evaluation(method="clean_random", seed=42, split="test", successes=(True, False, True, False), protocol=None, exposed=True):
        if protocol:
            run_id, strategy, adapter = f"R4-base-{protocol}-{split}", "random", None
        else:
            source = training(method, seed)
            adapter = str(Path(source["record"]).parent / "adapter")
            run_id, strategy = f"R4-{method}-train{seed}-{split}", source["strategy"]
        directory = tmp_path / run_id
        trajectories = []
        for task, success in zip(tasks[split], successes):
            action = {"type": "call", **deepcopy(task["goal"]["required_calls"][0])}
            terminal = deepcopy(task["goal"]["terminal"])
            if not success:
                terminal["value"]["quantity"] = -1
            actions = [action]
            if success and task["state"].get("fault_plan"):
                actions.append(deepcopy(action))
            if not exposed:
                actions = []
            actions.append(terminal)
            turns = list(range(len(actions)))
            row = evaluate(task, actions, action_turns=turns)
            row.update(actions=actions, action_turns=turns)
            trajectories.append(row)
        path = directory / "trajectories.jsonl"
        write_jsonl(path, trajectories)
        metrics = {**summarize(trajectories), "trajectories_sha256": sha256(path)}
        write_json(directory / "metrics.json", metrics)
        record = {"run_id": run_id, "kind": "eval", "status": "completed", "seed": seed, "selection_seed": 42,
                  "strategy": strategy, "split": split, "protocol": protocol or "legacy", "config": str(config),
                  "config_sha256": sha256(config), "limit_tasks": None, "adapter": adapter,
                  "manifest": str(manifest), "manifest_sha256": sha256(manifest),
                  "campaign": {"name": spec["campaign"], "path": str(spec_path), "sha256": sha256(spec_path)},
                  "output_sha256": {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}}
        if adapter:
            record["adapter_sha256"] = {name: sha256(Path(adapter) / name) for name in (
                "adapter_config.json", "adapter_model.safetensors")}
        write_json(directory / "run.json", record)
        return {**record, "record": str(directory / "run.json"),
                "summary": {key: metrics[key] for key in ("tasks", "successes", "task_success_rate")}}

    def matrix(patterns=None):
        defaults = {"r3_random": (False,) * 4, "clean_random": (True, False, True, False), "retry_random": (True,) * 4}
        patterns = patterns or defaults
        rows = [training(method, seed) for method in analysis.METHODS[1:] for seed in analysis.SEEDS]
        rows += [evaluation(split=split, protocol=protocol) for protocol in ("legacy", "native") for split in analysis.SPLITS]
        for method in analysis.METHODS:
            for seed in analysis.SEEDS:
                rows.extend(evaluation(method, seed, split, patterns.get((method, split), patterns[method])) for split in analysis.SPLITS)
        return rows
    return spec_path, training, evaluation, matrix


def test_empty_or_unfinished_campaign_never_claims_success(campaign):
    spec, _, _, _ = campaign
    result = analysis.retry_comparison([], spec)
    assert result["completed_runs"] == 0 and result["planned_runs"] == 39
    assert result["planned_new_training_runs"] == 6 and result["planned_evaluation_runs"] == 33
    assert len(result["missing_or_incomplete_runs"]) == 39
    assert result["success_assessment"]["supported"] is None
    assert all(c["mean_difference"] is None for c in result["paired_comparisons"])
    pending = {"run_id": "R4-base-legacy-dev", "status": "running", "record": "/unavailable/run.json"}
    result = analysis.retry_comparison([pending], spec)
    assert result["missing_or_incomplete_runs"][0]["status"] == "running"
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.retry_comparison([pending, pending], spec)


def test_complete_matrix_uses_fault_assignments_as_sole_primary(campaign):
    spec, _, _, matrix = campaign
    result = analysis.retry_comparison(matrix(), spec)
    assert result["complete"] and result["completed_runs"] == 39
    assert result["completed_evaluation_runs"] == 33 and result["completed_new_training_runs"] == 6
    primary = [c for c in result["paired_comparisons"] if c["primary"]]
    assert len(primary) == 1
    primary = primary[0]
    assert (primary["contrast"], primary["split"], primary["condition"]) == (
        "retry_random-clean_random", "recovery_test", "fault")
    assert primary["tasks"] == 2 and primary["mean_difference"] == 1
    combined = next(c for c in result["paired_comparisons"] if c["contrast"] == primary["contrast"]
                    and c["split"] == "recovery_test" and c["condition"] == "all")
    assert combined["tasks"] == 4 and combined["mean_difference"] == .5 and not combined["primary"]
    assert result["success_assessment"]["status"] == "supported"
    assert len(result["post_tool_diagnostics"]) == 33
    assert len(result["training_budgets"]) == 9
    assert len(result["training_pair_coverage"]) == 3
    assert result["training_pair_coverage"][0]["pair_jaccard"] == 4 / 6
    assert result["methods"]["retry_random"]["recovery_test"]["by_condition"]["fault"]["successes"] == [2, 2, 2]
    assert len(result["controlled_recovery"]["runs"]) == 22


def test_clean_success_alone_cannot_support_recovery_training(campaign):
    spec, _, _, matrix = campaign
    patterns = {"r3_random": (False,) * 4, "clean_random": (False,) * 4,
                "retry_random": (True, False, True, False)}
    result = analysis.retry_comparison(matrix(patterns), spec)
    primary = next(c for c in result["paired_comparisons"] if c["primary"])
    assert primary["mean_difference"] == 0
    assert result["success_assessment"]["supported"] is False
    assert result["success_assessment"]["primary_interval_pass"] is False


def test_clean_test_guardrail_and_complete_matrix_are_required(campaign):
    spec, _, _, matrix = campaign
    patterns = {"r3_random": (False,) * 4, "clean_random": (True, False, True, False),
                "retry_random": (True,) * 4, ("clean_random", "test"): (True,) * 4,
                ("retry_random", "test"): (False,) * 4}
    rows = matrix(patterns)
    result = analysis.retry_comparison(rows, spec)
    assert result["success_assessment"]["primary_interval_pass"] is True
    assert result["success_assessment"]["clean_test_guardrail_pass"] is False
    assert result["success_assessment"]["supported"] is False
    incomplete = analysis.retry_comparison(rows[1:], spec)
    assert incomplete["success_assessment"]["supported"] is None
    assert incomplete["success_assessment"]["status"] == "incomplete"


def test_zero_exposure_remains_null_with_all_assignments_retained(campaign):
    spec, _, evaluate_run, _ = campaign
    row = evaluate_run(split="recovery_test", protocol="legacy", successes=(False,) * 4, exposed=False)
    result = analysis.retry_comparison([row], spec)
    recovery = result["controlled_recovery"]["runs"][0]
    assert recovery["fault_assignment_success"] == {"numerator": 0, "denominator": 2, "rate": 0}
    assert recovery["recovery_given_exposure"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert result["post_tool_diagnostics"][0]["rates"]["wrong_output_given_observed_inputs"]["denominator"] == 0


@pytest.mark.parametrize("defect", ["trajectory_hash", "duplicate_task", "summary", "campaign", "adapter", "training_seed", "training_totals", "selected_pairs", "historical_file"])
def test_changed_evidence_is_rejected(campaign, defect):
    spec, _, evaluate_run, _ = campaign
    row = evaluate_run(method="r3_random" if defect == "historical_file" else "clean_random", split="recovery_test")
    directory = Path(row["record"]).parent
    record = json.loads(Path(row["record"]).read_text())
    train_dir = Path(record["adapter"]).parent
    if defect in {"trajectory_hash", "duplicate_task"}:
        path = directory / "trajectories.jsonl"
        trajectories = read_jsonl(path)
        trajectories[0] = deepcopy(trajectories[1])
        write_jsonl(path, trajectories)
        if defect == "duplicate_task":
            metrics = json.loads((directory / "metrics.json").read_text())
            metrics["trajectories_sha256"] = sha256(path)
            write_json(directory / "metrics.json", metrics)
            record["output_sha256"].update({name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")})
    elif defect == "summary":
        row["summary"]["successes"] = 99
    elif defect == "campaign":
        record["campaign"]["sha256"] = "incorrect"
    elif defect == "adapter":
        (train_dir / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    elif defect == "historical_file":
        historical = json.loads((train_dir / "run.json").read_text())
        historical["irrelevant_looking_change"] = True
        write_json(train_dir / "run.json", historical)
    else:
        selected = json.loads((train_dir / "selection.json").read_text())
        if defect == "training_seed":
            selected["train_seed"] = 44
        elif defect == "training_totals":
            selected["source_summaries"]["added"]["actual_input_tokens"] += 10
        else:
            selected["selected_pair_ids"][0] = "missing-pair"
        write_json(train_dir / "selection.json", selected)
        training_record = json.loads((train_dir / "run.json").read_text())
        training_record["output_sha256"]["selection.json"] = sha256(train_dir / "selection.json")
        write_json(train_dir / "run.json", training_record)
    write_json(directory / "run.json", record)
    with pytest.raises(ValueError):
        analysis.retry_comparison([row], spec)


def test_partial_primary_is_descriptive_only(campaign):
    spec, _, evaluate_run, _ = campaign
    rows = [evaluate_run("clean_random", split="recovery_test", successes=(False,) * 4),
            evaluate_run("retry_random", split="recovery_test", successes=(True,) * 4)]
    result = analysis.retry_comparison(rows, spec)
    primary = next(c for c in result["paired_comparisons"] if c["primary"])
    assert primary["paired_seeds"] == [42] and primary["missing_seeds"] == [43, 44]
    assert primary["mean_difference"] == 1 and not primary["complete"]
    assert result["success_assessment"]["supported"] is None
