from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab import prompt_analysis as analysis
from tool_calling_lab.analysis import paired_clusters
from tool_calling_lab.evaluation import evaluate, evaluator_version, summarize
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.prompt_campaign import planned_runs, training_id
from tool_calling_lab.protocol import prompt_profile_metadata
from tool_calling_lab.sandbox import SEEN_TOOLS


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "paired_clusters", lambda a, b: paired_clusters(a, b, repeats=100))
    index = {}
    monkeypatch.setattr(analysis, "historical_index", lambda _: index)
    config = tmp_path / "model.json"
    write_json(config, json.loads(Path("configs/model.json").read_text()))
    source = tmp_path / "source.json"
    write_json(source, {"files": {}})
    tasks, files = {}, {}
    for split in analysis.SPLITS:
        tasks[split] = []
        for i in range(4):
            paired = split != "test"
            entity = i // 2 if paired else i
            condition = "fault" if paired and i % 2 else "clean"
            call = dict(tool="get_stock", arguments={"product_id": f"P{entity}"})
            task = dict(id=f"{split}-{i}", group=f"{split}-g{i // 2}", family="stock", split=split,
                category="fields", max_actions=4, user=f"Read stock P{entity}", tools=SEEN_TOOLS,
                state={"stock": {f"P{entity}": {"quantity": 10 + entity}}},
                goal={"required_calls": [call], "terminal": {"type": "answer", "value": {"quantity": 10 + entity}}})
            if paired:
                task["recovery"] = dict(pair_id=f"{split}-p{entity}", condition=condition)
                if condition == "fault":
                    task["state"]["fault_plan"] = [deepcopy(call)]
            tasks[split].append(task)
        path = tmp_path / f"{split}.jsonl"
        write_jsonl(path, tasks[split])
        files[split] = dict(path=str(path), sha256=sha256(path))
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": files})
    spec = json.loads(Path("configs/prompt_campaign.json").read_text())
    spec.update(model_config=str(config), evaluation_manifest=str(manifest),
                historical_training_manifests={method: str(source) for method in analysis.METHODS},
                prompt_profiles={profile: prompt_profile_metadata(profile) for profile in analysis.PROFILES})
    spec["frozen_inputs"] = {str(path): sha256(path) for path in (config, source, manifest)}
    spec_path = tmp_path / "campaign.json"
    write_json(spec_path, spec)
    planned, models = planned_runs(spec, tmp_path)
    for model in models:
        directory = Path(model["adapter"]).parent
        adapter = Path(model["adapter"])
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture only")
        write_json(directory / "selection.json", {"train_seed": model["seed"]})
        write_json(directory / "metrics.json", dict(save_reload_verified=True, actual_input_tokens=200000,
                                                   actual_loss_tokens=9000, optimizer_steps=95))
        record = dict(run_id=training_id(model["method"], model["seed"]), kind="train", status="completed",
                      strategy=model["strategy"], seed=model["seed"], selection_seed=42, protocol="legacy",
                      config_sha256=sha256(config), manifest_sha256=sha256(source), manifest=str(source))
        write_json(directory / "run.json", record)
        index[record["run_id"]] = {"files": [dict(relative_path=str(path.relative_to(directory)),
            sha256=sha256(path), bytes=path.stat().st_size) for path in directory.rglob("*") if path.is_file()]}

    def evaluation(method="base", protocol="native", profile="standard", split="test", seed=42,
                   successes=None, exposed=True):
        run_id = (f"R5-base-{protocol}-{profile}-{split}" if method == "base" else
                  f"R5-{method}-train{seed}-{protocol}-{profile}-{split}")
        run = next(r for r in planned if r["run_id"] == run_id)
        metadata = prompt_profile_metadata(profile)
        directory = tmp_path / "runs" / run_id
        default = ((True, False, True, False) if split != "test" and profile == "standard" else (True,) * 4)
        successes = default if successes is None else successes
        trajectories = []
        for task, success in zip(tasks[split], successes):
            action = {"type": "call", **deepcopy(task["goal"]["required_calls"][0])}
            terminal = deepcopy(task["goal"]["terminal"])
            if not success:
                terminal["value"]["quantity"] = -1
            actions = [action] if exposed else []
            if success and exposed and task["state"].get("fault_plan"):
                actions.append(deepcopy(action))
            actions.append(terminal)
            turns = list(range(len(actions)))
            row = evaluate(task, actions, action_turns=turns)
            row.update(actions=actions, action_turns=turns, protocol=protocol, **metadata,
                raw_outputs=["test" for _ in turns], generated_token_ids=[[1] for _ in turns],
                token_counts=[dict(input_tokens=30 if profile == "retry_explicit" else 20, generated_tokens=1) for _ in turns])
            trajectories.append(row)
        path = directory / "trajectories.jsonl"
        write_jsonl(path, trajectories)
        metrics = {**summarize(trajectories), **metadata, "protocol": protocol,
                   "trajectories_sha256": sha256(path), "evaluator_version": evaluator_version(tasks[split]),
                   "total_input_tokens": sum(t["input_tokens"] for r in trajectories for t in r["token_counts"]),
                   "total_generated_tokens": sum(t["generated_tokens"] for r in trajectories for t in r["token_counts"])}
        write_json(directory / "metrics.json", metrics)
        record = {**run, **metadata, "status": "completed", "config": str(config), "config_sha256": sha256(config),
                  "limit_tasks": None, "manifest_sha256": sha256(manifest),
                  "campaign": dict(name=spec["campaign"], path=str(spec_path), sha256=sha256(spec_path)),
                  "output_sha256": {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}}
        if run["adapter"]:
            record["adapter_sha256"] = {name: sha256(Path(run["adapter"]) / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
        write_json(directory / "run.json", record)
        return {**record, "record": str(directory / "run.json"), "summary": deepcopy(metrics)}

    def matrix(normal_drop=False, no_fault_gain=False):
        result = []
        for run in planned:
            method = "base" if run["adapter"] is None else next(m for m in analysis.METHODS if f"R5-{m}-" in run["run_id"])
            successes = None
            if run["split"] == "test" and run["prompt_profile"] == "retry_explicit" and normal_drop:
                successes = (False,) * 4
            if run["split"] != "test" and no_fault_gain:
                successes = (True, False, True, False)
            result.append(evaluation(method, run["protocol"], run["prompt_profile"], run["split"], run["seed"], successes))
        return result
    return spec_path, evaluation, matrix


def test_no_results_remain_explicitly_missing(campaign):
    spec, _, _ = campaign
    report = analysis.prompt_comparison([], spec)
    assert report["planned_runs"] == 48 and report["completed_runs"] == 0
    assert report["planned_new_training_runs"] == 0
    assert report["success_assessment"]["supported"] is None
    assert len(report["missing_or_incomplete_runs"]) == 48
    assert all(c["mean_difference"] is None for c in report["paired_comparisons"])
    pending = dict(run_id="R5-base-legacy-standard-dev", status="running")
    assert analysis.prompt_comparison([pending], spec)["missing_or_incomplete_runs"][0]["status"] == "running"
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.prompt_comparison([pending, pending], spec)
    with pytest.raises(ValueError, match="Unknown"):
        analysis.prompt_comparison([dict(run_id="R5-unknown", status="running")], spec)


def test_complete_matrix_has_one_within_protocol_fault_primary(campaign):
    spec, _, matrix = campaign
    report = analysis.prompt_comparison(matrix(), spec)
    assert report["complete"] and report["completed_runs"] == 48
    primary = [c for c in report["paired_comparisons"] if c["primary"]]
    assert len(primary) == 1
    assert (primary[0]["method"], primary[0]["protocol"], primary[0]["condition"]) == ("base", "native", "fault")
    assert primary[0]["tasks"] == 2 and primary[0]["mean_difference"] == 1
    assert primary[0]["paired_seeds"] == [42]
    assert report["success_assessment"]["supported"] is True
    assert len(report["historical_training"]) == 6
    assert len(report["inference_costs"]) == len(report["post_tool_diagnostics"]) == 48
    assert len(report["controlled_recovery"]["runs"]) == 32
    adapter = next(c for c in report["paired_comparisons"] if c["method"] == "r3_random" and c["split"] == "test")
    assert not adapter["primary"] and adapter["paired_seeds"] == [42, 43, 44]


def test_no_fault_gain_or_normal_regression_prevents_support(campaign):
    spec, _, matrix = campaign
    report = analysis.prompt_comparison(matrix(no_fault_gain=True), spec)
    assert report["success_assessment"]["supported"] is False
    report = analysis.prompt_comparison(matrix(normal_drop=True), spec)
    assert report["success_assessment"]["primary_interval_pass"] is True
    assert report["success_assessment"]["normal_test_guardrail_pass"] is False
    assert report["success_assessment"]["supported"] is False


def test_partial_positive_primary_does_not_claim_complete_success(campaign):
    spec, evaluate_run, _ = campaign
    rows = [evaluate_run(profile=profile, split="recovery_test") for profile in analysis.PROFILES]
    report = analysis.prompt_comparison(rows, spec)
    assert next(c for c in report["paired_comparisons"] if c["primary"])["mean_difference"] == 1
    assert report["success_assessment"]["supported"] is None


def test_zero_exposure_and_token_cost_denominators_are_kept(campaign):
    spec, evaluate_run, _ = campaign
    rows = [evaluate_run(profile=profile, split="recovery_test", successes=(False,) * 4, exposed=False)
            for profile in analysis.PROFILES]
    report = analysis.prompt_comparison(rows, spec)
    for item in report["controlled_recovery"]["runs"]:
        assert item["fault_assignment_success"] == dict(numerator=0, denominator=2, rate=0)
        assert item["recovery_given_exposure"] == dict(numerator=0, denominator=0, rate=None)
    costs = {item["prompt_profile"]: item for item in report["inference_costs"]}
    assert costs["standard"]["total_input_tokens"] == 80
    assert costs["retry_explicit"]["total_input_tokens"] == 120
    assert costs["standard"]["generation_turns"] == 4


@pytest.mark.parametrize("defect", ["profile", "profile_hash", "token_total", "duplicate_task", "trajectory_hash", "historical_file"])
def test_inconsistent_evidence_is_rejected(campaign, defect):
    spec, evaluate_run, _ = campaign
    row = evaluate_run(method="r3_random", protocol="legacy", split="recovery_test")
    directory = Path(row["record"]).parent
    record = json.loads(Path(row["record"]).read_text())
    if defect == "profile":
        record["prompt_profile"] = "retry_explicit"
    elif defect == "historical_file":
        train_path = Path(record["adapter"]).parent / "selection.json"
        write_json(train_path, {"train_seed": 0})
    else:
        path = directory / "trajectories.jsonl"
        trajectories = read_jsonl(path)
        if defect == "duplicate_task":
            trajectories[0] = deepcopy(trajectories[1])
        elif defect == "profile_hash":
            trajectories[0]["prompt_profile_sha256"] = "incorrect"
        else:
            trajectories[0]["token_counts"][0]["input_tokens"] += 1
        write_jsonl(path, trajectories)
        if defect != "trajectory_hash":
            metrics = json.loads((directory / "metrics.json").read_text())
            metrics["trajectories_sha256"] = sha256(path)
            row["summary"] = deepcopy(metrics)
            write_json(directory / "metrics.json", metrics)
            record["output_sha256"] = {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}
    write_json(directory / "run.json", record)
    with pytest.raises(ValueError):
        analysis.prompt_comparison([row], spec)
