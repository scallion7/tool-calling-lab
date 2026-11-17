from collections import Counter
import json
from pathlib import Path
import statistics

import pytest

from tool_calling_lab import research_analysis, worker
from tool_calling_lab.analysis import paired_clusters
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl


def test_selection_seed_is_independent_of_training_seed(tmp_path, monkeypatch):
    pool = [{"id": str(i), "group": "g" + str(i % 3), "family": "f"} for i in range(10)]
    monkeypatch.setattr(worker, "load_split", lambda *_: pool)
    monkeypatch.setattr(worker, "training_examples", lambda *_: [{"input_tokens": 10, "loss_tokens": 2}])
    config = {"seed": 42, "max_length": 100, "input_token_budget": 30, "token_budget_tolerance": 0}

    def selected(training_seed, selection_seed):
        record = {"strategy": "random", "seed": training_seed, "selection_seed": selection_seed,
                  "run_dir": str(tmp_path)}
        _, report = worker.prepare_bundles(record, config, None)
        assert report["train_seed"] == training_seed
        assert report["selection_seed"] == (42 if selection_seed is None else selection_seed)
        return report["task_ids"]

    assert selected(42, None) == selected(44, 42)
    assert selected(42, 73) == selected(43, 73)
    assert selected(42, 42) != selected(42, 73)


@pytest.fixture
def run_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(research_analysis, "paired_clusters", lambda a, b: paired_clusters(a, b, repeats=100))
    tasks = [{"id": str(i), "group": "g" + str(i // 2)} for i in range(4)]
    data = tmp_path / "test.jsonl"
    write_jsonl(data, tasks)
    manifest = tmp_path / "research.json"
    write_json(manifest, {"files": {"test": {"path": str(data), "sha256": sha256(data)}}})
    pool = [{"id": "pool" + str(i), "group": "p" + str(i // 2), "family": "lookup"} for i in range(4)]
    pool_data = tmp_path / "train.jsonl"
    write_jsonl(pool_data, pool)
    pool_manifest = tmp_path / "pool.json"
    write_json(pool_manifest, {"files": {"train": {"path": str(pool_data), "sha256": sha256(pool_data)}}})
    config = tmp_path / "model.json"
    write_json(config, {"seed": 42})

    def make(method="E1", selection_seed=42, training_seed=42, successes=(True, False, True, False), protocol=None):
        if protocol:
            run_id = f"R2-base-{protocol}-test"
            adapter = None
            strategy = "random"
        else:
            run_id = f"R2-{method}-select{selection_seed}-train{training_seed}-test"
            source = tmp_path / f"{method}-select{selection_seed}-train{training_seed}"
            adapter = str(source / "adapter")
            strategy = research_analysis.METHODS[method]
            if training_seed == 42:
                chosen = {42: [0, 1], 73: [1, 2], 101: [2, 3]}[selection_seed]
                rows = [pool[i] for i in chosen]
                training = {"status": "completed", "kind": "train", "seed": 42, "strategy": strategy,
                            "config": str(config), "config_sha256": sha256(config),
                            "manifest": str(pool_manifest), "manifest_sha256": sha256(pool_manifest)}
                if selection_seed != 42:
                    training["selection_seed"] = selection_seed
                write_json(source / "run.json", training)
                write_json(source / "selection.json", {
                    "seed": selection_seed, "strategy": strategy, "tasks": 2, "task_ids": [r["id"] for r in rows],
                    "groups": dict(Counter(r["group"] for r in rows)), "families": {"lookup": 2},
                    "actual_input_tokens": 20, "loss_tokens": 4,
                })
                write_json(source / "metrics.json", {"actual_input_tokens": 20, "actual_loss_tokens": 4})
        directory = tmp_path / run_id
        trajectory = directory / "trajectories.jsonl"
        write_jsonl(trajectory, [{"task_id": task["id"], "group": task["group"], "success": success}
                                for task, success in zip(tasks, successes)])
        metrics = {"tasks": 4, "successes": sum(successes), "task_success_rate": sum(successes) / 4,
                   "trajectories_sha256": sha256(trajectory)}
        write_json(directory / "metrics.json", metrics)
        record = {"run_id": run_id, "kind": "eval", "status": "completed", "split": "test",
                  "seed": training_seed, "selection_seed": selection_seed, "strategy": strategy,
                  "protocol": protocol or "legacy", "adapter": adapter, "limit_tasks": None,
                  "config_sha256": sha256(config),
                  "manifest": str(manifest), "manifest_sha256": sha256(manifest)}
        write_json(directory / "run.json", record)
        return {**record, "record": str(directory / "run.json"), "summary": metrics}

    return make


def test_axes_are_not_pooled_and_selection_overlap_is_explicit(run_factory):
    data = []
    profiles = {
        (42, 42): (True, False, True, False),
        (73, 42): (True, True, True, False),
        (101, 42): (False, False, False, False),
        (42, 43): (True, True, True, True),
        (42, 44): (False, False, False, False),
    }
    for method in research_analysis.METHODS:
        for (selection, training), successes in profiles.items():
            if method == "E2": successes = (True,) * 4
            if method == "E3": successes = (False,) * 4
            data.append(run_factory(method, selection, training, successes))
    result = research_analysis.research_comparison(data)
    selected = result["selection_axis"]["methods"]["E1"]["test"]
    trained = result["training_axis"]["methods"]["E1"]["test"]
    assert selected["replicates"] == [42, 73, 101]
    assert selected["mean_success_rate"] == statistics.mean([.5, .75, 0])
    assert selected["selection_seed_sd"] == statistics.stdev([.5, .75, 0])
    assert trained["replicates"] == [42, 43, 44]
    assert trained["mean_success_rate"] == .5
    assert trained["training_seed_sd"] == .5
    contrast = result["selection_axis"]["paired_comparisons"][0]
    assert contrast["paired_replicate_differences"] == [.5, .25, 1.0]
    assert contrast["selection_seed_difference_sd"] == statistics.stdev([.5, .25, 1.0])
    assert "seed_difference_sd" not in contrast and "paired_seed_differences" not in contrast
    assert len(result["selection_coverage"]["sources"]) == 9
    overlap = next(r for r in result["selection_coverage"]["pairwise_jaccard"]
                   if r["left"] == {"method": "E1", "selection_seed": 42}
                   and r["right"] == {"method": "E1", "selection_seed": 73})
    assert overlap["jaccard"] == 1 / 3
    assert "task_ids" not in json.dumps(result)


def test_protocol_comparison_is_paired_and_partial_axes_are_labeled(run_factory):
    data = [run_factory(protocol="native", successes=(False,) * 4),
            run_factory(protocol="native_multi", successes=(True,) * 4), run_factory()]
    result = research_analysis.research_comparison(data)
    comparison = result["base_protocol_comparisons"][0]
    assert comparison["mean_difference"] == 1
    assert comparison["task_cluster_bootstrap_95"] == [1, 1]
    assert not result["selection_axis"]["methods"]["E1"]["test"]["complete"]
    assert result["completed_evaluation_runs"] == 3


@pytest.mark.parametrize("defect", ["checksum", "duplicate", "group", "denominator", "axis", "selection"])
def test_corrupted_or_mislabeled_evidence_is_rejected(run_factory, defect):
    row = run_factory()
    path = Path(row["record"]).parent
    if defect in {"checksum", "duplicate", "group"}:
        trajectory = path / "trajectories.jsonl"
        data = read_jsonl(trajectory)
        if defect == "group": data[0]["group"] = "wrong"
        else: data[0] = data[1]
        write_jsonl(trajectory, data)
        if defect != "checksum":
            metrics = json.loads((path / "metrics.json").read_text())
            metrics["trajectories_sha256"] = sha256(trajectory)
            write_json(path / "metrics.json", metrics)
    elif defect == "denominator":
        metrics = json.loads((path / "metrics.json").read_text())
        metrics["tasks"] = 100
        write_json(path / "metrics.json", metrics)
    elif defect == "axis":
        record = json.loads(Path(row["record"]).read_text())
        record["selection_seed"] = 73
        write_json(row["record"], record)
    else:
        selected = Path(row["adapter"]).parent / "selection.json"
        data = json.loads(selected.read_text())
        data["task_ids"][0] = data["task_ids"][1]
        write_json(selected, data)
    with pytest.raises(ValueError):
        research_analysis.research_comparison([row])
