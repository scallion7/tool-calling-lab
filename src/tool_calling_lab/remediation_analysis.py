"""R3 equal-input-budget controls and paired, controlled retry diagnostics."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess

from .analysis import paired_clusters
from .evaluation import summarize
from .io import read_jsonl, sha256

SPEC_PATH = "configs/remediation_campaign.json"
METHODS = ("original", "random_added", "targeted_added")
SEEDS = (42, 43, 44)
SPLITS = ("dev", "test", "unseen_test", "recovery_test")


def _plan(spec):
    if (spec["methods"] != list(METHODS) or spec["training_seeds"] != list(SEEDS)
            or spec["splits"] != list(SPLITS) or spec["selection_seed"] != 42
            or spec["base_protocols"] != ["legacy", "native"] or spec["adapter_protocol"] != "legacy"):
        raise ValueError("R3 specification differs from the implemented comparisons")
    planned = {}
    for protocol in spec["base_protocols"]:
        for split in SPLITS:
            planned[f"R3-base-{protocol}-{split}"] = dict(kind="eval", method="base", protocol=protocol,
                                                         seed=42, strategy="random", split=split)
    for method in METHODS:
        for seed in SEEDS:
            if method != "original":
                planned[f"R3-{method}-train{seed}"] = dict(kind="train", method=method, protocol="legacy",
                                                          seed=seed, strategy=method)
            for split in SPLITS:
                planned[f"R3-{method}-train{seed}-{split}"] = dict(
                    kind="eval", method=method, protocol="legacy", seed=seed, split=split,
                    strategy="random" if method == "original" else method)
    if (spec["planned_new_runs"] != len(planned)
            or spec["planned_new_training_runs"] != sum(r["kind"] == "train" for r in planned.values())
            or spec["planned_evaluation_runs"] != sum(r["kind"] == "eval" for r in planned.values())):
        raise ValueError("R3 planned run counts disagree with its matrix")
    return planned


def _outputs(directory, record, names):
    for name in names:
        if sha256(directory / name) != record.get("output_sha256", {}).get(name):
            raise ValueError(f"R3 recorded output checksum mismatch: {name}")


def _record(row, expected, spec):
    directory = Path(row["record"]).parent
    record = json.loads((directory / "run.json").read_text())
    for key in ("run_id", "kind", "status", "seed", "strategy", "split"):
        if row[key] != record[key]:
            raise ValueError("R3 summary disagrees with run record")
    for key in ("kind", "seed", "strategy", "protocol", "split"):
        if key in expected and record.get(key) != expected[key]:
            raise ValueError("R3 run differs from predeclared matrix")
    if record["status"] != "completed" or record.get("limit_tasks") or record.get("selection_seed") != 42:
        raise ValueError("R3 requires completed full runs at selection seed 42")
    if (sha256(record["config"]) != record["config_sha256"]
            or record["config_sha256"] != sha256(spec["model_config"])):
        raise ValueError("R3 model configuration checksum mismatch")
    campaign = record.get("campaign")
    if (not campaign or campaign["name"] != spec["campaign"]
            or sha256(campaign["path"]) != campaign["sha256"]):
        raise ValueError("R3 campaign provenance checksum mismatch")
    _outputs(directory, record, ["metrics.json"])
    metrics = json.loads((directory / "metrics.json").read_text())
    if any(key not in metrics or metrics[key] != value for key, value in row["summary"].items()):
        raise ValueError("R3 report summary disagrees with saved metrics")
    return directory, record, metrics


def _load_eval(directory, record, metrics, summary, spec):
    manifest_path = Path(record["manifest"])
    if (sha256(manifest_path) != record["manifest_sha256"]
            or record["manifest_sha256"] != sha256(spec["evaluation_manifest"])):
        raise ValueError("R3 evaluation manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    item = manifest["files"][record["split"]]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("R3 evaluation data checksum mismatch")
    tasks = read_jsonl(item["path"])
    by_id = {task["id"]: task for task in tasks}
    if len(by_id) != len(tasks) or not tasks:
        raise ValueError("R3 dataset task coverage is invalid")
    _outputs(directory, record, ["trajectories.jsonl"])
    trajectory_path = directory / "trajectories.jsonl"
    if sha256(trajectory_path) != metrics["trajectories_sha256"]:
        raise ValueError("R3 metric trajectory checksum mismatch")
    rows = read_jsonl(trajectory_path)
    if len(rows) != len(tasks) or {r["task_id"] for r in rows} != by_id.keys():
        raise ValueError("R3 trajectory task coverage mismatch")
    if any(r["group"] != by_id[r["task_id"]]["group"] or type(r["success"]) is not bool for r in rows):
        raise ValueError("R3 trajectory group or success type mismatch")
    for key, expected in {"tasks": len(rows), "successes": sum(r["success"] for r in rows),
                          "task_success_rate": sum(r["success"] for r in rows) / len(rows)}.items():
        if metrics[key] != expected or summary[key] != expected:
            raise ValueError("R3 metrics or summary denominator mismatch")
    return rows, by_id


def _rate(counts):
    return {**counts, "rate": counts["numerator"] / counts["denominator"] if counts["denominator"] else None}


def _recovery(rows, tasks, metrics):
    if any("controlled_recovery" not in row for row in rows):
        raise ValueError("R3 recovery split lacks controlled evidence")
    pairs = {}
    for row in rows:
        task = tasks[row["task_id"]]
        expected = task["recovery"]
        evidence = row["controlled_recovery"]
        if (evidence["pair_id"] != expected["pair_id"] or evidence["condition"] != expected["condition"]
                or evidence["planned"] != len(task["state"].get("fault_plan", []))):
            raise ValueError("R3 recovery assignment evidence differs from task")
        values = [evidence[key] for key in ("planned", "injected", "observed_retries")]
        if (any(type(value) is not int or value < 0 for value in values)
                or not 0 <= values[2] <= values[1] <= values[0]
                or type(evidence["recovered"]) is not bool
                or evidence["recovered"] != bool(row["success"] and values[1] and values[2] == values[1])
                or len(evidence["events"]) != values[1]):
            raise ValueError("R3 recovery exposure or recovery evidence is inconsistent")
        pair = pairs.setdefault(evidence["pair_id"], {})
        if evidence["condition"] in pair:
            raise ValueError("Duplicate R3 recovery pair condition")
        pair[evidence["condition"]] = {"task_id": evidence["pair_id"], "group": row["group"], "success": row["success"]}
    if any(set(pair) != {"clean", "fault"} or pair["clean"]["group"] != pair["fault"]["group"] for pair in pairs.values()):
        raise ValueError("R3 recovery pairs are incomplete or cross task groups")
    calculated = summarize(rows)["controlled_recovery"]
    if metrics.get("controlled_recovery") != calculated:
        raise ValueError("R3 controlled recovery metrics disagree with trajectories")
    counts = {key: _rate(calculated[key]) for key in (
        "recovery_given_exposure", "fault_assignment_success", "clean_assignment_success")}
    counts.update(tasks=calculated["tasks"], planned_faults=calculated["planned_faults"],
                  injected_faults=calculated["injected_faults"], complete_pairs=len(pairs),
                  mean_paired_success_difference=calculated["mean_paired_success_difference"])
    return counts, ([pairs[key]["clean"] for key in sorted(pairs)], [pairs[key]["fault"] for key in sorted(pairs)])


def _training(directory, method, seed, spec, historical_index):
    record = json.loads((directory / "run.json").read_text())
    strategy = "random" if method == "original" else method
    if (record["kind"] != "train" or record["status"] != "completed" or record["seed"] != seed
            or record["strategy"] != strategy or record.get("selection_seed", 42) != 42):
        raise ValueError("R3 adapter training provenance differs from its control")
    expected_id = f"E1-seed{seed}" if method == "original" else f"R3-{method}-train{seed}"
    if record["run_id"] != expected_id:
        raise ValueError("R3 adapter training run ID differs from its control")
    if record["config_sha256"] != sha256(spec["model_config"]):
        raise ValueError("R3 adapter training used a different model configuration")
    if record.get("output_sha256"):
        _outputs(directory, record, ["metrics.json", "selection.json"])
    elif method == "original":
        if not historical_index:
            committed = subprocess.check_output(["git", "show", spec["historical_checkpoint_commit"] + ":artifacts/manifests/runs.json"], text=True)
            historical_index.update({r["run_id"]: r for r in json.loads(committed)["runs"]})
        files = {item["relative_path"]: item["sha256"] for item in historical_index[record["run_id"]]["files"]}
        for name in ("run.json", "selection.json", "metrics.json"):
            if sha256(directory / name) != files[name]:
                raise ValueError("Historical original-control training evidence changed")
    else:
        raise ValueError("R3 new training is missing output checksums")
    metrics = json.loads((directory / "metrics.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    if (not metrics.get("save_reload_verified") or selection["seed"] != 42
            or selection["strategy"] != strategy
            or selection.get("train_seed", seed) != seed
            or metrics["actual_input_tokens"] != selection["actual_input_tokens"]
            or metrics["actual_loss_tokens"] != selection["loss_tokens"]):
        raise ValueError("R3 training token or selection evidence disagrees")
    config = json.loads(Path(spec["model_config"]).read_text())
    tolerance, target = config["token_budget_tolerance"], config["input_token_budget"]
    if abs(metrics["actual_input_tokens"] - target) > target * tolerance:
        raise ValueError("R3 training input tokens exceed budget tolerance")
    source_budgets = selection.get("source_summaries")
    if method != "original":
        for name, field in (("original", "original_input_tokens"), ("added", "added_input_tokens")):
            count = source_budgets[name]["actual_input_tokens"]
            if abs(count - spec["mixture"][field]) > spec["mixture"][field] * tolerance:
                raise ValueError("R3 source-specific token budget exceeds tolerance")
    return {"method": method, "training_seed": seed, "selection_seed": 42,
            "input_tokens": metrics["actual_input_tokens"], "loss_tokens": metrics["actual_loss_tokens"],
            "optimizer_steps": metrics["optimizer_steps"], "save_reload_verified": metrics["save_reload_verified"],
            "source_input_tokens": ({name: value["actual_input_tokens"] for name, value in source_budgets.items()}
                                    if source_budgets else {"original": metrics["actual_input_tokens"]}),
            "record": str(directory / "run.json"), "metrics_sha256": sha256(directory / "metrics.json"),
            "selection_sha256": sha256(directory / "selection.json")}


def _series(seed_rows, task_maps):
    if not seed_rows:
        return {"complete": False, "seeds": [], "missing_seeds": list(SEEDS), "tasks_per_seed": None,
                "successes": [], "mean_success_rate": None, "training_seed_sd": None, "by_category": {}}
    seeds = sorted(seed_rows)
    coverage = {r["task_id"]: r["group"] for r in seed_rows[seeds[0]]}
    if any({r["task_id"]: r["group"] for r in seed_rows[seed]} != coverage for seed in seeds):
        raise ValueError("R3 model comparisons have different task coverage or groups")
    counts = [sum(row["success"] for row in seed_rows[seed]) for seed in seeds]
    values = [n / len(coverage) for n in counts]
    categories = {}
    first_tasks = task_maps[seeds[0]]
    for category in sorted({task["category"] for task in first_tasks.values()}):
        ids = {key for key, task in first_tasks.items() if task["category"] == category}
        successes = [sum(row["success"] for row in seed_rows[seed] if row["task_id"] in ids) for seed in seeds]
        categories[category] = {"tasks_per_seed": len(ids), "successes": successes,
                                "mean_success_rate": statistics.mean(n / len(ids) for n in successes)}
    return {"complete": len(seeds) == len(SEEDS), "seeds": seeds, "missing_seeds": sorted(set(SEEDS) - set(seeds)),
            "tasks_per_seed": len(coverage), "successes": counts, "mean_success_rate": statistics.mean(values),
            "training_seed_sd": statistics.stdev(values) if len(values) > 1 else None, "by_category": categories}


def remediation_comparison(rows, spec_path=SPEC_PATH):
    """Read verified completed runs only; incomplete comparisons stay explicit."""
    spec = json.loads(Path(spec_path).read_text())
    planned = _plan(spec)
    records, raw, task_maps, base, recovery, pairs, training = {}, {}, {}, {}, {}, {}, {}
    observed, historical_index = {}, {}
    for row in rows:
        run_id = row["run_id"]
        if not run_id.startswith("R3-"):
            continue
        if run_id in observed:
            raise ValueError("Duplicate R3 run ID")
        if run_id not in planned:
            raise ValueError("Unknown R3 run ID")
        observed[run_id] = row["status"]
        if row["status"] != "completed":
            continue
        expected = planned[run_id]
        directory, record, metrics = _record(row, expected, spec)
        records[run_id] = record
        method, seed = expected["method"], expected["seed"]
        if record["kind"] == "train":
            training[method, seed] = _training(directory, method, seed, spec, historical_index)
            continue
        trajectories, tasks = _load_eval(directory, record, metrics, row["summary"], spec)
        if method == "base":
            if record.get("adapter"):
                raise ValueError("R3 base protocol row has an adapter")
            key = record["protocol"], record["split"]
            base[key] = {"run_id": run_id, "protocol": key[0], "split": key[1],
                         "tasks": len(trajectories), "successes": metrics["successes"],
                         "task_success_rate": metrics["task_success_rate"],
                         "by_category": _series({42: trajectories}, {42: tasks})["by_category"]}
        else:
            if not record.get("adapter"):
                raise ValueError("R3 adapted protocol row lacks an adapter")
            if set(record.get("adapter_sha256", {})) != {"adapter_config.json", "adapter_model.safetensors"}:
                raise ValueError("R3 adapter input hashes are missing")
            for name, digest in record.get("adapter_sha256", {}).items():
                if sha256(Path(record["adapter"]) / name) != digest:
                    raise ValueError("R3 adapter input checksum mismatch")
            source = _training(Path(record["adapter"]).parent, method, seed, spec, historical_index)
            if (method, seed) in training and source != training[method, seed]:
                raise ValueError("R3 reused training evidence disagrees")
            training[method, seed] = source
            key = method, seed, record["split"]
            raw[key], task_maps[key] = trajectories, tasks
        if record["split"] == "recovery_test":
            recovery[run_id], pairs[run_id] = _recovery(trajectories, tasks, metrics)
    methods = {}
    for method in METHODS:
        methods[method] = {}
        for split in SPLITS:
            methods[method][split] = _series(
                {seed: raw[method, seed, split] for seed in SEEDS if (method, seed, split) in raw},
                {seed: task_maps[method, seed, split] for seed in SEEDS if (method, seed, split) in raw})
    comparisons = []
    for left, right in (("random_added", "targeted_added"), ("original", "random_added")):
        for split in SPLITS:
            seeds = [seed for seed in SEEDS if (left, seed, split) in raw and (right, seed, split) in raw]
            result = {"contrast": right + "-" + left, "split": split,
                      "primary": (left, right, split) == ("random_added", "targeted_added", "test"),
                      "complete": len(seeds) == len(SEEDS), "paired_seeds": seeds,
                      "missing_seeds": sorted(set(SEEDS) - set(seeds))}
            if seeds:
                result.update(paired_clusters([raw[left, seed, split] for seed in seeds],
                                              [raw[right, seed, split] for seed in seeds]))
            else:
                result.update(mean_difference=None, task_cluster_bootstrap_95=None)
            comparisons.append(result)
    fault_contrasts = []
    for method in METHODS:
        names = [f"R3-{method}-train{seed}-recovery_test" for seed in SEEDS]
        present = [(seed, name) for seed, name in zip(SEEDS, names) if name in pairs]
        if present:
            fault_contrasts.append({"method": method, "contrast": "fault-clean", "primary": False,
                                   "complete": len(present) == len(SEEDS), "paired_seeds": [seed for seed, _ in present],
                                   **paired_clusters([pairs[name][0] for _, name in present],
                                                     [pairs[name][1] for _, name in present])})
    for protocol in spec["base_protocols"]:
        name = f"R3-base-{protocol}-recovery_test"
        if name in pairs:
            fault_contrasts.append({"method": "base-" + protocol, "contrast": "fault-clean", "primary": False,
                                   "complete": True, "paired_seeds": [42],
                                   **paired_clusters([pairs[name][0]], [pairs[name][1]])})
    return {"specification": str(spec_path), "manifest": spec["evaluation_manifest"],
            "planned_runs": len(planned), "completed_runs": len(records), "complete": len(records) == len(planned),
            "planned_evaluation_runs": spec["planned_evaluation_runs"],
            "completed_evaluation_runs": sum(r["kind"] == "eval" for r in records.values()),
            "planned_new_training_runs": spec["planned_new_training_runs"],
            "completed_new_training_runs": sum(r["kind"] == "train" for r in records.values()),
            "missing_or_incomplete_runs": [{"run_id": name, "status": observed.get(name, "not_started")}
                                           for name in planned if name not in records],
            "selection_seed": 42, "training_seeds": list(SEEDS), "base_protocols": list(base.values()),
            "methods": methods, "paired_comparisons": comparisons,
            "training_budgets": [training[key] for key in sorted(training)],
            "controlled_recovery": {"runs": [{"run_id": name, **value} for name, value in sorted(recovery.items())],
                                    "paired_fault_minus_clean": fault_contrasts,
                                    "denominators": {
                                        "planned_faults": "All assigned one-time error events, even if the model never reaches the targeted call.",
                                        "injected_faults": "Actually triggered error events; invalid or unrelated calls do not consume them.",
                                        "recovery_given_exposure": "Successful tasks with an observed later-turn retry / tasks with at least one injected error; zero denominator is null.",
                                        "fault_assignment_success": "Successful fault-assigned tasks / all fault-assigned tasks, including unexposed tasks.",
                                        "clean_assignment_success": "Successful clean-assigned tasks / all clean-assigned tasks.",
                                        "paired_fault_minus_clean": "Fault minus clean success on identical paired requests, grouped by task family for the bootstrap."}},
            "limitations": [
                "Fixed selection seed 42 and three training seeds; no claim of robustness over selection randomness.",
                "Target weights are predeclared heuristic priorities from exposed R2 failures, not learned adaptive selection.",
                "Added data replaces half the training input-token budget; total optimization input tokens are not increased.",
                "Input-token matching does not equate assistant loss tokens, steps, training compute or inference tokens.",
                "Task-cluster intervals are conditional on fitted models and selected subsets; no multiple-testing claim.",
                "Only test is primary; dev, unseen_test and controlled recovery are secondary descriptive checks.",
                "Controlled recovery tests a single hinted transient retry and paired clean controls, not general fault recovery.",
                "Automatic simulation, pending human review and JSON terminal contracts limit external validity."]}
