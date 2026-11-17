"""R4 frozen random clean/retry controls with assigned-fault primary scoring."""
import json
from pathlib import Path

from .analysis import paired_clusters
from .io import read_jsonl, sha256
from .post_tool_diagnostics import summarize_post_tool_diagnostics
from .remediation_analysis import _load_eval, _outputs, _record, _recovery, _series
from .retry_campaign import METHODS, SEEDS, SPLITS, historical_index, planned_runs, training_id

SPEC_PATH = "configs/retry_campaign.json"
PRIMARY = dict(left="clean_random", right="retry_random", split="recovery_test",
               condition="fault", metric="task_success_rate")
SUCCESS_RULE = dict(conditional_group_interval_lower_gt=0, positive_training_seed_directions_required=3,
                    max_clean_test_drop_percentage_points=5)


def _plan(spec):
    if spec["primary_comparison"] != PRIMARY or spec["success_rule"] != SUCCESS_RULE:
        raise ValueError("R4 primary comparison or success rule changed")
    runs, _ = planned_runs(spec, Path("."))
    planned = {}
    for run in runs:
        method = ("base" if run["run_id"].startswith("R4-base-") else
                  next(method for method in METHODS if run["run_id"].startswith(f"R4-{method}-")))
        planned[run["run_id"]] = {**run, "method": method}
    return planned


def _frozen_inputs(spec):
    required = {spec["model_config"], spec["original_training_manifest"], spec["evaluation_manifest"]}
    if set(spec["frozen_inputs"]) != required:
        raise ValueError("R4 analysis requires fully frozen campaign inputs")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError("R4 frozen input checksum mismatch")


def _campaign(record, spec, spec_path):
    campaign = record.get("campaign", {})
    if (campaign.get("name") != spec["campaign"]
            or Path(campaign.get("path", "")).resolve() != Path(spec_path).resolve()
            or campaign.get("sha256") != sha256(spec_path)):
        raise ValueError("R4 record does not reference the frozen analysis campaign")


def _source_tasks(path):
    manifest = json.loads(Path(path).read_text())
    item = manifest["files"]["train"]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("R4 training data checksum mismatch")
    tasks = read_jsonl(item["path"])
    if not tasks or len({t["id"] for t in tasks}) != len(tasks) or any(t["split"] != "train" for t in tasks):
        raise ValueError("R4 training source contains invalid task coverage")
    return {t["id"]: t for t in tasks}, {
        "manifest": str(Path(path).resolve()), "manifest_sha256": sha256(path),
        "data_path": item["path"], "data_sha256": item["sha256"]}


def _training(directory, method, seed, spec, spec_path, index):
    directory = Path(directory)
    record = json.loads((directory / "run.json").read_text())
    strategy = "random_added" if method == "r3_random" else method
    expected = dict(run_id=training_id(method, seed), kind="train", status="completed", seed=seed,
                    strategy=strategy, selection_seed=42, protocol="legacy", adapter=None,
                    config_sha256=sha256(spec["model_config"]))
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("R4 adapter training provenance differs from its assigned control")
    if sha256(record["config"]) != record["config_sha256"]:
        raise ValueError("R4 training configuration checksum mismatch")
    manifest_path = spec["original_training_manifest"] if method == "r3_random" else spec["evaluation_manifest"]
    if (Path(record["manifest"]).resolve() != Path(manifest_path).resolve()
            or record["manifest_sha256"] != sha256(manifest_path)):
        raise ValueError("R4 adapter training manifest differs from its control")
    names = ["metrics.json", "selection.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"]
    _outputs(directory, record, names)
    if method == "r3_random":
        if not index:
            index.update(historical_index(spec))
        files = index[record["run_id"]]["files"]
        if not set(names + ["run.json"]).issubset({item["relative_path"] for item in files}):
            raise ValueError("R4 historical artifact index is incomplete")
        for item in files:
            path = directory / item["relative_path"]
            if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError("R4 historical training artifact changed")
    else:
        _campaign(record, spec, spec_path)
    metrics = json.loads((directory / "metrics.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    if (not metrics.get("save_reload_verified") or selection.get("seed") != 42
            or selection.get("selection_seed") != 42 or selection.get("train_seed") != seed
            or selection.get("strategy") != strategy
            or metrics["actual_input_tokens"] != selection["actual_input_tokens"]
            or metrics["actual_loss_tokens"] != selection["loss_tokens"]):
        raise ValueError("R4 selection and training metrics disagree")
    config = json.loads(Path(spec["model_config"]).read_text())
    tolerance, target = config["token_budget_tolerance"], config["input_token_budget"]
    if (type(metrics["actual_input_tokens"]) is not int or type(metrics["actual_loss_tokens"]) is not int
            or type(metrics["optimizer_steps"]) is not int or metrics["optimizer_steps"] <= 0
            or not 0 < metrics["actual_loss_tokens"] <= metrics["actual_input_tokens"]
            or abs(metrics["actual_input_tokens"] - target) > target * tolerance):
        raise ValueError("R4 training input tokens or optimization evidence is invalid")
    sources = selection["source_summaries"]
    if set(sources) != {"original", "added"}:
        raise ValueError("R4 source budget evidence is incomplete")
    if (sum(s["actual_input_tokens"] for s in sources.values()) != metrics["actual_input_tokens"]
            or sum(s["loss_tokens"] for s in sources.values()) != metrics["actual_loss_tokens"]):
        raise ValueError("R4 source budgets do not sum to training totals")
    for name, key in (("original", "original_input_tokens"), ("added", "added_input_tokens")):
        count, source_target = sources[name]["actual_input_tokens"], spec["mixture"][key]
        if abs(count - source_target) > source_target * tolerance:
            raise ValueError("R4 source-specific token budget exceeds tolerance")
    task_ids = selection["task_ids"]
    if len(task_ids) != len(set(task_ids)) or len(task_ids) != selection["tasks"]:
        raise ValueError("R4 selected task coverage is invalid")
    pair_ids, original_ids = [], []
    if method != "r3_random":
        original, original_source = _source_tasks(spec["original_training_manifest"])
        added, added_source = _source_tasks(spec["evaluation_manifest"])
        if original.keys() & added.keys():
            raise ValueError("R4 training sources overlap")
        if selection.get("source_provenance") != {"original": original_source, "added": added_source}:
            raise ValueError("R4 selected source provenance differs from frozen pools")
        if not set(task_ids) <= original.keys() | added.keys():
            raise ValueError("R4 selection includes tasks outside frozen training pools")
        original_ids = [task_id for task_id in task_ids if task_id in original]
        added_ids = [task_id for task_id in task_ids if task_id in added]
        condition = "clean" if method == "clean_random" else "fault"
        if any(added[task_id]["recovery"]["condition"] != condition for task_id in added_ids):
            raise ValueError("R4 selected trajectory condition differs from its arm")
        pair_ids = [added[task_id]["recovery"]["pair_id"] for task_id in added_ids]
        if (selection.get("selected_pair_ids") != pair_ids or len(pair_ids) != len(set(pair_ids))
                or sources["added"].get("condition") != condition
                or sources["original"]["tasks"] != len(original_ids) or sources["added"]["tasks"] != len(added_ids)):
            raise ValueError("R4 selected pair coverage evidence disagrees")
    return {"method": method, "training_seed": seed, "selection_seed": 42,
            "input_tokens": metrics["actual_input_tokens"], "loss_tokens": metrics["actual_loss_tokens"],
            "optimizer_steps": metrics["optimizer_steps"], "save_reload_verified": True,
            "tasks": len(task_ids), "source_input_tokens": {name: value["actual_input_tokens"] for name, value in sources.items()},
            "record": str(directory / "run.json"), "metrics_sha256": sha256(directory / "metrics.json"),
            "selection_sha256": sha256(directory / "selection.json")}, (original_ids, pair_ids)


def _condition(rows, tasks, condition):
    if condition == "all":
        return rows, tasks
    ids = {key for key, task in tasks.items()
           if task.get("recovery", {}).get("condition", "clean") == condition}
    return [row for row in rows if row["task_id"] in ids], {key: tasks[key] for key in ids}


def _comparison(raw, task_maps, left, right, split, condition):
    seeds = [seed for seed in SEEDS if (left, seed, split) in raw and (right, seed, split) in raw]
    result = {"contrast": right + "-" + left, "split": split, "condition": condition,
              "metric": "task_success_rate", "primary": (left, right, split, condition) == (
                  "clean_random", "retry_random", "recovery_test", "fault"),
              "complete": len(seeds) == len(SEEDS), "paired_seeds": seeds,
              "missing_seeds": sorted(set(SEEDS) - set(seeds))}
    if seeds:
        result.update(paired_clusters(
            [_condition(raw[left, seed, split], task_maps[left, seed, split], condition)[0] for seed in seeds],
            [_condition(raw[right, seed, split], task_maps[right, seed, split], condition)[0] for seed in seeds]))
    else:
        result.update(mean_difference=None, task_cluster_bootstrap_95=None)
    return result


def retry_comparison(rows, spec_path=SPEC_PATH):
    """Build R4's own report subtree; incomplete evidence never implies success."""
    spec = json.loads(Path(spec_path).read_text())
    planned = _plan(spec)
    observed, records, raw, task_maps, base, training, selections, index = {}, {}, {}, {}, {}, {}, {}, {}
    recovery, pairs, diagnostics = {}, {}, []
    checked_inputs = False

    def training_evidence(directory, method, seed):
        key = method, seed
        if key not in training:
            training[key], selections[key] = _training(directory, method, seed, spec, spec_path, index)
        elif Path(training[key]["record"]).parent.resolve() != Path(directory).resolve():
            raise ValueError("R4 evaluations point to different training directories for one model")
        return training[key]

    for row in rows:
        run_id = row["run_id"]
        if not run_id.startswith("R4-"):
            continue
        if run_id in observed:
            raise ValueError("Duplicate R4 run ID")
        if run_id not in planned:
            raise ValueError("Unknown R4 run ID")
        observed[run_id] = row["status"]
        if row["status"] != "completed":
            continue
        if not checked_inputs:
            _frozen_inputs(spec)
            checked_inputs = True
        expected = planned[run_id]
        directory, record, metrics = _record(row, expected, spec)
        _campaign(record, spec, spec_path)
        records[run_id] = record
        method, seed = expected["method"], expected["seed"]
        if record["kind"] == "train":
            training_evidence(directory, method, seed)
            continue
        trajectories, tasks = _load_eval(directory, record, metrics, row["summary"], spec)
        diagnostics.append({"run_id": run_id, "split": record["split"],
                            **summarize_post_tool_diagnostics(tasks, trajectories)})
        if method == "base":
            if record.get("adapter"):
                raise ValueError("R4 base protocol has an adapter")
            summary = _series({42: trajectories}, {42: tasks})
            condition_counts = {}
            for condition in ("clean", "fault"):
                selected, _ = _condition(trajectories, tasks, condition)
                if selected:
                    n = sum(row["success"] for row in selected)
                    condition_counts[condition] = dict(tasks=len(selected), successes=n, task_success_rate=n / len(selected))
            base[run_id] = dict(run_id=run_id, protocol=record["protocol"], split=record["split"],
                                tasks=len(trajectories), successes=metrics["successes"],
                                task_success_rate=metrics["task_success_rate"], by_category=summary["by_category"],
                                by_condition=condition_counts)
        else:
            if not record.get("adapter") or set(record.get("adapter_sha256", {})) != {
                    "adapter_config.json", "adapter_model.safetensors"}:
                raise ValueError("R4 adapted evaluation is missing adapter evidence")
            for name, digest in record["adapter_sha256"].items():
                if sha256(Path(record["adapter"]) / name) != digest:
                    raise ValueError("R4 adapter input checksum mismatch")
            training_evidence(Path(record["adapter"]).parent, method, seed)
            key = method, seed, record["split"]
            raw[key], task_maps[key] = trajectories, tasks
        if any("recovery" in task for task in tasks.values()):
            recovery[run_id], pairs[run_id] = _recovery(trajectories, tasks, metrics)

    methods = {}
    for method in METHODS:
        methods[method] = {}
        for split in SPLITS:
            seed_rows = {seed: raw[method, seed, split] for seed in SEEDS if (method, seed, split) in raw}
            maps = {seed: task_maps[method, seed, split] for seed in seed_rows}
            summary = _series(seed_rows, maps)
            summary["by_condition"] = {}
            for condition in ("clean", "fault"):
                subsets = {seed: _condition(seed_rows[seed], maps[seed], condition) for seed in seed_rows}
                summary["by_condition"][condition] = _series(
                    {seed: subset[0] for seed, subset in subsets.items() if subset[0]},
                    {seed: subset[1] for seed, subset in subsets.items() if subset[0]})
            methods[method][split] = summary
    comparisons = [_comparison(raw, task_maps, left, right, split, condition)
                   for left, right in (("clean_random", "retry_random"), ("r3_random", "clean_random"))
                   for split in SPLITS for condition in (("clean",) if split == "test" else ("all", "clean", "fault"))]
    fault_contrasts = []
    for method in (*METHODS, "base-legacy", "base-native"):
        for split in ("dev", "recovery_test"):
            names = ({42: f"R4-{method}-{split}"} if method.startswith("base-") else
                     {seed: f"R4-{method}-train{seed}-{split}" for seed in SEEDS})
            present = {seed: name for seed, name in names.items() if name in pairs}
            if present:
                fault_contrasts.append({"method": method, "split": split, "contrast": "fault-clean", "primary": False,
                                       "complete": len(present) == len(names), "paired_seeds": list(present),
                                       **paired_clusters([pairs[name][0] for name in present.values()],
                                                         [pairs[name][1] for name in present.values()])})
    coverage = []
    for seed in SEEDS:
        if ("clean_random", seed) in selections and ("retry_random", seed) in selections:
            clean_original, clean_pairs = selections["clean_random", seed]
            retry_original, retry_pairs = selections["retry_random", seed]
            if clean_original != retry_original:
                raise ValueError("R4 arms do not share the same original training subset")
            a, b = set(clean_pairs), set(retry_pairs)
            coverage.append({"training_seed": seed, "common_original_tasks": len(clean_original),
                             "clean_selected_pairs": len(a), "retry_selected_pairs": len(b),
                             "pair_intersection": len(a & b), "pair_union": len(a | b),
                             "pair_jaccard": len(a & b) / len(a | b) if a | b else None})
    complete = len(records) == len(planned)
    primary = next(c for c in comparisons if c["primary"])
    guardrail = next(c for c in comparisons if c["contrast"] == "retry_random-clean_random"
                     and c["split"] == "test" and c["condition"] == "clean")
    assessment = {"status": "incomplete", "supported": None, "complete_matrix_required": True,
                  "rule": spec["success_rule"], "primary_interval_pass": None,
                  "all_training_seeds_positive": None, "clean_test_guardrail_pass": None}
    if complete and primary["complete"] and guardrail["complete"]:
        criteria = {"primary_interval_pass": primary["task_cluster_bootstrap_95"][0] > 0,
                    "all_training_seeds_positive": all(d > 0 for d in primary["paired_seed_differences"]),
                    "clean_test_guardrail_pass": guardrail["mean_difference"] >= -.05}
        supported = all(criteria.values())
        assessment.update(criteria, supported=supported, status="supported" if supported else "not_supported")
    return {"specification": str(spec_path), "manifest": spec["evaluation_manifest"],
            "planned_runs": len(planned), "completed_runs": len(records), "complete": complete,
            "planned_new_training_runs": spec["planned_new_training_runs"],
            "completed_new_training_runs": sum(r["kind"] == "train" for r in records.values()),
            "planned_evaluation_runs": spec["planned_evaluation_runs"],
            "completed_evaluation_runs": sum(r["kind"] == "eval" for r in records.values()),
            "missing_or_incomplete_runs": [{"run_id": name, "status": observed.get(name, "not_started")}
                                           for name in planned if name not in records],
            "selection_seed": 42, "training_seeds": list(SEEDS), "base_protocols": list(base.values()),
            "methods": methods, "paired_comparisons": comparisons, "success_assessment": assessment,
            "training_budgets": [training[key] for key in sorted(training)], "training_pair_coverage": coverage,
            "post_tool_diagnostics": diagnostics,
            "controlled_recovery": {
                "runs": [{"run_id": name, **value} for name, value in sorted(recovery.items())],
                "paired_fault_minus_clean": fault_contrasts,
                "denominators": {
                    "primary": "Task success / all fault-assigned recovery_test tasks, including unexposed tasks; only retry_random minus clean_random is primary.",
                    "recovery_given_exposure": "Successful observed later-turn recovery / actually exposed tasks; zero exposure is null.",
                    "clean_assignment_success": "Successes / all clean-assigned tasks; combined clean/fault success is not a recovery rate.",
                    "paired_fault_minus_clean": "Within-model paired fault minus clean success; descriptive, not the between-training-arm primary comparison."}},
            "limitations": [
                "Synthetic automatic data remain pending actual human review.",
                "Fixed selection seed and three training seeds do not establish cross-selection robustness.",
                "Whole-task random selection uses a deterministic token-only single-task completion when needed to meet the original tolerance; final subsets are not purely uniform random.",
                "Equal input tokens do not match selected pair exposure, supervised tokens, steps or compute.",
                "Task-group intervals are conditional on fitted models and selected data; descriptive, no multiple-testing claim.",
                "A single explicitly hinted transient error on known tool schemas; held-out fault locations are not unseen tools.",
                "Post-tool diagnostics use observed model trajectories, not a causal arithmetic intervention or repaired output score."]}
