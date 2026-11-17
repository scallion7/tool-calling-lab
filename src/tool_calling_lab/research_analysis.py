"""R2 comparisons keep selection randomness distinct from training randomness."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import statistics

from .analysis import paired_clusters
from .io import read_jsonl, sha256

METHODS = {"E1": "random", "E2": "error", "E3": "diverse"}
SELECTION_SEEDS = (42, 73, 101)
TRAINING_SEEDS = (42, 43, 44)
BASE_PROTOCOLS = ("legacy", "native", "native_multi")
EVAL_SPLITS = ("test", "unseen_test")


def _load_eval(row):
    path = Path(row["record"])
    record = json.loads(path.read_text())
    for key in ("run_id", "kind", "status", "split", "seed"):
        if row[key] != record[key]:
            raise ValueError("R2 summary disagrees with run record")
    if record["kind"] != "eval" or record["status"] != "completed" or record.get("limit_tasks"):
        raise ValueError("R2 comparisons require complete evaluation runs")
    manifest_path = Path(record["manifest"])
    if sha256(manifest_path) != record["manifest_sha256"]:
        raise ValueError("R2 manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    item = manifest["files"][record["split"]]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("R2 dataset checksum mismatch")
    tasks = read_jsonl(item["path"])
    groups = {task["id"]: task["group"] for task in tasks}
    if len(groups) != len(tasks):
        raise ValueError("Duplicate R2 dataset task IDs")
    metrics = json.loads((path.parent / "metrics.json").read_text())
    trajectory_path = path.parent / "trajectories.jsonl"
    if sha256(trajectory_path) != metrics["trajectories_sha256"]:
        raise ValueError("R2 trajectory checksum mismatch")
    trajectories = read_jsonl(trajectory_path)
    if (not trajectories or len(trajectories) != len(groups)
            or {r["task_id"] for r in trajectories} != groups.keys()):
        raise ValueError("R2 trajectory task coverage mismatch")
    if any(r["group"] != groups[r["task_id"]] or type(r["success"]) is not bool for r in trajectories):
        raise ValueError("R2 trajectory group or success type mismatch")
    successes = sum(r["success"] for r in trajectories)
    if (metrics["tasks"] != len(trajectories) or metrics["successes"] != successes
            or metrics["task_success_rate"] != successes / len(trajectories)):
        raise ValueError("R2 metrics denominator mismatch")
    summary = row["summary"]
    if any(summary[key] != metrics[key] for key in ("tasks", "successes", "task_success_rate")):
        raise ValueError("R2 report summary differs from metrics")
    return record, trajectories


def _paired(left, right, axis, replicates):
    result = paired_clusters(left, right)
    differences = result.pop("paired_seed_differences")
    spread = result.pop("seed_difference_sd")
    result.update(replicate_axis=axis, paired_replicates=list(replicates),
                  paired_replicate_differences=differences)
    result[axis + "_difference_sd"] = spread
    result["interval_scope"] = (
        "Task-cluster bootstrap conditional on these observed models and subsets; "
        "replicate spread is separate. Not a population interval over training and selection randomness."
    )
    return result


def _axis(raw, axis):
    selection_axis = axis == "selection_seed"
    seeds = SELECTION_SEEDS if selection_axis else TRAINING_SEEDS
    fixed_name = "training_seed" if selection_axis else "selection_seed"
    summaries, contrasts = {}, []
    for method in METHODS:
        summaries[method] = {}
        for split in EVAL_SPLITS:
            keys = [(method, s, 42, split) if selection_axis else (method, 42, s, split) for s in seeds]
            present = [(s, key) for s, key in zip(seeds, keys) if key in raw]
            if not present:
                continue
            reference = {r["task_id"]: r["group"] for r in raw[present[0][1]]}
            for _, key in present:
                if {r["task_id"]: r["group"] for r in raw[key]} != reference:
                    raise ValueError("R2 axis task coverage or groups differ")
            successes = [sum(r["success"] for r in raw[key]) for _, key in present]
            values = [n / len(reference) for n in successes]
            summaries[method][split] = {
                "replicate_axis": axis, "replicates": [s for s, _ in present],
                "complete": len(present) == len(seeds), "tasks_per_replicate": len(reference),
                "successes": successes, "mean_success_rate": statistics.mean(values),
                axis + "_sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    for left, right in (("E1", "E2"), ("E2", "E3")):
        for split in EVAL_SPLITS:
            pairs = [(s, (left, s, 42, split), (right, s, 42, split)) if selection_axis
                     else (s, (left, 42, s, split), (right, 42, s, split)) for s in seeds]
            present = [(s, a, b) for s, a, b in pairs if a in raw and b in raw]
            if present:
                contrasts.append({"contrast": right + "-" + left, "split": split,
                                  "complete": len(present) == len(seeds),
                                  **_paired([raw[a] for _, a, _ in present], [raw[b] for _, _, b in present],
                                            axis, [s for s, _, _ in present])})
    return {"replicate_axis": axis, "fixed_" + fixed_name: 42, "planned_replicates": list(seeds),
            "methods": summaries, "paired_comparisons": contrasts}


def _selection_source(record, method, selection_seed):
    """Read existing training evidence, including historical selection-42 runs."""
    run_dir = Path(record["adapter"]).parent
    training = json.loads((run_dir / "run.json").read_text())
    if (training["status"] != "completed" or training["kind"] != "train"
            or training["strategy"] != METHODS[method] or training["seed"] != 42):
        raise ValueError("Selection coverage requires the matching completed training run")
    config_path = Path(training["config"])
    if sha256(config_path) != training["config_sha256"]:
        raise ValueError("Training config checksum mismatch")
    config = json.loads(config_path.read_text())
    actual_seed = training.get("selection_seed")
    if actual_seed is None:
        actual_seed = config["seed"]
    selection_path = run_dir / "selection.json"
    selection = json.loads(selection_path.read_text())
    if (actual_seed != selection_seed or selection["seed"] != selection_seed
            or selection["strategy"] != METHODS[method]
            or selection.get("train_seed", 42) != 42):
        raise ValueError("Selection seed differs from its training evidence")
    manifest_path = Path(training["manifest"])
    if sha256(manifest_path) != training["manifest_sha256"]:
        raise ValueError("Training manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    item = manifest["files"]["train"]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("Training pool checksum mismatch")
    pool = read_jsonl(item["path"])
    by_id = {t["id"]: t for t in pool}
    task_ids = selection["task_ids"]
    ids = set(task_ids)
    if len(by_id) != len(pool) or len(ids) != len(task_ids) or not ids <= by_id.keys():
        raise ValueError("Selected task coverage is invalid")
    groups = Counter(by_id[t]["group"] for t in task_ids)
    families = Counter(by_id[t]["family"] for t in task_ids)
    if selection["tasks"] != len(ids) or selection["groups"] != dict(groups) or selection["families"] != dict(families):
        raise ValueError("Selection coverage counts disagree with the frozen pool")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if (metrics["actual_input_tokens"] != selection["actual_input_tokens"]
            or metrics["actual_loss_tokens"] != selection["loss_tokens"]):
        raise ValueError("Selection token counts disagree with training metrics")
    return ids, {
        "method": method, "selection_seed": selection_seed, "training_seed": 42,
        "selected_tasks": len(ids), "pool_tasks": len(pool), "task_fraction": len(ids) / len(pool),
        "covered_groups": len(groups), "pool_groups": len({t["group"] for t in pool}),
        "family_counts": dict(sorted(families.items())),
        "input_tokens": selection["actual_input_tokens"], "loss_tokens": selection["loss_tokens"],
        "selection_path": str(selection_path), "selection_sha256": sha256(selection_path),
        "training_record": str(run_dir / "run.json"), "pool_sha256": item["sha256"],
    }


def _coverage(records):
    sets, summaries, overlaps = {}, [], []
    pool_hash = None
    for (method, selection_seed, train_seed, _), record in sorted(records.items()):
        key = method, selection_seed
        if train_seed != 42 or key in sets:
            continue
        sets[key], summary = _selection_source(record, method, selection_seed)
        if pool_hash is not None and summary["pool_sha256"] != pool_hash:
            raise ValueError("Selection comparisons use different frozen training pools")
        pool_hash = summary["pool_sha256"]
        summaries.append(summary)
    for a, b in combinations(sorted(sets), 2):
        if a[0] != b[0] and a[1] != b[1]:
            continue
        intersection, union = len(sets[a] & sets[b]), len(sets[a] | sets[b])
        overlaps.append({"left": {"method": a[0], "selection_seed": a[1]},
                         "right": {"method": b[0], "selection_seed": b[1]},
                         "intersection_tasks": intersection, "union_tasks": union,
                         "jaccard": intersection / union if union else None})
    return {"sources": summaries, "pairwise_jaccard": overlaps,
            "scope": "Frozen train-pool task-set overlap, not semantic diversity or causal explanation."}


def research_comparison(rows):
    """Summarize the two predeclared axes without claiming a full factorial study."""
    records, raw, base, base_rows = {}, {}, {}, []
    seen_ids = set()
    completed_training = 0
    evaluation_manifest = None
    model_config = None
    for row in rows:
        if not row["run_id"].startswith("R2-") or row["status"] != "completed":
            continue
        if row["run_id"] in seen_ids:
            raise ValueError("Duplicate R2 run ID")
        seen_ids.add(row["run_id"])
        if row["kind"] == "train":
            match = re.fullmatch(r"R2-(E[123])-select(73|101)-train42", row["run_id"])
            record = json.loads(Path(row["record"]).read_text())
            if (not match or record["run_id"] != row["run_id"] or record["kind"] != "train"
                    or record["status"] != "completed" or record["seed"] != 42
                    or record["selection_seed"] != int(match.group(2))
                    or record["strategy"] != METHODS[match.group(1)]):
                raise ValueError("Unknown or inconsistent R2 training run")
            completed_training += 1
            continue
        record, trajectories = _load_eval(row)
        if evaluation_manifest is not None and record["manifest_sha256"] != evaluation_manifest:
            raise ValueError("R2 evaluations use different frozen manifests")
        evaluation_manifest = record["manifest_sha256"]
        if model_config is not None and record["config_sha256"] != model_config:
            raise ValueError("R2 evaluations use different model configurations")
        model_config = record["config_sha256"]
        match = re.fullmatch(r"R2-(E[123])-select(\d+)-train(\d+)-(test|unseen_test)", row["run_id"])
        if match:
            method, selected, trained, split = match.groups()
            selected, trained = int(selected), int(trained)
            if ((selected not in SELECTION_SEEDS or trained not in TRAINING_SEEDS)
                    or (selected != 42 and trained != 42)
                    or record["selection_seed"] != selected or record["seed"] != trained
                    or record["split"] != split or record["strategy"] != METHODS[method]
                    or record["protocol"] != "legacy" or not record.get("adapter")):
                raise ValueError("R2 adapter run differs from its predeclared axis")
            key = method, selected, trained, split
            records[key], raw[key] = record, trajectories
        else:
            match = re.fullmatch(r"R2-base-(legacy|native|native_multi)-(dev|test|unseen_test)", row["run_id"])
            if not match:
                raise ValueError("Unknown R2 evaluation run ID")
            protocol, split = match.groups()
            if record["protocol"] != protocol or record["split"] != split or record.get("adapter") or record["seed"] != 42:
                raise ValueError("R2 baseline run differs from its predeclared protocol")
            base[protocol, split] = trajectories
            base_rows.append({"run_id": row["run_id"], "protocol": protocol, "split": split,
                              "tasks": len(trajectories), "successes": sum(r["success"] for r in trajectories)})
    contrasts = []
    for split in ("dev", "test", "unseen_test"):
        left, right = ("native", split), ("native_multi", split)
        if left in base and right in base:
            contrasts.append({"contrast": "native_multi-native", "split": split,
                              **_paired([base[left]], [base[right]], "single_greedy_model", [42])})
    return {
        "specification": "configs/research_campaign.json", "manifest": "data/manifests/research.json",
        "completed_evaluation_runs": len(raw) + len(base), "planned_evaluation_runs": 39,
        "completed_new_training_runs": completed_training, "planned_new_training_runs": 6,
        "base_protocols": base_rows, "base_protocol_comparisons": contrasts,
        "selection_axis": _axis(raw, "selection_seed"), "training_axis": _axis(raw, "training_seed"),
        "selection_coverage": _coverage(records),
        "limitations": [
            "Two intersecting one-axis studies, not a complete selection-seed by training-seed factorial.",
            "Selection-axis estimates hold training seed 42 fixed; training-axis estimates hold selection seed 42 fixed.",
            "Three repeats per axis; no claim of population-level robustness from these finite seeds.",
            "Bootstrap intervals resample task groups conditional on these observed models and subsets.",
        ],
    }
