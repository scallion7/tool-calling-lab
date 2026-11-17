"""Random clean/retry controls with token-length budget completion.

Both arms use the same randomly selected R3 clean subset. Their R4 pools are
paired by business content, but a retry costs more tokens: selected pair IDs,
task counts, supervised tokens and optimization steps need not be matched.
A shared token-only completion rule may append one task after random sampling;
the completed subset is not a purely uniform random sample.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path

from .data import reference_actions
from .evaluation import evaluate
from .io import read_jsonl, sha256
from .protocol import training_examples
from .selection import choose

STRATEGIES = ("clean_random", "retry_random")
CONDITIONS = {"clean_random": "clean", "retry_random": "fault"}
COMPLETION_RULE = "single_task_nearest_input_total_v1"


def _choose_with_completion(bundles, budget, seed, tolerance):
    """Append at most one whole task if random sampling misses the tolerance.

    The random prefix uses the unchanged project sampler. Completion consults
    only input-token lengths and stable task IDs, never task labels or outputs.
    The same signed tolerance applies above and below each source target.
    """
    if any(b["input_tokens"] <= budget for b in bundles):
        selected, _ = choose(bundles, "random", budget, seed, tolerance=1)
    else:
        selected = []
    before = sum(b["input_tokens"] for b in selected)
    completion = {"rule": COMPLETION_RULE, "applied": False, "added_task_id": None,
                  "input_tokens_before_completion": before, "input_tokens_after_completion": before}
    if abs(before - budget) > budget * tolerance:
        selected_ids = {b["id"] for b in selected}
        eligible = [b for b in bundles if b["id"] not in selected_ids
                    and abs(before + b["input_tokens"] - budget) <= budget * tolerance]
        if not eligible:
            raise ValueError(f"Token budget cannot be matched by one-task completion: {before}/{budget}; tolerance={tolerance}")
        extra = min(eligible, key=lambda b: (abs(before + b["input_tokens"] - budget), b["id"]))
        selected.append(extra)
        completion.update(applied=True, added_task_id=extra["id"],
                          input_tokens_after_completion=before + extra["input_tokens"])
    if not selected:
        raise ValueError("Token budget cannot be matched by an empty training source")
    return selected, {
        "strategy": "random_with_token_completion", "seed": seed, "target_input_tokens": budget,
        "actual_input_tokens": sum(b["input_tokens"] for b in selected),
        "loss_tokens": sum(b["loss_tokens"] for b in selected), "tolerance": tolerance,
        "tasks": len(selected), "task_ids": [b["id"] for b in selected],
        "groups": dict(Counter(b["group"] for b in selected)),
        "families": dict(Counter(b["family"] for b in selected)),
        "strata": dict(Counter(b["stratum"] for b in selected)), "budget_completion": completion,
    }


def select_retry_mixture(old, added, strategy, spec, seed):
    """Select each source independently; never use errors or test feedback."""
    if strategy not in STRATEGIES:
        raise ValueError("Unknown retry training strategy")
    if type(seed) is not int:
        raise ValueError("Selection seed must be an integer")
    for key in ("original_input_tokens", "added_input_tokens"):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError("Source token budgets must be positive integers")
    tolerance = spec["token_budget_tolerance"]
    if (type(tolerance) not in (int, float) or not math.isfinite(tolerance)
            or not 0 <= tolerance < 1):
        raise ValueError("Invalid token budget tolerance")
    for pool in (old, added):
        if len({b["id"] for b in pool}) != len(pool):
            raise ValueError("Duplicate training bundle IDs")
        if any(type(b["input_tokens"]) is not int or b["input_tokens"] <= 0 for b in pool):
            raise ValueError("Bundle input tokens must be positive integers")
    if {b["id"] for b in old} & {b["id"] for b in added}:
        raise ValueError("Training sources overlap")
    if any(b.get("condition") not in (None, "clean") for b in old):
        raise ValueError("Original training bundles must be clean")
    if any(b.get("condition") not in {"clean", "fault"} or not b.get("pair_id") for b in added):
        raise ValueError("Added training bundles need a pair ID and valid condition")
    condition = CONDITIONS[strategy]
    candidates = [b for b in added if b["condition"] == condition]
    if len({b["pair_id"] for b in candidates}) != len(candidates):
        raise ValueError("Duplicate pair condition in training bundles")
    selected_old, old_report = _choose_with_completion(old, spec["original_input_tokens"], seed, tolerance)
    selected_new, new_report = _choose_with_completion(candidates, spec["added_input_tokens"], seed, tolerance)
    selected = selected_old + selected_new
    sources = {}
    for name, source_report in (("original", old_report), ("added", new_report)):
        sources[name] = {k: v for k, v in source_report.items()
                         if k not in {"task_ids", "groups", "families", "budget_completion"}}
    sources["added"].update(condition=condition, candidate_tasks=len(candidates))
    return selected, {
        "strategy": strategy, "seed": seed, "selection_seed": seed,
        "target_input_tokens": spec["original_input_tokens"] + spec["added_input_tokens"],
        "actual_input_tokens": sum(b["input_tokens"] for b in selected),
        "loss_tokens": sum(b["loss_tokens"] for b in selected),
        "tasks": len(selected), "task_ids": [b["id"] for b in selected],
        "selected_pair_ids": [b["pair_id"] for b in selected_new],
        "groups": dict(Counter(b["group"] for b in selected)),
        "families": dict(Counter(b["family"] for b in selected)),
        "strata": dict(Counter(b["stratum"] for b in selected)),
        "source_summaries": sources, "tolerance": tolerance,
        "budget_completion": {"original": old_report["budget_completion"], "added": new_report["budget_completion"]},
        "selection_rule": "Random whole tasks among remaining candidates that fit each source target. "
                          "If the result is outside the declared tolerance, append one remaining task "
                          "whose total input length is closest to the target within the same +/- tolerance, "
                          "breaking ties by task ID. This identical token-only rule applies to both sources "
                          "and both arms; completed subsets are not purely uniform random samples.",
        "interpretation": "The two R4 candidate conditions share paired business content. Equal input "
                          "budgets do not imply equal selected pairs, unique content exposure, loss tokens "
                          "or optimizer steps; this is a trajectory-training configuration comparison.",
    }


def _training_source(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    item = manifest["files"]["train"]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("Training source checksum mismatch")
    tasks = read_jsonl(item["path"])
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Empty or duplicate training task IDs")
    if any(t["split"] != "train" for t in tasks):
        raise ValueError("Training source contains a non-train task")
    return tasks, {"manifest": str(Path(manifest_path).resolve()), "manifest_sha256": sha256(manifest_path),
                   "data_path": item["path"], "data_sha256": item["sha256"]}


def _validate_pairs(tasks):
    pairs = defaultdict(dict)
    for task in tasks:
        metadata = task.get("recovery", {})
        if (set(metadata) != {"pair_id", "condition"} or not isinstance(metadata.get("pair_id"), str)
                or not metadata["pair_id"] or metadata.get("condition") not in {"clean", "fault"}):
            raise ValueError("Invalid training recovery pair metadata")
        pair_id, condition = metadata["pair_id"], metadata["condition"]
        if condition in pairs[pair_id]:
            raise ValueError("Duplicate training pair condition")
        pairs[pair_id][condition] = task
        plan = task["state"].get("fault_plan", [])
        if not isinstance(plan, list) or len(plan) != int(condition == "fault"):
            raise ValueError("Training condition and fault plan disagree")
        if condition == "fault" and plan[0] not in task["goal"]["required_calls"]:
            raise ValueError("Fault target is not a required training call")
        if not isinstance(task.get("reference_trace"), list):
            raise ValueError("Clean and fault training tasks require explicit teacher traces")
        actions = reference_actions(task)
        if len(actions) > task["max_actions"]:
            raise ValueError("Teacher trace exceeds the action budget")
        result = evaluate(task, actions, task["max_actions"], action_turns=list(range(len(actions))))
        recovery = result.get("controlled_recovery", {})
        if (not result["success"] or recovery.get("injected") != int(condition == "fault")
                or recovery.get("recovered") is not (condition == "fault")):
            raise ValueError("Teacher trace must succeed with an observed retry for the fault condition")
    for pair in pairs.values():
        if set(pair) != {"clean", "fault"}:
            raise ValueError("Incomplete clean/fault training pair")
        comparable = []
        for task in pair.values():
            common = deepcopy(task)
            for key in ("id", "recovery", "reference_trace"):
                common.pop(key)
            common["state"].pop("fault_plan", None)
            comparable.append(common)
        if comparable[0] != comparable[1]:
            raise ValueError("Clean/fault training pair business content differs")


def prepare_retry_mixture(record, config, tokenizer):
    campaign = record.get("campaign")
    if not campaign or sha256(campaign["path"]) != campaign["sha256"]:
        raise ValueError("A frozen retry campaign is required")
    spec = json.loads(Path(campaign["path"]).read_text())
    if spec["campaign"] != "retry-training-v1" or campaign.get("name") != spec["campaign"]:
        raise ValueError("Wrong campaign for retry training")
    required = {spec["model_config"], spec["original_training_manifest"], spec["evaluation_manifest"]}
    if set(spec["frozen_inputs"]) != required:
        raise ValueError("Campaign inputs are not completely frozen")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError("Frozen campaign input changed")
    if config != json.loads(Path(spec["model_config"]).read_text()):
        raise ValueError("Training model configuration differs from the frozen source")
    selection = spec["mixture"]
    if (selection["original_input_tokens"] + selection["added_input_tokens"] != config["input_token_budget"]
            or selection["token_budget_tolerance"] != config["token_budget_tolerance"]):
        raise ValueError("Mixture and model token budgets differ")
    if (Path(record["manifest"]).resolve() != Path(spec["evaluation_manifest"]).resolve()
            or sha256(spec["evaluation_manifest"]) != record["manifest_sha256"]):
        raise ValueError("Added-data manifest differs from the recorded source")
    if record["strategy"] not in STRATEGIES:
        raise ValueError("Unknown retry training strategy")
    tasks_by_source, provenance = {}, {}
    for origin, path in (("original", spec["original_training_manifest"]),
                         ("added", spec["evaluation_manifest"])):
        tasks_by_source[origin], provenance[origin] = _training_source(path)
    if any(t["state"].get("fault_plan") or t.get("recovery", {}).get("condition") == "fault"
           for t in tasks_by_source["original"]):
        raise ValueError("Original training source must be clean")
    _validate_pairs(tasks_by_source["added"])
    pools = {}
    for origin, tasks in tasks_by_source.items():
        pools[origin] = []
        for task in tasks:
            examples = training_examples(task, tokenizer, config["max_length"])
            metadata = task.get("recovery", {})
            pools[origin].append({"id": task["id"], "group": task["group"], "family": task["family"],
                                  "stratum": task["category"] if origin == "added" else "original",
                                  "pair_id": metadata.get("pair_id"), "condition": metadata.get("condition"),
                                  "examples": examples, "input_tokens": sum(e["input_tokens"] for e in examples),
                                  "loss_tokens": sum(e["loss_tokens"] for e in examples)})
    selected, report = select_retry_mixture(pools["original"], pools["added"], record["strategy"],
                                           selection, record["selection_seed"])
    report.update(train_seed=record["seed"], source_provenance=provenance)
    return [e for b in selected for e in b["examples"]], report
