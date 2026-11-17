"""Equal-input-budget replacement controls for R3; no fresh test feedback."""
from collections import Counter
import json
import math
from pathlib import Path

from .io import read_jsonl, sha256
from .protocol import training_examples
from .selection import choose

STRATEGIES = ("random_added", "targeted_added")


def select_mixture(old, added, strategy, spec, seed):
    if strategy not in STRATEGIES:
        raise ValueError("Unknown remediation strategy")
    if {b["id"] for b in old} & {b["id"] for b in added}:
        raise ValueError("Training sources overlap")
    weights = spec["category_weights"]
    if any(b["stratum"] not in weights for b in added):
        raise ValueError("Unknown added-data category")
    if any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Category weights must be positive")
    selected_old, old_report = choose(old, "random", spec["original_input_tokens"], seed,
                                      tolerance=spec["token_budget_tolerance"])
    selected_new, new_report = choose(added, "random" if strategy == "random_added" else "error",
                                      spec["added_input_tokens"], seed, weights,
                                      spec["token_budget_tolerance"])
    selected = selected_old + selected_new
    sources = {}
    for name, source_report in (("original", old_report), ("added", new_report)):
        sources[name] = {k: v for k, v in source_report.items() if k not in {"task_ids", "groups", "families"}}
    return selected, {
        "strategy": strategy, "seed": seed, "selection_seed": seed,
        "target_input_tokens": spec["original_input_tokens"] + spec["added_input_tokens"],
        "actual_input_tokens": sum(b["input_tokens"] for b in selected),
        "loss_tokens": sum(b["loss_tokens"] for b in selected),
        "tasks": len(selected), "task_ids": [b["id"] for b in selected],
        "groups": dict(Counter(b["group"] for b in selected)),
        "families": dict(Counter(b["family"] for b in selected)),
        "strata": dict(Counter(b["stratum"] for b in selected)),
        "source_summaries": sources, "category_weights": weights,
        "weight_source": "Predeclared manual priorities informed by exposed R2 failures; no R3 test feedback",
        "tolerance": spec["token_budget_tolerance"],
    }


def _training_source(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    item = manifest["files"]["train"]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("Training source checksum mismatch")
    tasks = read_jsonl(item["path"])
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate training task IDs")
    if any(t["split"] != "train" or t["state"].get("fault_plan") for t in tasks):
        raise ValueError("Training must use clean train-only tasks")
    return tasks, {"manifest": str(Path(manifest_path).resolve()), "manifest_sha256": sha256(manifest_path),
                   "data_path": item["path"], "data_sha256": item["sha256"]}


def prepare_mixture(record, config, tokenizer):
    campaign = record.get("campaign")
    if not campaign or sha256(campaign["path"]) != campaign["sha256"]:
        raise ValueError("A frozen remediation campaign is required")
    spec = json.loads(Path(campaign["path"]).read_text())
    if spec["campaign"] != "remediation-controls-v1":
        raise ValueError("Wrong campaign for remediation training")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError("Frozen campaign input changed")
    selection = spec["mixture"]
    if (selection["original_input_tokens"] + selection["added_input_tokens"] != config["input_token_budget"]
            or selection["token_budget_tolerance"] != config["token_budget_tolerance"]):
        raise ValueError("Mixture and model token budgets differ")
    if sha256(spec["evaluation_manifest"]) != record["manifest_sha256"]:
        raise ValueError("Added-data manifest differs from the recorded source")
    pools, provenance = {}, {}
    for origin, path in (("original", spec["original_training_manifest"]),
                         ("added", spec["evaluation_manifest"])):
        tasks, provenance[origin] = _training_source(path)
        pools[origin] = []
        for task in tasks:
            examples = training_examples(task, tokenizer, config["max_length"])
            pools[origin].append({"id": task["id"], "group": task["group"], "family": task["family"],
                                  "stratum": task["category"] if origin == "added" else "original",
                                  "examples": examples, "input_tokens": sum(e["input_tokens"] for e in examples),
                                  "loss_tokens": sum(e["loss_tokens"] for e in examples)})
    selected, report = select_mixture(pools["original"], pools["added"], record["strategy"],
                                     selection, record["selection_seed"])
    report.update(train_seed=record["seed"], source_provenance=provenance)
    return [e for b in selected for e in b["examples"]], report
