"""Frozen R6 selection, real-model comparison and full-denominator reporting."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from .analysis import paired_clusters
from .campaign_runner import run_plan
from .io import sha256
from .post_tool_diagnostics import summarize_post_tool_diagnostics
from .protocol import training_examples
from .remediation_analysis import _load_eval, _record, _recovery
from .reliability_attempts import ledger_attempts, resolve_attempts
from .retry_campaign import verify_completed
from .retry_selection import _choose_with_completion, _training_source, _validate_pairs
from .runtime import campaign_remaining_hours, remaining_hours

SPEC = Path("configs/reliability_campaign.json")
ARMS = ("mix_random", "mix_focused")
REFERENCES = {
    "r3_random": ("R3-random_added", "random_added"),
    "r4_retry": ("R4-retry_random", "retry_random"),
}
SEEDS = (42, 43, 44)


def validate_spec(spec):
    required = {
        spec[k]
        for k in (
            "model_config",
            "normal_training_manifest",
            "fault_training_manifest",
            "evaluation_manifest",
        )
    }
    if (
        spec["campaign"] != "reliability-mixture-v1"
        or set(spec["frozen_inputs"]) != required
        or spec["training_seeds"] != list(SEEDS)
        or spec["selection_seed"] != 42
        or spec["source_tokens"] != {"normal": 100000, "fault": 50000, "additional": 50000}
        or spec["guardrail_max_drop"] != 0.05
    ):
        raise ValueError("R6 design differs from the declared comparison")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError(f"Changed frozen R6 input: {path}")


def select_mixture(normal, fault, strategy, targets, seed, tolerance):
    if strategy not in ARMS:
        raise ValueError("Unknown R6 treatment")
    common, normal_report = _choose_with_completion(normal, targets["normal"], seed, tolerance)
    retries, fault_report = _choose_with_completion(fault, targets["fault"], seed, tolerance)
    used = {row["id"] for row in common}
    pool = [row for row in normal if row["id"] not in used]
    if strategy == "mix_focused":
        pool = [row for row in pool if row["stratum"] in {"arithmetic", "fields"}]
    extra, extra_report = _choose_with_completion(pool, targets["additional"], seed, tolerance)
    chosen = common + retries + extra
    if len({r["id"] for r in chosen}) != len(chosen):
        raise ValueError("R6 selection repeated a task")
    return chosen, {
        "strategy": strategy,
        "selection_seed": seed,
        "tasks": len(chosen),
        "actual_input_tokens": sum(r["input_tokens"] for r in chosen),
        "loss_tokens": sum(r["loss_tokens"] for r in chosen),
        "groups": dict(Counter(r["group"] for r in chosen)),
        "sources": {"normal": normal_report, "fault": fault_report, "additional": extra_report},
    }


def training_pools(spec, tokenizer, max_length):
    pools, sources = {}, {}
    for origin, key in (("normal", "normal_training_manifest"), ("fault", "fault_training_manifest")):
        tasks, sources[origin] = _training_source(spec[key])
        if origin == "fault":
            _validate_pairs(tasks)
            tasks = [t for t in tasks if t["recovery"]["condition"] == "fault"]
        elif any("recovery" in t or "fault_plan" in t["state"] for t in tasks):
            raise ValueError("Unexpected recovery task in normal pool")
        bundles = []
        for task in tasks:
            examples = training_examples(task, tokenizer, max_length)
            bundles.append(
                {
                    "id": task["id"],
                    "family": task["family"],
                    "group": task["group"],
                    "stratum": task["category"],
                    "examples": examples,
                    "input_tokens": sum(e["input_tokens"] for e in examples),
                    "loss_tokens": sum(e["loss_tokens"] for e in examples),
                }
            )
        pools[origin] = bundles
    return pools, sources


def prepare_reliability_mixture(record, config, tokenizer):
    campaign = record.get("campaign")
    if not campaign or campaign["sha256"] != sha256(campaign["path"]):
        raise ValueError("R6 requires its frozen campaign")
    spec = json.loads(Path(campaign["path"]).read_text())
    validate_spec(spec)
    if (
        campaign["name"] != spec["campaign"]
        or Path(record["manifest"]).resolve() != Path(spec["normal_training_manifest"]).resolve()
        or record["selection_seed"] != spec["selection_seed"]
        or config != json.loads(Path(spec["model_config"]).read_text())
        or sum(spec["source_tokens"].values()) != config["input_token_budget"]
    ):
        raise ValueError("Training inputs differ from R6 design")
    pools, sources = training_pools(spec, tokenizer, config["max_length"])
    chosen, report = select_mixture(
        pools["normal"],
        pools["fault"],
        record["strategy"],
        spec["source_tokens"],
        record["selection_seed"],
        config["token_budget_tolerance"],
    )
    report.update(train_seed=record["seed"], source_provenance=sources)
    return [e for task in chosen for e in task["examples"]], report


def plan(spec, root):
    jobs = []
    for method in ARMS:
        for seed in SEEDS:
            jobs.append(
                dict(
                    run_id=f"R6-{method}-train{seed}",
                    kind="train",
                    strategy=method,
                    split="train",
                    seed=seed,
                    adapter=None,
                    manifest=spec["normal_training_manifest"],
                )
            )
    for split in ("test", "recovery_test"):
        for method in (*REFERENCES, *ARMS):
            prefix, strategy = REFERENCES.get(method, (f"R6-{method}", method))
            for seed in SEEDS:
                adapter = Path(root) / "runs" / f"{prefix}-train{seed}" / "adapter"
                jobs.append(
                    dict(
                        run_id=f"R6-{method}-train{seed}-{split}",
                        kind="eval",
                        strategy=strategy,
                        split=split,
                        seed=seed,
                        adapter=str(adapter),
                        manifest=spec["evaluation_manifest"],
                    )
                )
    for job in jobs:
        job.update(protocol="legacy", selection_seed=spec["selection_seed"])
    return jobs


def check_inputs(spec, root):
    validate_spec(spec)
    for key in ("normal_training_manifest", "fault_training_manifest", "evaluation_manifest"):
        for item in json.loads(Path(spec[key]).read_text())["files"].values():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("R6 raw split differs")
    index = json.loads(
        subprocess.check_output(["git", "show", spec["historical_commit"] + ":artifacts/manifests/runs.json"])
    )
    indexed = {r["run_id"]: r for r in index["runs"]}
    for prefix, _ in REFERENCES.values():
        for seed in SEEDS:
            name = f"{prefix}-train{seed}"
            hashes = {f["relative_path"]: f["sha256"] for f in indexed[name]["files"]}
            for file in (
                "run.json",
                "metrics.json",
                "adapter/adapter_model.safetensors",
                "adapter/adapter_config.json",
            ):
                if sha256(Path(root) / "runs" / name / file) != hashes[file]:
                    raise ValueError("R6 historical reference adapter changed")


def comparison(rows, spec_path=SPEC):
    spec = json.loads(Path(spec_path).read_text())
    first = next((r for r in rows if r["run_id"].startswith("R6-")), None)
    root = Path(first["record"]).parents[2] if first else Path(".")
    resolved, superseded = resolve_attempts(plan(spec, root), rows, root)
    jobs = {j["run_id"]: j for j in resolved}
    observed = {r["run_id"]: r for r in rows if r["run_id"] in jobs}
    if observed:
        check_inputs(spec, root)
    scores, systems, training = {}, [], []
    for name, row in observed.items():
        if row["status"] != "completed":
            continue
        job = jobs[name]
        directory, record, metrics = _record(row, job, spec)
        if (
            record["campaign"]["sha256"] != sha256(spec_path)
            or record.get("adapter") != job["adapter"]
            or record["manifest_sha256"] != sha256(job["manifest"])
            or record.get("prompt_profile") != "standard"
        ):
            raise ValueError("R6 run provenance differs")
        if job["kind"] == "train":
            if (
                sha256(directory / "selection.json") != record["output_sha256"]["selection.json"]
                or not metrics["save_reload_verified"]
            ):
                raise ValueError("Training evidence differs")
            sel = json.loads((directory / "selection.json").read_text())
            if (
                metrics["actual_input_tokens"] != sel["actual_input_tokens"]
                or metrics["actual_loss_tokens"] != sel["loss_tokens"]
            ):
                raise ValueError("Training and selection token totals differ")
            training.append(
                dict(
                    run_id=name,
                    tasks=sel["tasks"],
                    source_task_counts={k: v["tasks"] for k, v in sel["sources"].items()},
                    **{
                        k: metrics[k]
                        for k in (
                            "actual_input_tokens",
                            "actual_loss_tokens",
                            "optimizer_steps",
                            "training_seconds",
                        )
                    },
                )
            )
            continue
        adapter_record = json.loads((Path(job["adapter"]).parent / "run.json").read_text())
        if (
            adapter_record["status"] != "completed"
            or adapter_record["kind"] != "train"
            or adapter_record["strategy"] != job["strategy"]
            or adapter_record["seed"] != job["seed"]
        ):
            raise ValueError("Evaluated adapter has a different training source")
        for file in ("adapter_config.json", "adapter_model.safetensors"):
            digest = sha256(Path(job["adapter"]) / file)
            if (
                record["adapter_sha256"][file] != digest
                or adapter_record["output_sha256"][f"adapter/{file}"] != digest
            ):
                raise ValueError("Evaluated adapter differs")
        trajectories, tasks = _load_eval(directory, record, metrics, row["summary"], spec)
        split = job["split"]
        recovery = None
        if split == "recovery_test":
            recovery, _ = _recovery(trajectories, tasks, metrics)
            primary = [r for r in trajectories if tasks[r["task_id"]]["recovery"]["condition"] == "fault"]
        else:
            primary = trajectories
        diagnostic = summarize_post_tool_diagnostics([tasks[row["task_id"]] for row in primary], primary)
        method = name.split("-")[1]
        scores[method, job["seed"], split] = primary
        systems.append(
            dict(
                run_id=name,
                method=method,
                seed=job["seed"],
                split=split,
                successes=sum(r["success"] for r in primary),
                denominator=len(primary),
                after_observation=diagnostic["rates"]["task_success_given_observed_inputs"],
                controlled_recovery=recovery,
                assigned_condition="fault" if split == "recovery_test" else "all",
            )
        )
    complete = len(training) + len(systems) == len(jobs)
    result = dict(
        planned_runs=len(jobs),
        completed_runs=len(training) + len(systems),
        complete=complete,
        training=training,
        systems=systems,
        assessment="incomplete",
        comparisons={},
        superseded_training_attempts=sorted(superseded),
    )
    if complete:
        result["comparisons"], result["assessment"] = assess(scores, spec["guardrail_max_drop"])
    return result


def assess(scores, guardrail_max_drop):
    comparisons = {}
    for label, left, split in (
        ("primary", "mix_random", "test"),
        ("normal_retention", "r3_random", "test"),
        ("fault_retention", "r4_retry", "recovery_test"),
    ):
        comparisons[label] = paired_clusters(
            [scores[left, s, split] for s in SEEDS], [scores["mix_focused", s, split] for s in SEEDS]
        )
    passed = (
        comparisons["primary"]["task_cluster_bootstrap_95"][0] > 0
        and min(comparisons[k]["mean_difference"] for k in ("normal_retention", "fault_retention"))
        >= -guardrail_max_drop
    )
    return comparisons, "supported" if passed else "not_supported"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    budget = json.loads(Path("configs/budget.json").read_text())
    spec = json.loads(SPEC.read_text())
    root = Path(budget["artifact_root"]).expanduser()
    check_inputs(spec, root)
    jobs = plan(spec, root)
    ledger = json.loads((root / "resource_usage.json").read_text())
    recent = ledger[spec["budget_baseline"]["run_count"]:]
    jobs, _ = resolve_attempts(jobs, ledger_attempts(recent), root)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    runs=len(jobs),
                    training=6,
                    evaluations=24,
                    available_gpu_hours=min(
                        remaining_hours(budget, ledger), campaign_remaining_hours(spec, ledger)
                    ),
                )
            )
        )
        return
    run_plan(jobs, spec, SPEC, root, verify_completed)
    from .reporting import collect

    print(json.dumps(collect(root)["reliability_comparison"]["assessment"]))
