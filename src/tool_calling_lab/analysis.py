"""Descriptive paired comparisons; training-seed SD and task intervals differ."""
from collections import defaultdict
import math
import random
import re
import statistics
from pathlib import Path

from .io import read_jsonl


def quantile(sorted_values, probability):
    x = (len(sorted_values)-1)*probability
    low, high = math.floor(x), math.ceil(x)
    return sorted_values[low] + (sorted_values[high]-sorted_values[low])*(x-low)


def paired_clusters(left, right, repeats=10000, seed=2026):
    if len(left) != len(right) or not left:
        raise ValueError("Paired training seeds required")
    pairs, seed_differences = [], []
    expected = None
    for a,b in zip(left,right):
        ma,mb = {r["task_id"]:r for r in a},{r["task_id"]:r for r in b}
        if len(ma)!=len(a) or len(mb)!=len(b) or ma.keys()!=mb.keys() or not ma:
            raise ValueError("Task coverage must match exactly")
        if expected is not None and expected != ma.keys():
            raise ValueError("Task coverage differs between seeds")
        expected = ma.keys()
        for key in ma:
            if ma[key]["group"] != mb[key]["group"]: raise ValueError("Task group differs")
        difference = {key:int(mb[key]["success"])-int(ma[key]["success"]) for key in ma}
        pairs.append((ma,difference))
        seed_differences.append(statistics.mean(difference.values()))
    groups = defaultdict(list)
    for key in sorted(expected):
        group = pairs[0][0][key]["group"]
        if any(ma[key]["group"]!=group for ma,_ in pairs): raise ValueError("Group differs between seeds")
        groups[group].append(statistics.mean(diff[key] for _,diff in pairs))
    summaries = [(sum(groups[g]),len(groups[g])) for g in sorted(groups)]
    rng = random.Random(seed)
    draws = []
    for _ in range(repeats):
        selected = rng.choices(summaries,k=len(summaries))
        draws.append(sum(s for s,n in selected)/sum(n for s,n in selected))
    draws.sort()
    return {"mean_difference":statistics.mean(seed_differences),
            "paired_seed_differences":seed_differences,
            "seed_difference_sd":statistics.stdev(seed_differences) if len(left)>1 else None,
            "task_cluster_bootstrap_95":[quantile(draws,.025),quantile(draws,.975)],
            "tasks":len(expected),"clusters":len(groups),"bootstrap_replicates":repeats,"bootstrap_seed":seed,
            "interval_scope":"Conditional on these fitted models; seed variation is reported separately; descriptive, no multiple-testing claim"}


def aggregate(rows):
    methods = defaultdict(lambda:defaultdict(list))
    raw = {}
    training = defaultdict(list)
    for row in rows:
        if row["status"] != "completed": continue
        matched = re.fullmatch(r"(E[123])-seed(\d+)(?:-(dev|test|unseen_test))?",row["run_id"])
        if matched:
            method,seed,split = matched.group(1),int(matched.group(2)),matched.group(3)
            if row["kind"]=="train": training[method].append(row)
            elif row["kind"]=="eval" and split:
                methods[method][split].append(row)
                raw[method,split,seed] = read_jsonl(Path(row["record"]).parent/"trajectories.jsonl")
        elif row["run_id"] in {"E0-dev","E0-test","E0-unseen_test"}:
            methods["E0"][row["split"]].append(row)
    summaries = {}
    for method,splits in methods.items():
        summaries[method] = {}
        for split,rs in splits.items():
            rs.sort(key=lambda r:r["seed"])
            if len({r["summary"]["tasks"] for r in rs})!=1: raise ValueError("Task counts differ")
            values=[r["summary"]["task_success_rate"] for r in rs]
            summaries[method][split]={"seeds":[r["seed"] for r in rs],
                "successes":[r["summary"]["successes"] for r in rs],"tasks_per_seed":rs[0]["summary"]["tasks"],
                "mean_success_rate":statistics.mean(values),"training_seed_sd":statistics.stdev(values) if len(values)>1 else None}
    contrasts=[]
    for a,b in [("E1","E2"),("E2","E3")]:
        for split in ["dev","test","unseen_test"]:
            seeds=sorted({s for m,sp,s in raw if m==a and sp==split}&{s for m,sp,s in raw if m==b and sp==split})
            if seeds:
                contrasts.append({"contrast":b+"-"+a,"split":split,"paired_seeds":seeds,
                                  **paired_clusters([raw[a,split,s] for s in seeds],[raw[b,split,s] for s in seeds])})
    budgets={m:{"seeds":sorted(r["seed"] for r in rs),
                "input_token_range":[min(r["summary"]["actual_input_tokens"] for r in rs),max(r["summary"]["actual_input_tokens"] for r in rs)],
                "loss_token_range":[min(r["summary"]["actual_loss_tokens"] for r in rs),max(r["summary"]["actual_loss_tokens"] for r in rs)]}
             for m,rs in training.items()}
    return {"methods":dict(summaries),"paired_comparisons":contrasts,"training_budgets":budgets}


def protocol_comparison(rows):
    """Keep the newly frozen campaign separate from the original SFT results."""
    selected = [r for r in rows if r["status"] == "completed" and r["run_id"].startswith("P1-")]
    by_id = {r["run_id"]: r for r in selected}
    raw = {name: read_jsonl(Path(row["record"]).parent / "trajectories.jsonl") for name, row in by_id.items()}
    contrasts = []
    for split in ("dev", "test"):
        for left, right in (("legacy", "explicit_json"), ("explicit_json", "native")):
            a, b = f"P1-base-{left}-{split}", f"P1-base-{right}-{split}"
            if a in raw and b in raw:
                contrasts.append({"contrast": f"base:{right}-{left}", "split": split,
                                  **paired_clusters([raw[a]], [raw[b]])})
    for left, right in (("E1", "E2"), ("E2", "E3")):
        seeds = [s for s in (42, 43, 44)
                 if f"P1-{left}-seed{s}-test" in raw and f"P1-{right}-seed{s}-test" in raw]
        if seeds:
            contrasts.append({"contrast": f"{right}-{left}", "split": "test", "paired_seeds": seeds,
                              **paired_clusters([raw[f"P1-{left}-seed{s}-test"] for s in seeds],
                                                [raw[f"P1-{right}-seed{s}-test"] for s in seeds])})
    adapted = {}
    for method in ("E1", "E2", "E3"):
        rs = [by_id[f"P1-{method}-seed{s}-test"] for s in (42, 43, 44)
              if f"P1-{method}-seed{s}-test" in by_id]
        if rs:
            values = [r["summary"]["task_success_rate"] for r in rs]
            adapted[method] = {"seeds": [r["seed"] for r in rs],
                               "successes": [r["summary"]["successes"] for r in rs],
                               "tasks_per_seed": rs[0]["summary"]["tasks"],
                               "mean_success_rate": statistics.mean(values),
                               "training_seed_sd": statistics.stdev(values) if len(values) > 1 else None}
    return {"specification": "configs/protocol_campaign.json", "manifest": "data/manifests/holdout.json",
            "completed_runs": len(selected), "planned_runs": 15,
            "base_run_ids": [r["run_id"] for r in selected if r["run_id"].startswith("P1-base-")],
            "adapted_test": adapted, "paired_comparisons": contrasts,
            "scope": "New task groups in the same synthetic domain; no new tool schemas or selection seeds. Base protocol comparison is inference-only, not an isolated training-effect estimate."}
