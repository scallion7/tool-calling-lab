"""Frozen E0 development errors determine static sampling weights."""
import random
from collections import Counter


def error_weights(dev_results):
    counts = Counter(r["failure"] or "correct" for r in dev_results)
    categories = {"correct", "invalid_format", "invalid_arguments", "tool_not_allowed", "not_found",
                  "missing_clarification", "wrong_tool_or_arguments", "wrong_answer", "action_limit",
                  "action_after_terminal", "unnecessary_call", "context_limit"} | set(counts)
    weights = {e: (counts[e]+1)/(len(dev_results)+len(categories)) for e in categories}
    return weights, dict(counts)


def choose(bundles, strategy, budget, seed, weights=None, tolerance=0.01):
    if strategy not in {"random", "error", "diverse"}:
        raise ValueError("unknown selection strategy")
    if budget <= 0:
        raise ValueError("budget must be positive")
    if strategy != "random" and not weights:
        raise ValueError("E0 dev weights required")
    rng = random.Random(seed)
    remaining = list(bundles)
    picked, groups = [], Counter()
    used = 0
    while remaining:
        fitting = [b for b in remaining if b["input_tokens"] <= budget-used]
        if not fitting:
            break
        if strategy == "random":
            b = rng.choice(fitting)
        else:
            strata = sorted({b["stratum"] for b in fitting})
            stratum = rng.choices(strata, weights=[weights.get(s, min(weights.values())) for s in strata], k=1)[0]
            local = [b for b in fitting if b["stratum"] == stratum]
            if strategy == "diverse":
                available_groups = sorted({b["group"] for b in local})
                group = rng.choices(available_groups, weights=[1/(1+groups[g]) for g in available_groups], k=1)[0]
                local = [b for b in local if b["group"] == group]
            b = rng.choice(local)
        remaining.remove(b)
        picked.append(b)
        used += b["input_tokens"]
        groups[b["group"]] += 1
    if not picked or (budget-used)/budget > tolerance:
        raise ValueError(f"Token budget cannot be matched: {used}/{budget}; tolerance={tolerance}")
    return picked, {"strategy": strategy, "seed": seed, "target_input_tokens": budget,
                    "actual_input_tokens": used, "loss_tokens": sum(b["loss_tokens"] for b in picked),
                    "tolerance": tolerance, "tasks": len(picked), "groups": dict(groups),
                    "families": dict(Counter(b["family"] for b in picked)),
                    "strata": dict(Counter(b.get("stratum", "unclassified") for b in picked)),
                    "task_ids": [b["id"] for b in picked]}
