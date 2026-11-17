"""Within-model R5 prompt comparisons, preserving assignment denominators."""
import json
from pathlib import Path
import statistics

from .analysis import paired_clusters
from .evaluation import evaluator_version
from .io import sha256
from .post_tool_diagnostics import summarize_post_tool_diagnostics
from .prompt_campaign import (METHODS, PROFILES, SEEDS, SPLITS, historical_index,
                              historical_model_evidence, planned_runs, validate_frozen_inputs)
from .remediation_analysis import _load_eval, _record, _recovery

SPEC_PATH = "configs/prompt_campaign.json"
SYSTEMS = (("base", "legacy"), ("base", "native"), ("r3_random", "legacy"), ("r4_retry", "legacy"))


def _condition(rows, tasks, condition):
    if condition == "all":
        return rows
    return [row for row in rows
            if tasks[row["task_id"]].get("recovery", {}).get("condition", "clean") == condition]


def _series(seed_rows, expected_seeds):
    seeds = sorted(seed_rows)
    result = dict(complete=seeds == list(expected_seeds), seeds=seeds,
                  missing_seeds=sorted(set(expected_seeds) - set(seeds)), tasks_per_seed=None,
                  successes=[], mean_success_rate=None, training_seed_sd=None)
    if not seeds:
        return result
    first = {r["task_id"]: r["group"] for r in seed_rows[seeds[0]]}
    if not first or any({r["task_id"]: r["group"] for r in seed_rows[seed]} != first for seed in seeds):
        raise ValueError("R5 model task coverage or groups differ")
    counts = [sum(r["success"] for r in seed_rows[seed]) for seed in seeds]
    rates = [n / len(first) for n in counts]
    result.update(tasks_per_seed=len(first), successes=counts, mean_success_rate=statistics.mean(rates),
                  training_seed_sd=statistics.stdev(rates) if len(rates) > 1 else None)
    return result


def _comparison(raw, task_maps, method, protocol, split, condition):
    expected_seeds = (42,) if method == "base" else SEEDS
    seeds = [seed for seed in expected_seeds
             if all((method, protocol, profile, seed, split) in raw for profile in PROFILES)]
    result = dict(method=method, protocol=protocol, contrast="retry_explicit-standard", split=split,
                  condition=condition, metric="task_success_rate", paired_seeds=seeds,
                  missing_seeds=sorted(set(expected_seeds) - set(seeds)), complete=len(seeds) == len(expected_seeds),
                  primary=(method, protocol, split, condition) == ("base", "native", "recovery_test", "fault"))
    if seeds:
        selected = [[_condition(raw[method, protocol, profile, seed, split],
                                task_maps[method, protocol, profile, seed, split], condition)
                     for seed in seeds] for profile in PROFILES]
        result.update(paired_clusters(*selected))
    else:
        result.update(mean_difference=None, task_cluster_bootstrap_95=None)
    return result


def _profile_and_costs(record, metrics, trajectories, spec):
    metadata = spec["prompt_profiles"][record["prompt_profile"]]
    if (any(record.get(k) != v or metrics.get(k) != v for k, v in metadata.items())
            or metrics.get("protocol") != record["protocol"]
            or any(row.get("protocol") != record["protocol"]
                   or any(row.get(k) != v for k, v in metadata.items()) for row in trajectories)):
        raise ValueError("R5 run, metrics or trajectories disagree on prompt profile/protocol")
    totals = dict(total_input_tokens=0, total_generated_tokens=0)
    turns = 0
    for row in trajectories:
        counts = row["token_counts"]
        if len(counts) != len(row["raw_outputs"]) or len(counts) != len(row["generated_token_ids"]):
            raise ValueError("R5 generation cost evidence has inconsistent turn counts")
        for count, ids in zip(counts, row["generated_token_ids"]):
            if (any(type(count.get(k)) is not int or count[k] < 0 for k in ("input_tokens", "generated_tokens"))
                    or count["input_tokens"] <= 0 or count["generated_tokens"] != len(ids)
                    or count["generated_tokens"] > spec["decoding"]["max_new_tokens"]
                    or count["input_tokens"] + spec["decoding"]["max_new_tokens"] > spec["decoding"]["max_length"]):
                raise ValueError("R5 token cost evidence violates generation limits")
            totals["total_input_tokens"] += count["input_tokens"]
            totals["total_generated_tokens"] += count["generated_tokens"]
        turns += len(counts)
    if any(metrics.get(k) != value for k, value in totals.items()):
        raise ValueError("R5 aggregate token costs differ from trajectories")
    return {**totals, "generation_turns": turns, "tasks": len(trajectories),
            "mean_input_tokens_per_task": totals["total_input_tokens"] / len(trajectories),
            "scope": "All recorded model turns; includes prompt length and trajectory length changes, not isolated prompt overhead."}


def prompt_comparison(rows, spec_path=SPEC_PATH):
    """Partial evidence remains descriptive; only a complete matrix is assessed."""
    spec = json.loads(Path(spec_path).read_text())
    planned_rows, _ = planned_runs(spec, Path("."))
    planned = {row["run_id"]: row for row in planned_rows}
    observed, records, raw, task_maps, recovery, pairs, training = {}, {}, {}, {}, {}, {}, {}
    costs, diagnostics = [], []
    index = None
    checked_inputs = False
    for row in rows:
        run_id = row["run_id"]
        if not run_id.startswith("R5-"):
            continue
        if run_id in observed:
            raise ValueError("Duplicate R5 run ID")
        if run_id not in planned:
            raise ValueError("Unknown R5 run ID")
        observed[run_id] = row["status"]
        if row["status"] != "completed":
            continue
        if not checked_inputs:
            validate_frozen_inputs(spec)
            checked_inputs = True
        expected = planned[run_id]
        directory, record, metrics = _record(row, expected, spec)
        if (record.get("prompt_profile") != expected["prompt_profile"]
                or row.get("prompt_profile") != expected["prompt_profile"]
                or row.get("protocol") != expected["protocol"]
                or Path(record["campaign"]["path"]).resolve() != Path(spec_path).resolve()
                or record["campaign"]["sha256"] != sha256(spec_path)):
            raise ValueError("R5 record differs from the frozen campaign/profile")
        method = "base" if run_id.startswith("R5-base-") else next(m for m in METHODS if run_id.startswith(f"R5-{m}-"))
        seed, protocol, profile, split = record["seed"], record["protocol"], record["prompt_profile"], record["split"]
        if method == "base":
            if record.get("adapter"):
                raise ValueError("R5 original model has an adapter")
        else:
            if not record.get("adapter") or set(record.get("adapter_sha256", {})) != {"adapter_config.json", "adapter_model.safetensors"}:
                raise ValueError("R5 adapted model lacks input evidence")
            for name, digest in record["adapter_sha256"].items():
                if sha256(Path(record["adapter"]) / name) != digest:
                    raise ValueError("R5 adapter input checksum mismatch")
            key = method, seed
            if key not in training:
                if index is None:
                    index = historical_index(spec)
                training[key] = historical_model_evidence(spec, dict(method=method, seed=seed,
                    strategy=record["strategy"], adapter=record["adapter"]), index)
            elif Path(training[key]["record"]).parent.resolve() != Path(record["adapter"]).parent.resolve():
                raise ValueError("R5 prompt arms use different historical model directories")
        trajectories, tasks = _load_eval(directory, record, metrics, row["summary"], spec)
        if metrics.get("evaluator_version") != evaluator_version(list(tasks.values())):
            raise ValueError("R5 evaluator version differs")
        records[run_id] = record
        key = method, protocol, profile, seed, split
        raw[key], task_maps[key] = trajectories, tasks
        descriptor = dict(run_id=run_id, method=method, protocol=protocol, prompt_profile=profile, seed=seed, split=split)
        costs.append({**descriptor, **_profile_and_costs(record, metrics, trajectories, spec)})
        diagnostics.append({**descriptor, **summarize_post_tool_diagnostics(tasks, trajectories)})
        if split != "test":
            recovery[run_id], pairs[run_id] = _recovery(trajectories, tasks, metrics)

    systems = []
    comparisons = []
    fault_contrasts = []
    for method, protocol in SYSTEMS:
        expected_seeds = (42,) if method == "base" else SEEDS
        for profile in PROFILES:
            for split in SPLITS:
                selected = {seed: raw[method, protocol, profile, seed, split] for seed in expected_seeds
                            if (method, protocol, profile, seed, split) in raw}
                by_condition = {}
                for condition in (("clean",) if split == "test" else ("clean", "fault")):
                    subset = {seed: _condition(values, task_maps[method, protocol, profile, seed, split], condition)
                              for seed, values in selected.items()}
                    by_condition[condition] = _series(subset, expected_seeds)
                systems.append(dict(method=method, protocol=protocol, prompt_profile=profile, split=split,
                                    **_series(selected, expected_seeds), by_condition=by_condition))
                if split != "test":
                    names = {seed: (f"R5-base-{protocol}-{profile}-{split}" if method == "base" else
                                    f"R5-{method}-train{seed}-{protocol}-{profile}-{split}") for seed in expected_seeds}
                    present = {seed: name for seed, name in names.items() if name in pairs}
                    if present:
                        fault_contrasts.append(dict(method=method, protocol=protocol, prompt_profile=profile,
                            split=split, contrast="fault-clean", primary=False, complete=len(present) == len(names),
                            paired_seeds=list(present), **paired_clusters(
                                [pairs[name][0] for name in present.values()], [pairs[name][1] for name in present.values()])))
        for split in SPLITS:
            for condition in (("clean",) if split == "test" else ("all", "clean", "fault")):
                comparisons.append(_comparison(raw, task_maps, method, protocol, split, condition))
    complete = len(records) == len(planned)
    primary = next(c for c in comparisons if c["primary"])
    guardrail = next(c for c in comparisons if (c["method"], c["protocol"], c["split"]) == ("base", "native", "test"))
    assessment = dict(status="incomplete", supported=None, complete_matrix_required=True,
                      rule=spec["success_rule"], primary_interval_pass=None, normal_test_guardrail_pass=None)
    if complete:
        interval_pass = primary["task_cluster_bootstrap_95"][0] > 0
        normal_pass = guardrail["mean_difference"] >= -spec["success_rule"]["max_normal_test_drop_percentage_points"] / 100
        supported = interval_pass and normal_pass
        assessment.update(status="supported" if supported else "not_supported", supported=supported,
                          primary_interval_pass=interval_pass, normal_test_guardrail_pass=normal_pass)
    return dict(specification=str(spec_path), manifest=spec["evaluation_manifest"], planned_runs=len(planned),
                completed_runs=len(records), complete=complete, planned_new_training_runs=0, completed_new_training_runs=0,
                planned_evaluation_runs=48, completed_evaluation_runs=len(records),
                missing_or_incomplete_runs=[dict(run_id=name, status=observed.get(name, "not_started"))
                                            for name in planned if name not in records],
                systems=systems, paired_comparisons=comparisons, success_assessment=assessment,
                historical_training=[training[key] for key in sorted(training)], inference_costs=costs,
                post_tool_diagnostics=diagnostics,
                controlled_recovery=dict(runs=[dict(run_id=name, **value) for name, value in sorted(recovery.items())],
                    paired_fault_minus_clean=fault_contrasts, denominators=dict(
                        primary="Success / all fault-assigned tasks, including failures without injected exposure; base native retry_explicit-standard only.",
                        recovery_given_exposure="Successful observed later-turn recovery / actually exposed tasks; zero exposure is null.",
                        mixed="Combined clean/fault success is not a recovery rate.")),
                limitations=["Synthetic data remain pending actual human review; finite template checks do not prove semantic independence.",
                    "Base uses fixed greedy decoding, not three trained replicas; adapter effects are conditional on three historical training seeds.",
                    "Within-model, within-protocol prompt contrasts only. Secondary comparisons do not isolate a training effect or claim multiple-testing significance.",
                    "Task-group intervals condition on these fixed models and tasks; no uncertainty estimate over prompt designs.",
                    "Known read-only schemas and one explicitly hinted transient error do not establish general fault recovery.",
                    "Explicit instructions increase prompt length; actual input and generated token costs are reported separately, without an equal-compute claim."])
