"""R5 prompt-only matrix and frozen evidence checks; no training or reruns."""
import argparse
import json
from pathlib import Path
import subprocess

from .evaluation import evaluator_version
from .io import read_jsonl, sha256
from .runtime import campaign_remaining_hours, execution_source_hashes

SPEC_PATH = Path("configs/prompt_campaign.json")
METHODS = ("r3_random", "r4_retry")
SEEDS = (42, 43, 44)
SPLITS = ("dev", "test", "recovery_test")
PROFILES = ("standard", "retry_explicit")
PRIMARY = dict(method="base", protocol="native", left="standard", right="retry_explicit",
               split="recovery_test", condition="fault", metric="task_success_rate")
SUCCESS_RULE = dict(conditional_group_interval_lower_gt=0, max_normal_test_drop_percentage_points=5)
DECODING = dict(sampling=False, max_actions=4, max_new_tokens=160, max_length=2048)


def training_id(method, seed):
    if method not in METHODS:
        raise ValueError("Unknown R5 historical model")
    return f"R3-random_added-train{seed}" if method == "r3_random" else f"R4-retry_random-train{seed}"


def planned_runs(spec, root):
    if (spec["campaign"] != "prompt-retry-v1" or spec["methods"] != ["base", *METHODS]
            or spec["training_seeds"] != list(SEEDS) or spec["profiles"] != list(PROFILES)
            or spec["splits"] != list(SPLITS) or spec["base_protocols"] != ["legacy", "native"]
            or spec["adapter_protocol"] != "legacy" or spec["selection_seed"] != 42
            or spec["primary_comparison"] != PRIMARY or spec["success_rule"] != SUCCESS_RULE
            or spec.get("decoding") != DECODING):
        raise ValueError("R5 specification differs from the declared prompt comparison")
    root = Path(root)
    models = [dict(method=method, seed=seed,
                   strategy="random_added" if method == "r3_random" else "retry_random",
                   adapter=str(root / "runs" / training_id(method, seed) / "adapter"))
              for method in METHODS for seed in SEEDS]
    runs = []
    for split in SPLITS:
        for protocol in spec["base_protocols"]:
            for profile in PROFILES:
                runs.append(dict(run_id=f"R5-base-{protocol}-{profile}-{split}", kind="eval",
                                 protocol=protocol, prompt_profile=profile, split=split,
                                 seed=42, strategy="random", adapter=None))
        for model in models:
            for profile in PROFILES:
                runs.append(dict(run_id=f"R5-{model['method']}-train{model['seed']}-legacy-{profile}-{split}",
                                 kind="eval", protocol="legacy", prompt_profile=profile, split=split,
                                 seed=model["seed"], strategy=model["strategy"], adapter=model["adapter"]))
    for row in runs:
        row.update(selection_seed=42, manifest=spec["evaluation_manifest"])
    if (spec["planned_new_runs"], spec["planned_new_training_runs"], spec["planned_evaluation_runs"]) != (48, 0, 48):
        raise ValueError("Frozen R5 matrix counts changed")
    return runs, models


def historical_index(spec):
    committed = subprocess.check_output(
        ["git", "show", spec["historical_checkpoint_commit"] + ":artifacts/manifests/runs.json"], text=True)
    return {row["run_id"]: row for row in json.loads(committed)["runs"]}


def validate_frozen_inputs(spec):
    from .protocol import prompt_profile_metadata
    required = {spec["model_config"], spec["evaluation_manifest"], *spec["historical_training_manifests"].values()}
    if set(spec["frozen_inputs"]) != required:
        raise ValueError("R5 input hashes are not fully frozen")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError(f"R5 frozen input changed: {path}")
    if spec.get("prompt_profiles") != {profile: prompt_profile_metadata(profile) for profile in PROFILES}:
        raise ValueError("R5 frozen prompt profile changed or is missing")
    config = json.loads(Path(spec["model_config"]).read_text())
    if any(config.get(key) != spec["decoding"][key] for key in ("max_actions", "max_new_tokens", "max_length")):
        raise ValueError("R5 model generation limits differ from the declared comparison")
    for path in {spec["evaluation_manifest"], *spec["historical_training_manifests"].values()}:
        for item in json.loads(Path(path).read_text())["files"].values():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("R5 frozen dataset changed")


def historical_model_evidence(spec, model, index):
    directory = Path(model["adapter"]).parent
    record = json.loads((directory / "run.json").read_text())
    source = spec["historical_training_manifests"][model["method"]]
    expected = dict(run_id=training_id(model["method"], model["seed"]), kind="train", status="completed",
                    strategy=model["strategy"], seed=model["seed"], selection_seed=42, protocol="legacy",
                    config_sha256=sha256(spec["model_config"]), manifest_sha256=sha256(source))
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("R5 historical model provenance differs")
    if Path(record["manifest"]).resolve() != Path(source).resolve():
        raise ValueError("R5 historical training manifest differs")
    items = index[record["run_id"]]["files"]
    required = {"run.json", "metrics.json", "selection.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
    if not required <= {item["relative_path"] for item in items}:
        raise ValueError("R5 historical artifact index is incomplete")
    for item in items:
        path = directory / item["relative_path"]
        if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError("R5 historical model artifact changed")
    metrics = json.loads((directory / "metrics.json").read_text())
    if not metrics.get("save_reload_verified"):
        raise ValueError("R5 historical adapter save/reload not verified")
    return dict(method=model["method"], training_seed=model["seed"], record=str(directory / "run.json"),
                source_manifest=source, input_tokens=metrics["actual_input_tokens"],
                loss_tokens=metrics["actual_loss_tokens"], optimizer_steps=metrics["optimizer_steps"],
                save_reload_verified=True)


def validate_inputs(spec, models):
    validate_frozen_inputs(spec)
    index = historical_index(spec)
    for model in models:
        historical_model_evidence(spec, model, index)


def expected_record(run, spec, spec_path=SPEC_PATH):
    from .protocol import prompt_profile_metadata
    expected = {**run, **prompt_profile_metadata(run["prompt_profile"]),
                "manifest": str(Path(run["manifest"]).resolve()), "limit_tasks": None,
                "config_sha256": sha256(spec["model_config"]), "manifest_sha256": sha256(run["manifest"]),
                "dependency_lock_sha256": sha256("uv.lock"), "budget_config_sha256": sha256("configs/budget.json"),
                "execution_source_sha256": execution_source_hashes(),
                "campaign": {"name": spec["campaign"], "path": str(Path(spec_path).resolve()), "sha256": sha256(spec_path)}}
    if run["adapter"]:
        expected["adapter_sha256"] = {name: sha256(Path(run["adapter"]) / name)
                                      for name in ("adapter_config.json", "adapter_model.safetensors")}
    return expected


def verify_completed(directory, run, spec, spec_path=SPEC_PATH):
    from .protocol import prompt_profile_metadata
    record = json.loads((directory / "run.json").read_text())
    if record["status"] != "completed" or any(record.get(k) != v for k, v in expected_record(run, spec, spec_path).items()):
        raise ValueError(f"Existing R5 run failed or inputs differ: {run['run_id']}")
    if not {"metrics.json", "trajectories.jsonl"} <= record.get("output_sha256", {}).keys():
        raise ValueError("Missing R5 output checksums")
    for relative, digest in record["output_sha256"].items():
        if sha256(directory / relative) != digest:
            raise ValueError(f"Completed R5 output changed: {relative}")
    metrics = json.loads((directory / "metrics.json").read_text())
    item = json.loads(Path(run["manifest"]).read_text())["files"][run["split"]]
    tasks, rows = read_jsonl(item["path"]), read_jsonl(directory / "trajectories.jsonl")
    metadata = prompt_profile_metadata(run["prompt_profile"])
    if (metrics["evaluator_version"] != evaluator_version(tasks)
            or any(metrics.get(k) != v for k, v in metadata.items())
            or any(any(row.get(k) != v for k, v in metadata.items()) for row in rows)
            or sha256(directory / "trajectories.jsonl") != metrics["trajectories_sha256"]
            or len(rows) != len(tasks) or len({t["id"] for t in tasks}) != len(tasks)
            or {r["task_id"] for r in rows} != {t["id"] for t in tasks}):
        raise ValueError("R5 evaluation version, profile, checksum or coverage differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_PATH.read_text())
    root = Path(json.loads(Path("configs/budget.json").read_text())["artifact_root"]).expanduser()
    entries = json.loads((root / "resource_usage.json").read_text())
    remaining = campaign_remaining_hours(spec, entries)
    runs, models = planned_runs(spec, root)
    validate_inputs(spec, models)
    if args.dry_run:
        print(json.dumps({"campaign": spec["campaign"], "planned_runs": len(runs),
                          "new_training_runs": 0, "evaluation_runs": len(runs), "adapters": len(models),
                          "systems_per_split": 16, "remaining_campaign_gpu_hours": remaining,
                          "run_order": [r["run_id"] for r in runs]}, indent=2))
        return
    from .campaign_runner import run_plan
    run_plan(runs, spec, SPEC_PATH, root, verify_completed)
    from .reporting import collect
    collect(root)
