"""R4 matrix, frozen inputs and strict reuse checks; no automatic retry."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .evaluation import evaluator_version
from .io import read_jsonl, sha256
from .runtime import campaign_remaining_hours, execution_source_hashes

SPEC_PATH = Path("configs/retry_campaign.json")
METHODS = ("r3_random", "clean_random", "retry_random")
SEEDS = (42, 43, 44)
SPLITS = ("dev", "test", "recovery_test")


def training_id(method, seed):
    return f"R3-random_added-train{seed}" if method == "r3_random" else f"R4-{method}-train{seed}"


def planned_runs(spec, root):
    if (spec["methods"] != list(METHODS) or spec["training_seeds"] != list(SEEDS)
            or spec["splits"] != list(SPLITS) or spec["selection_seed"] != 42
            or spec["base_protocols"] != ["legacy", "native"] or spec["adapter_protocol"] != "legacy"
            or spec["campaign"] != "retry-training-v1"):
        raise ValueError("R4 specification differs from the implemented comparison")
    models = [dict(method=method, seed=seed,
                   strategy="random_added" if method == "r3_random" else method,
                   adapter=str(root / "runs" / training_id(method, seed) / "adapter"))
              for method in METHODS for seed in SEEDS]
    trains = [dict(run_id=training_id(m["method"], m["seed"]), kind="train", protocol="legacy",
                   split="dev", seed=m["seed"], strategy=m["strategy"], adapter=None)
              for m in models if m["method"] != "r3_random"]

    def evaluations(split, base=True, adapted=True):
        rows = []
        if base:
            rows.extend(dict(run_id=f"R4-base-{protocol}-{split}", kind="eval", protocol=protocol,
                             split=split, seed=42, strategy="random", adapter=None)
                        for protocol in spec["base_protocols"])
        if adapted:
            rows.extend(dict(run_id=f"R4-{m['method']}-train{m['seed']}-{split}", kind="eval", protocol="legacy",
                             split=split, seed=m["seed"], strategy=m["strategy"], adapter=m["adapter"])
                        for m in models)
        return rows

    runs = evaluations("dev", adapted=False) + trains + evaluations("dev", base=False)
    for split in SPLITS[1:]:
        runs.extend(evaluations(split))
    for row in runs:
        row.update(selection_seed=42, manifest=spec["evaluation_manifest"])
    if (len(runs), len(trains), len(runs)-len(trains)) != (
            spec["planned_new_runs"], spec["planned_new_training_runs"], spec["planned_evaluation_runs"]):
        raise ValueError("Frozen R4 run matrix changed")
    return runs, models


def historical_index(spec):
    committed = subprocess.check_output(
        ["git", "show", spec["historical_checkpoint_commit"] + ":artifacts/manifests/runs.json"], text=True)
    return {row["run_id"]: row for row in json.loads(committed)["runs"]}


def validate_inputs(spec, models):
    required = {spec["model_config"], spec["original_training_manifest"], spec["evaluation_manifest"]}
    if set(spec["frozen_inputs"]) != required:
        raise ValueError("R4 campaign input hashes are not fully frozen")
    for path, digest in spec["frozen_inputs"].items():
        if sha256(path) != digest:
            raise ValueError(f"R4 frozen input changed: {path}")
    for path in (spec["original_training_manifest"], spec["evaluation_manifest"]):
        for item in json.loads(Path(path).read_text())["files"].values():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("R4 frozen dataset changed")
    index = historical_index(spec)
    for model in models:
        if model["method"] != "r3_random":
            continue
        directory = Path(model["adapter"]).parent
        record = json.loads((directory / "run.json").read_text())
        expected = dict(run_id=training_id("r3_random", model["seed"]), kind="train", status="completed",
                        strategy="random_added", seed=model["seed"], selection_seed=42,
                        config_sha256=sha256(spec["model_config"]),
                        manifest_sha256=sha256(spec["original_training_manifest"]))
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("R4 historical model provenance differs")
        for item in index[record["run_id"]]["files"]:
            path = directory / item["relative_path"]
            if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError("R4 historical model artifact changed")


def expected_record(run, spec, spec_path=SPEC_PATH):
    expected = {**run, "manifest": str(Path(run["manifest"]).resolve()), "limit_tasks": None,
                "config_sha256": sha256(spec["model_config"]), "manifest_sha256": sha256(run["manifest"]),
                "dependency_lock_sha256": sha256("uv.lock"), "budget_config_sha256": sha256("configs/budget.json"),
                "execution_source_sha256": execution_source_hashes(),
                "campaign": {"name": spec["campaign"], "path": str(Path(spec_path).resolve()), "sha256": sha256(spec_path)}}
    if run["adapter"]:
        expected["adapter_sha256"] = {name: sha256(Path(run["adapter"]) / name)
                                      for name in ("adapter_config.json", "adapter_model.safetensors")}
    return expected


def verify_completed(directory, run, spec, spec_path=SPEC_PATH):
    record = json.loads((directory / "run.json").read_text())
    if record["status"] != "completed" or any(record.get(k) != v for k, v in expected_record(run, spec, spec_path).items()):
        raise ValueError(f"Existing R4 run failed or inputs differ: {run['run_id']}")
    if not record.get("output_sha256"):
        raise ValueError("Missing R4 output checksums")
    for relative, digest in record["output_sha256"].items():
        if sha256(directory / relative) != digest:
            raise ValueError(f"Completed R4 output changed: {relative}")
    metrics = json.loads((directory / "metrics.json").read_text())
    if run["kind"] == "train":
        if not metrics.get("save_reload_verified"):
            raise ValueError("R4 adapter reload was not verified")
    else:
        item = json.loads(Path(run["manifest"]).read_text())["files"][run["split"]]
        tasks, rows = read_jsonl(item["path"]), read_jsonl(directory / "trajectories.jsonl")
        if (metrics["evaluator_version"] != evaluator_version(tasks)
                or sha256(directory / "trajectories.jsonl") != metrics["trajectories_sha256"]
                or len(rows) != len(tasks) or {r["task_id"] for r in rows} != {t["id"] for t in tasks}):
            raise ValueError("R4 evaluation version, checksum or coverage differs")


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
                          "new_training_runs": 6, "evaluation_runs": len(runs)-6,
                          "adapters": len(models), "remaining_campaign_gpu_hours": remaining,
                          "run_order": [r["run_id"] for r in runs]}, indent=2))
        return
    for run in runs:
        directory = root / "runs" / run["run_id"]
        if directory.exists():
            verify_completed(directory, run, spec)
            print("reuse", run["run_id"], flush=True)
            continue
        command = [sys.executable, "-m", "tool_calling_lab.cli", "run", "--config", spec["model_config"],
                   "--campaign", str(SPEC_PATH), "--hours", str(spec["max_hours_per_run"])]
        for key in ("run_id", "kind", "protocol", "split", "selection_seed", "seed", "strategy", "manifest"):
            command += ["--" + key.replace("_", "-"), str(run[key])]
        if run["adapter"]:
            command += ["--adapter", run["adapter"]]
        subprocess.run(command, check=True)
    from .reporting import collect
    collect(root)
