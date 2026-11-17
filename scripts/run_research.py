"""Frozen R2 campaign: two random-seed slices and native multiple calls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tool_calling_lab.evaluation import evaluator_version
from tool_calling_lab.io import read_jsonl, sha256
from tool_calling_lab.runtime import campaign_remaining_hours, execution_source_hashes

SPEC_PATH = Path("configs/research_campaign.json")


def planned_runs(spec, root):
    runs = []
    for protocol in spec["base_protocols"]:
        runs.append(dict(run_id=f"R2-base-{protocol}-dev", kind="eval", protocol=protocol, split="dev",
                         selection_seed=42, seed=42, strategy="random", adapter=None,
                         manifest=spec["evaluation_manifest"]))
    models = []
    for method, strategy in spec["methods"].items():
        points = {(s, spec["reference_training_seed"]) for s in spec["selection_seeds"]}
        points |= {(spec["reference_selection_seed"], t) for t in spec["training_seeds"]}
        for selection_seed, seed in sorted(points):
            label = f"R2-{method}-select{selection_seed}-train{seed}"
            historical = selection_seed == spec["reference_selection_seed"]
            training_id = f"{method}-seed{seed}" if historical else label
            adapter = root / "runs" / training_id / "adapter"
            models.append((label, strategy, selection_seed, seed, str(adapter), historical))
            if not historical:
                runs.append(dict(run_id=label, kind="train", protocol="legacy", split="dev",
                                 selection_seed=selection_seed, seed=seed, strategy=strategy,
                                 adapter=None, manifest=spec["training_manifest"]))
    for split in (s for s in spec["base_splits"] if s != "dev"):
        for protocol in spec["base_protocols"]:
            runs.append(dict(run_id=f"R2-base-{protocol}-{split}", kind="eval", protocol=protocol, split=split,
                             selection_seed=42, seed=42, strategy="random", adapter=None,
                             manifest=spec["evaluation_manifest"]))
    for label, strategy, selection_seed, seed, adapter, _ in models:
        for split in spec["adapter_splits"]:
            runs.append(dict(run_id=f"{label}-{split}", kind="eval", protocol=spec["adapter_protocol"], split=split,
                             selection_seed=selection_seed, seed=seed, strategy=strategy,
                             adapter=adapter, manifest=spec["evaluation_manifest"]))
    return runs, models


def validate_historical_adapters(spec, root, models):
    committed = subprocess.check_output(["git", "show", spec["historical_checkpoint_commit"] + ":artifacts/manifests/runs.json"], text=True)
    index = {r["run_id"]: r for r in json.loads(committed)["runs"]}
    for _, strategy, selection_seed, seed, adapter, historical in models:
        if not historical:
            continue
        directory = Path(adapter).parent
        record = json.loads((directory / "run.json").read_text())
        expected = dict(kind="train", status="completed", strategy=strategy, seed=seed,
                        config_sha256=sha256(spec["model_config"]), manifest_sha256=sha256(spec["training_manifest"]))
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("Historical training provenance differs")
        for artifact in index[record["run_id"]]["files"]:
            if sha256(directory / artifact["relative_path"]) != artifact["sha256"]:
                raise ValueError("Historical training artifact changed")
        selection = json.loads((directory / "selection.json").read_text())
        if selection["seed"] != selection_seed:
            raise ValueError("Historical selection seed differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_PATH.read_text())
    root = Path(json.loads(Path("configs/budget.json").read_text())["artifact_root"]).expanduser()
    entries = json.loads((root / "resource_usage.json").read_text())
    remaining = campaign_remaining_hours(spec, entries)
    runs, models = planned_runs(spec, root)
    if len(runs) != spec["planned_new_runs"]:
        raise ValueError("Frozen run count differs from design")
    validate_historical_adapters(spec, root, models)
    for path in (spec["training_manifest"], spec["evaluation_manifest"]):
        manifest = json.loads(Path(path).read_text())
        for item in manifest["files"].values():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("Frozen dataset changed")
    if args.dry_run:
        print(json.dumps({"campaign": spec["campaign"], "new_runs": len(runs),
                          "new_training_runs": sum(r["kind"] == "train" for r in runs),
                          "evaluation_runs": sum(r["kind"] == "eval" for r in runs),
                          "unique_adapters": len(models), "remaining_campaign_gpu_hours": remaining,
                          "run_order": [r["run_id"] for r in runs]}, indent=2))
        return
    for run in runs:
        directory = root / "runs" / run["run_id"]
        expected = {**run, "manifest": str(Path(run["manifest"]).resolve()), "limit_tasks": None,
                    "config_sha256": sha256(spec["model_config"]), "manifest_sha256": sha256(run["manifest"]),
                    "execution_source_sha256": execution_source_hashes(),
                    "campaign": {"name": spec["campaign"], "path": str(SPEC_PATH.resolve()), "sha256": sha256(SPEC_PATH)}}
        if run["adapter"]:
            expected["adapter_sha256"] = {name: sha256(Path(run["adapter"]) / name)
                                          for name in ("adapter_config.json", "adapter_model.safetensors")}
        if directory.exists():
            record = json.loads((directory / "run.json").read_text())
            if record["status"] != "completed" or any(record.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Existing run failed or has different inputs: {run['run_id']}")
            if not record.get("output_sha256"):
                raise ValueError("Completed run is missing output checksums")
            for relative, digest in record["output_sha256"].items():
                if sha256(directory / relative) != digest:
                    raise ValueError(f"Completed output changed: {run['run_id']}/{relative}")
            metrics = json.loads((directory / "metrics.json").read_text())
            if run["kind"] == "eval":
                manifest = json.loads(Path(run["manifest"]).read_text())
                tasks = read_jsonl(manifest["files"][run["split"]]["path"])
                if metrics["evaluator_version"] != evaluator_version(tasks):
                    raise ValueError("Evaluator version changed")
                if sha256(directory / "trajectories.jsonl") != metrics["trajectories_sha256"]:
                    raise ValueError("Evaluation trajectories changed")
            elif not metrics.get("save_reload_verified"):
                raise ValueError("Training save/reload was not verified")
            print("reuse", run["run_id"], flush=True)
            continue
        command = [sys.executable, "-m", "tool_calling_lab.cli", "run", "--config", spec["model_config"],
                   "--campaign", str(SPEC_PATH), "--hours", str(spec["max_hours_per_run"])]
        for key in ("run_id", "kind", "protocol", "split", "selection_seed", "seed", "strategy", "manifest"):
            command += ["--" + key.replace("_", "-"), str(run[key])]
        if run["adapter"]:
            command += ["--adapter", run["adapter"]]
        if run["kind"] == "train" and run["strategy"] != "random":
            command += ["--dev-errors", str(root / "runs/E0-dev/trajectories.jsonl"),
                        "--pool-errors", str(root / "runs/E0-pool/trajectories.jsonl")]
        subprocess.run(command, check=True)
    from tool_calling_lab.reporting import collect
    collect(root)


if __name__ == "__main__":
    main()
