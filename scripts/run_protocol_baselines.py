"""Frozen protocol comparison on fresh tasks, with existing adapters as controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tool_calling_lab.evaluation import evaluator_version
from tool_calling_lab.io import read_jsonl, sha256
from tool_calling_lab.reporting import collect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dev", "test", "all"], default="all")
    args = parser.parse_args()
    spec = json.loads(Path("configs/protocol_campaign.json").read_text())
    root = Path(json.loads(Path("configs/budget.json").read_text())["artifact_root"]).expanduser()
    manifest = json.loads(Path(spec["manifest"]).read_text())
    config_hash, manifest_hash = sha256(spec["model_config"]), sha256(spec["manifest"])

    def run(run_id, protocol, split, adapter=None, seed=42):
        record_path = root / "runs" / run_id / "run.json"
        expected = dict(kind="eval", protocol=protocol, split=split, adapter=adapter, seed=seed,
                        limit_tasks=None, config_sha256=config_hash, manifest_sha256=manifest_hash,
                        protocol_sha256=sha256("src/tool_calling_lab/protocol.py"),
                        evaluator_sha256=sha256("src/tool_calling_lab/evaluation.py"))
        if adapter:
            expected["adapter_sha256"] = {name: sha256(Path(adapter) / name)
                                          for name in ("adapter_config.json", "adapter_model.safetensors")}
        item = manifest["files"][split]
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("Frozen dataset changed")
        if record_path.exists():
            old = json.loads(record_path.read_text())
            if old["status"] != "completed" or any(old.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Existing run failed or has different inputs: {run_id}")
            metrics = json.loads((record_path.parent / "metrics.json").read_text())
            if metrics["evaluator_version"] != evaluator_version(read_jsonl(item["path"])):
                raise ValueError(f"Evaluator changed: {run_id}; inspect before replaying")
            if metrics["trajectories_sha256"] != sha256(record_path.parent / "trajectories.jsonl"):
                raise ValueError(f"Trajectory changed: {run_id}")
            print("reuse", run_id, flush=True)
            return
        command = [sys.executable, "-m", "tool_calling_lab.cli", "run", "--kind", "eval",
                   "--run-id", run_id, "--protocol", protocol, "--split", split,
                   "--seed", str(seed), "--config", spec["model_config"], "--manifest", spec["manifest"],
                   "--hours", str(spec["max_hours_per_run"])]
        if adapter:
            command += ["--adapter", adapter]
        subprocess.run(command, check=True)

    for split in spec["base_splits"]:
        if args.stage not in {split, "all"}:
            continue
        for protocol in spec["base_protocols"]:
            run(f"P1-base-{protocol}-{split}", protocol, split)
        if split == spec["adapted_split"]:
            for method in spec["adapted_methods"]:
                for seed in spec["adapted_seeds"]:
                    adapter = root / "runs" / f"{method}-seed{seed}" / "adapter"
                    run(f"P1-{method}-seed{seed}-{split}", spec["adapted_protocol"], split, str(adapter), seed)
    collect(root)


if __name__ == "__main__":
    main()
