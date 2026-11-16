"""Predeclared exploratory comparison. Reuse completed runs, never overwrite."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tool_calling_lab.evaluation import EVALUATOR_VERSION
from tool_calling_lab.io import sha256
from tool_calling_lab.reporting import collect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    root = Path(json.loads(Path("configs/budget.json").read_text())["artifact_root"]).expanduser()
    config_sha = sha256("configs/model.json")
    manifest_sha = sha256("data/manifests/synthetic.json")

    def run(run_id, kind, *, strategy="random", split="dev", seed=42, adapter=None):
        record_path = root/"runs"/run_id/"run.json"
        expected = dict(kind=kind, strategy=strategy, split=split, seed=seed, adapter=adapter)
        if record_path.exists():
            old = json.loads(record_path.read_text())
            if old["status"] != "completed" or any(old[k] != v for k,v in expected.items()):
                raise ValueError(f"Existing run is failed or different: {run_id}; inspect manually")
            if old["config_sha256"] != config_sha or old["manifest_sha256"] != manifest_sha:
                raise ValueError(f"Existing run uses different frozen inputs: {run_id}")
            if kind == "eval":
                metrics=json.loads((record_path.parent/"metrics.json").read_text())
                if metrics.get("evaluator_version") != EVALUATOR_VERSION:
                    raise ValueError(f"Replay required before reusing {run_id}")
            print("reuse",run_id,flush=True)
            return
        cmd = [sys.executable,"-m","tool_calling_lab.cli","run","--run-id",run_id,"--kind",kind,
               "--strategy",strategy,"--split",split,"--seed",str(seed)]
        if adapter: cmd += ["--adapter",adapter]
        if kind == "train" and strategy != "random":
            cmd += ["--dev-errors",str(root/"runs/E0-dev/trajectories.jsonl"),
                    "--pool-errors",str(root/"runs/E0-pool/trajectories.jsonl")]
        subprocess.run(cmd,check=True)

    run("E0-dev","eval")
    run("E0-pool","eval",split="train")
    for split in ["test", "unseen_test"]:
        run("E0-"+split,"eval",split=split)
    for seed in args.seeds:
        for label,strategy in [("E1","random"),("E2","error"),("E3","diverse")]:
            run_id=f"{label}-seed{seed}"
            run(run_id,"train",strategy=strategy,seed=seed)
            adapter=str(root/"runs"/run_id/"adapter")
            for split in ["dev","test","unseen_test"]:
                run(run_id+"-"+split,"eval",split=split,seed=seed,adapter=adapter)
    collect(root)


if __name__ == "__main__": main()
