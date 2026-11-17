"""Shared ordered execution; campaign-specific input/reuse checks stay local."""
from pathlib import Path
import subprocess
import sys


def run_plan(runs, spec, spec_path, root, verify_completed):
    """Execute each declared run once, stopping at the first failed check/job.

    Callers must validate their frozen campaign inputs before calling. Reuse is
    delegated to that campaign's existing verifier, never inferred from files.
    Every new job goes through the ordinary budget/GPU/source supervisor.
    """
    names = [row["run_id"] for row in runs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate campaign run IDs")
    completed = []
    for run in runs:
        directory = Path(root) / "runs" / run["run_id"]
        if directory.exists():
            verify_completed(directory, run, spec, spec_path)
            print("reuse", run["run_id"], flush=True)
            completed.append({"run_id": run["run_id"], "action": "reuse"})
            continue
        command = [sys.executable, "-m", "tool_calling_lab.cli", "run", "--config", spec["model_config"],
                   "--campaign", str(spec_path), "--hours", str(spec["max_hours_per_run"])]
        for key in ("run_id", "kind", "protocol", "split", "selection_seed", "seed", "strategy", "manifest"):
            command += ["--" + key.replace("_", "-"), str(run[key])]
        for key in ("prompt_profile", "adapter"):
            if run.get(key) is not None:
                command += ["--" + key.replace("_", "-"), str(run[key])]
        subprocess.run(command, check=True)
        completed.append({"run_id": run["run_id"], "action": "run"})
    return completed
