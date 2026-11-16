"""Re-score preserved model actions after a documented evaluator correction."""
import json
from pathlib import Path
import subprocess

from .evaluation import EVALUATOR_VERSION, evaluate, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl


def replay(run_dir):
    run_dir = Path(run_dir).expanduser()
    record = json.loads((run_dir/"run.json").read_text())
    if record["kind"] != "eval" or record["status"] != "completed":
        raise ValueError("Only completed evaluations can be replayed")
    manifest = json.loads(Path(record["manifest"]).read_text())
    item = manifest["files"][record["split"]]
    if sha256(item["path"]) != item["sha256"]: raise ValueError("Dataset checksum mismatch")
    tasks = {t["id"]: t for t in read_jsonl(item["path"])}
    path = run_dir/"trajectories.jsonl"
    old_hash = sha256(path)
    old = read_jsonl(path)
    if len({r["task_id"] for r in old}) != len(old): raise ValueError("Duplicate task results")
    updated = []
    for row in old:
        task = tasks[row["task_id"]]
        result = evaluate(task, row["actions"], task["max_actions"])
        if row["actions"] and row["actions"][-1] == "CONTEXT_LIMIT": result["failure"] = "context_limit"
        result.update(actions=row["actions"], latency_seconds=row["latency_seconds"])
        updated.append(result)
    write_jsonl(path, updated)
    metrics = summarize(updated)
    metrics.update(split=record["split"], limit_tasks=record["limit_tasks"],
                   evaluator_version=EVALUATOR_VERSION,
                   mean_latency_seconds=sum(r['latency_seconds'] for r in updated)/len(updated),
                   trajectories_sha256=sha256(path), evidence_level="exploratory_automatic_data_single_seed")
    write_json(run_dir/"metrics.json", metrics)
    record["evaluation_replay"] = {"git_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                   "old_trajectories_sha256": old_hash,
                                   "reason": "JSON numeric equality; original generated actions unchanged"}
    write_json(run_dir/"run.json", record)
    return metrics
