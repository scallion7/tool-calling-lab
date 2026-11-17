"""Re-score preserved model actions after a documented evaluator correction."""
import json
from pathlib import Path
import subprocess

from .evaluation import evaluate, evaluator_version, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl
from .protocol import PROTOCOL_VERSION, encode_json, parse_model_action


def validate_raw_actions(row, protocol):
    """Reject contradictions between preserved model text and executed actions."""
    if row.get("protocol", protocol) != protocol:
        raise ValueError("Trajectory protocol does not match the run")
    if "raw_outputs" not in row:
        if protocol != "legacy":
            raise ValueError("New-protocol trajectories require preserved raw outputs")
        return
    reconstructed = []
    for index, decoded in enumerate(row["raw_outputs"]):
        if not isinstance(decoded, str):
            raise ValueError("Raw model outputs must be text")
        raw = decoded.strip()
        try:
            action = parse_model_action(raw, protocol)
        except (ValueError, TypeError):
            reconstructed.append(raw if protocol == "legacy" else "PROTOCOL_ERROR")
            if index != len(row["raw_outputs"]) - 1:
                raise ValueError("Model output continues after a protocol failure")
            break
        reconstructed.append(raw if protocol == "legacy" else encode_json(action))
        if action["type"] != "call" and index != len(row["raw_outputs"]) - 1:
            raise ValueError("Model output continues after a terminal action")
    if row["actions"] and row["actions"][-1] == "CONTEXT_LIMIT":
        if reconstructed:
            # A context limit can only happen before the next generation,
            # after an actual call, never after an answer or parser failure.
            try:
                last = parse_model_action(row["raw_outputs"][-1].strip(), protocol)
            except (ValueError, TypeError) as exc:
                raise ValueError("Context limit follows a protocol failure") from exc
            if last["type"] != "call":
                raise ValueError("Context limit follows a terminal action")
        reconstructed.append("CONTEXT_LIMIT")
    if reconstructed != row["actions"]:
        raise ValueError("Raw model outputs disagree with canonical actions")
    if "token_counts" in row and len(row["token_counts"]) != len(row["raw_outputs"]):
        raise ValueError("Token-count coverage disagrees with raw outputs")
    for counts in row.get("token_counts", []):
        if (not isinstance(counts, dict) or set(counts) != {"input_tokens", "generated_tokens"}
                or any(type(value) is not int or value < 0 for value in counts.values())):
            raise ValueError("Invalid token counts")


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
    old_metrics = json.loads((run_dir/"metrics.json").read_text())
    if old_hash != old_metrics["trajectories_sha256"]:
        raise ValueError("Trajectories checksum mismatch")
    if len({r["task_id"] for r in old}) != len(old): raise ValueError("Duplicate task results")
    protocol = record.get("protocol", "legacy")
    updated = []
    for row in old:
        validate_raw_actions(row, protocol)
        task = tasks[row["task_id"]]
        result = evaluate(task, row["actions"], task["max_actions"])
        if row["actions"] and row["actions"][-1] == "CONTEXT_LIMIT": result["failure"] = "context_limit"
        # Retain generation evidence and any future metadata while replacing
        # only fields owned by the execution evaluator.
        preserved = dict(row)
        preserved.update(result)
        result = preserved
        updated.append(result)
    write_jsonl(path, updated)
    metrics = dict(old_metrics)
    metrics.update(summarize(updated))
    metrics.update(split=record["split"], limit_tasks=record["limit_tasks"],
                   evaluator_version=evaluator_version([tasks[r["task_id"]] for r in old]),
                   mean_latency_seconds=sum(r['latency_seconds'] for r in updated)/len(updated) if updated else None,
                   trajectories_sha256=sha256(path), evidence_level="exploratory_automatic_data_single_seed")
    if "protocol" in record or any("protocol" in row for row in updated):
        metrics.update(protocol=protocol, protocol_version=old_metrics.get("protocol_version", PROTOCOL_VERSION))
    if updated and all("token_counts" in row for row in updated):
        metrics.update(total_input_tokens=sum(t["input_tokens"] for row in updated for t in row["token_counts"]),
                       total_generated_tokens=sum(t["generated_tokens"] for row in updated for t in row["token_counts"]))
    write_json(run_dir/"metrics.json", metrics)
    record["evaluation_replay"] = {"git_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                   "old_trajectories_sha256": old_hash,
                                   "from_evaluator_version": old_metrics.get("evaluator_version"),
                                   "to_evaluator_version": metrics["evaluator_version"],
                                   "reason": "Re-score preserved actions with the current task evaluator; generation evidence unchanged"}
    write_json(run_dir/"run.json", record)
    return metrics
