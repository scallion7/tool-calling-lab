"""Re-score preserved model actions after a documented evaluator correction."""
import json
from pathlib import Path
import subprocess

from .evaluation import evaluate, evaluator_version, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl
from .protocol import (PROTOCOL_VERSION, MULTI_PROTOCOL_VERSION, encode_json, rejected_batch,
                       parse_model_actions, apply_generation_failure, prompt_profile_metadata)


def validate_prompt_profile(row, prompt_profile="standard", require_metadata=False):
    """Bind new prompt evidence while retaining untouched historical records."""
    expected = prompt_profile_metadata(prompt_profile)
    if row.get("prompt_profile", "standard") != prompt_profile:
        raise ValueError("Prompt profile does not match the run")
    for key, value in expected.items():
        if (require_metadata or key in row) and row.get(key) != value:
            raise ValueError(f"Prompt-profile evidence disagrees with instructions: {key}")


def validate_raw_actions(row, protocol, max_actions=4, *, tools_by_turn=None, answer_field=None):
    """Reject contradictions between preserved model text and executed actions."""
    if row.get("protocol", protocol) != protocol:
        raise ValueError("Trajectory protocol does not match the run")
    if "raw_outputs" not in row:
        if protocol != "legacy":
            raise ValueError("New-protocol trajectories require preserved raw outputs")
        return
    if len(row["raw_outputs"]) > max_actions:
        raise ValueError("Model output exceeds the generation-turn budget")
    reconstructed, reconstructed_turns = [], []
    can_continue = True
    for index, decoded in enumerate(row["raw_outputs"]):
        if not can_continue or len(reconstructed) >= max_actions:
            raise ValueError("Model output continues after termination or action budget")
        if not isinstance(decoded, str):
            raise ValueError("Raw model outputs must be text")
        raw = decoded.strip()
        try:
            batch = parse_model_actions(raw, protocol, answer_field=answer_field)
        except (ValueError, TypeError):
            reconstructed.append(raw if protocol == "legacy" else "PROTOCOL_ERROR")
            reconstructed_turns.append(index)
            can_continue = False
            if index != len(row["raw_outputs"]) - 1:
                raise ValueError("Model output continues after a protocol failure")
            break
        available_tools = tools_by_turn[index] if tools_by_turn is not None else None
        rejected = rejected_batch(batch, max_actions - len(reconstructed), available_tools)
        if rejected:
            reconstructed.append(rejected)
            reconstructed_turns.append(index)
            can_continue = False
            if index != len(row["raw_outputs"]) - 1:
                raise ValueError("Model output continues after a rejected batch")
            break
        reconstructed.extend([raw] if protocol == "legacy" else [encode_json(action) for action in batch])
        reconstructed_turns.extend([index] * len(batch))
        can_continue = batch[0]["type"] == "call" and len(reconstructed) < max_actions
        if batch[0]["type"] != "call" and index != len(row["raw_outputs"]) - 1:
            raise ValueError("Model output continues after a terminal action")
    if row["actions"] and row["actions"][-1] == "CONTEXT_LIMIT":
        if not can_continue:
            raise ValueError("Context limit follows a terminal action, failure, or exhausted budget")
        reconstructed.append("CONTEXT_LIMIT")
        reconstructed_turns.append(len(row["raw_outputs"]))
    if reconstructed != row["actions"]:
        raise ValueError("Raw model outputs disagree with canonical actions")
    if protocol == "native_multi" and "action_turns" not in row:
        raise ValueError("Multiple-call trajectories require action-turn evidence")
    if "action_turns" in row and (
            any(type(turn) is not int for turn in row["action_turns"])
            or row["action_turns"] != reconstructed_turns):
        raise ValueError("Action-turn evidence disagrees with raw outputs")
    if "token_counts" in row and len(row["token_counts"]) != len(row["raw_outputs"]):
        raise ValueError("Token-count coverage disagrees with raw outputs")
    for counts in row.get("token_counts", []):
        if (not isinstance(counts, dict) or set(counts) != {"input_tokens", "generated_tokens"}
                or any(type(value) is not int or value < 0 for value in counts.values())):
            raise ValueError("Invalid token counts")
    if "generated_token_ids" in row:
        batches = row["generated_token_ids"]
        if (len(batches) != len(row["raw_outputs"]) or "token_counts" not in row
                or any(not isinstance(batch, list) or len(batch) != counts["generated_tokens"]
                       or any(type(token) is not int or token < 0 for token in batch)
                       for batch, counts in zip(batches, row["token_counts"]))):
            raise ValueError("Generated token evidence disagrees with counts")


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
    metrics_path = run_dir / "metrics.json"
    old_metrics_hash = sha256(metrics_path)
    old_metrics = json.loads(metrics_path.read_text())
    if old_hash != old_metrics["trajectories_sha256"]:
        raise ValueError("Trajectories checksum mismatch")
    if "output_sha256" in record:
        for name, expected in (("trajectories.jsonl", old_hash), ("metrics.json", old_metrics_hash)):
            if record["output_sha256"].get(name) != expected:
                raise ValueError(f"Recorded output checksum mismatch: {name}")
    if len({r["task_id"] for r in old}) != len(old): raise ValueError("Duplicate task results")
    protocol = record.get("protocol", "legacy")
    prompt_profile = record.get("prompt_profile", "standard")
    explicit_prompt_evidence = "prompt_profile" in record
    validate_prompt_profile(record, prompt_profile, require_metadata=explicit_prompt_evidence)
    validate_prompt_profile(old_metrics, prompt_profile, require_metadata=explicit_prompt_evidence)
    updated = []
    for row in old:
        task = tasks[row["task_id"]]
        validate_prompt_profile(row, prompt_profile, require_metadata=explicit_prompt_evidence)
        validate_raw_actions(row, protocol, task["max_actions"])
        result = apply_generation_failure(evaluate(
            task, row["actions"], task["max_actions"], action_turns=row.get("action_turns")), row["actions"])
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
        default_version = MULTI_PROTOCOL_VERSION if protocol == "native_multi" else PROTOCOL_VERSION
        metrics.update(protocol=protocol, protocol_version=old_metrics.get("protocol_version", default_version))
    if updated and all("token_counts" in row for row in updated):
        metrics.update(total_input_tokens=sum(t["input_tokens"] for row in updated for t in row["token_counts"]),
                       total_generated_tokens=sum(t["generated_tokens"] for row in updated for t in row["token_counts"]))
    write_json(run_dir/"metrics.json", metrics)
    record["evaluation_replay"] = {"git_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                   "old_trajectories_sha256": old_hash,
                                   "old_metrics_sha256": old_metrics_hash,
                                   "from_evaluator_version": old_metrics.get("evaluator_version"),
                                   "to_evaluator_version": metrics["evaluator_version"],
                                   "reason": "Re-score preserved actions with the current task evaluator; generation evidence unchanged"}
    if "output_sha256" in record:
        record["output_sha256"].update({"trajectories.jsonl": sha256(path),
                                       "metrics.json": sha256(metrics_path)})
    write_json(run_dir/"run.json", record)
    return metrics
