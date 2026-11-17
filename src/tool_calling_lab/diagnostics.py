"""Post-hoc failure labels derived from verified, preserved evaluation evidence."""
import json
from collections import Counter
from pathlib import Path

from .evaluation import equal, parse_action
from .io import read_jsonl, sha256


def call_diagnostics(task, trajectory):
    required = task["goal"]["required_calls"]
    names = {c["tool"] for c in required}
    actual = trajectory["calls"]
    relevant = [c for c in actual if c["tool"] in names]
    errored = any("error" in c["result"] for c in actual)
    return {
        "required_tool_name_recall": {"numerator": len(names & {c["tool"] for c in actual}), "denominator": len(names)},
        "argument_accuracy_given_relevant_tool": {
            "numerator": sum(any(c["tool"] == r["tool"] and equal(c["arguments"], r["arguments"]) for r in required)
                             for c in relevant), "denominator": len(relevant)},
        "recovery_after_tool_error": {"numerator": int(errored and trajectory["success"]), "denominator": int(errored)},
        "unneeded_call_task_rate": {"numerator": int(not required and bool(actual)), "denominator": int(not required)},
    }


def _wrong_answer_subtypes(task, trajectory):
    terminal = None
    for raw in trajectory["actions"]:
        try:
            action = parse_action(raw)
        except (ValueError, TypeError):
            break
        if action["type"] != "call":
            terminal = action
            break
    expected = task["goal"]["terminal"]
    if terminal is None or terminal["type"] != expected["type"]:
        return ["terminal_type"]
    if terminal["type"] != "answer":
        return [] if equal(terminal, expected) else ["incorrect_values"]
    actual, gold = terminal["value"], expected["value"]
    if not isinstance(actual, dict) or not isinstance(gold, dict):
        return [] if equal(actual, gold) else ["incorrect_values"]
    subtypes = []
    if gold.keys() - actual.keys():
        subtypes.append("missing_fields")
    if actual.keys() - gold.keys():
        subtypes.append("extra_fields")
    if any(not equal(actual[key], gold[key]) for key in actual.keys() & gold.keys()):
        subtypes.append("incorrect_values")
    return subtypes


def failure_analysis(rows):
    """Summarize completed eval runs without changing their historical labels.

    Subtype counts overlap: one wrong answer can omit, add and misstate fields.
    Both the recorded manifest and its dataset, and the metrics-linked raw
    trajectories, must match their frozen checksums before they are consumed.
    """
    runs = []
    for row in rows:
        if row["kind"] != "eval" or row["status"] != "completed":
            continue
        record_path = Path(row["record"])
        record = json.loads(record_path.read_text())
        if any(record[key] != row[key] for key in ("run_id", "kind", "status", "split")):
            raise ValueError("Run summary does not match its record")
        manifest_path = Path(record["manifest"])
        if sha256(manifest_path) != record["manifest_sha256"]:
            raise ValueError("Manifest checksum mismatch in failure analysis")
        manifest = json.loads(manifest_path.read_text())
        item = manifest["files"][record["split"]]
        dataset_path = Path(item["path"])
        if sha256(dataset_path) != item["sha256"]:
            raise ValueError("Dataset checksum mismatch in failure analysis")
        tasks = read_jsonl(dataset_path)
        if len({task["id"] for task in tasks}) != len(tasks):
            raise ValueError("Duplicate dataset task IDs")
        if record.get("limit_tasks"):
            tasks = tasks[:record["limit_tasks"]]
        tasks_by_id = {task["id"]: task for task in tasks}
        trajectory_path = record_path.parent / "trajectories.jsonl"
        metrics = json.loads((record_path.parent / "metrics.json").read_text())
        if sha256(trajectory_path) != metrics["trajectories_sha256"]:
            raise ValueError("Trajectory checksum mismatch in failure analysis")
        trajectories = read_jsonl(trajectory_path)
        if (len(trajectories) != len(tasks_by_id)
                or {t["task_id"] for t in trajectories} != set(tasks_by_id)):
            raise ValueError("Trajectory task coverage mismatch in failure analysis")
        successes = sum(t["success"] for t in trajectories)
        if metrics["tasks"] != len(trajectories) or metrics["successes"] != successes:
            raise ValueError("Metrics denominator mismatch in failure analysis")
        failures, subtypes = Counter(), Counter()
        tool_metrics = {}
        examples, signatures = [], set()
        for trajectory in trajectories:
            for name, counts in call_diagnostics(tasks_by_id[trajectory["task_id"]], trajectory).items():
                total = tool_metrics.setdefault(name, {"numerator": 0, "denominator": 0})
                for key, value in counts.items():
                    total[key] += value
            if trajectory["success"]:
                continue
            failure = trajectory["failure"]
            if not failure:
                raise ValueError("Failed trajectory has no historical failure label")
            failures[failure] += 1
            labels = (_wrong_answer_subtypes(tasks_by_id[trajectory["task_id"]], trajectory)
                      if failure == "wrong_answer" else [])
            if failure == "wrong_answer" and not labels:
                raise ValueError("Historical wrong_answer has no observable answer difference")
            subtypes.update(labels)
            signature = (failure, *labels)
            if len(examples) < 3 and signature not in signatures:
                examples.append({"task_id": trajectory["task_id"], "failure": failure,
                                 "subtypes": labels, "trajectories_path": str(trajectory_path),
                                 "dataset_path": str(dataset_path)})
                signatures.add(signature)
        runs.append({"run_id": record["run_id"], "split": record["split"],
                     "tasks": len(trajectories), "failures": len(trajectories) - successes,
                     "original_failure_counts": dict(sorted(failures.items())),
                     "wrong_answer": {"denominator": failures["wrong_answer"],
                                      "subtype_counts": dict(sorted(subtypes.items()))},
                     "tool_diagnostics": tool_metrics,
                     "examples": examples,
                     "sources": {"record": str(record_path), "manifest": str(manifest_path),
                                 "trajectories": str(trajectory_path), "dataset": str(dataset_path)}})
    return {"classification_version": "failure-diagnostics-v1", "tool_diagnostics_version": "call-diagnostics-v1",
            "tool_diagnostic_definitions": {
                "required_tool_name_recall": "Per task, unique required tool names observed among actual calls / unique required tool names; ignores arguments.",
                "argument_accuracy_given_relevant_tool": "Actual calls to a required tool with arguments equal to any reference call for that tool / all actual calls to required tools; repetitions count as calls.",
                "recovery_after_tool_error": "Successful tasks with at least one returned tool error / tasks with a returned tool error; observational, not a controlled recovery benchmark.",
                "unneeded_call_task_rate": "No-call tasks that made any tool call / all no-call tasks (including clarification).",
            },
            "interpretation": "Post-hoc diagnostics; historical success/failure labels are unchanged. "
                              "Subtype counts may overlap and use wrong_answer tasks as denominator. "
                              "Field omissions/additions refer to top-level requested answer fields.",
            "runs": runs}


def show_case(root, run_id, task_id):
    """Display existing evidence without launching a model or copying artifacts."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    directory = Path(root).expanduser() / "runs" / run_id
    record = json.loads((directory / "run.json").read_text())
    if record["kind"] != "eval" or record["status"] != "completed":
        raise ValueError("A completed evaluation is required")
    manifest_path = Path(record["manifest"])
    if sha256(manifest_path) != record["manifest_sha256"]:
        raise ValueError("Manifest checksum mismatch")
    item = json.loads(manifest_path.read_text())["files"][record["split"]]
    metrics = json.loads((directory / "metrics.json").read_text())
    if sha256(item["path"]) != item["sha256"] or sha256(directory / "trajectories.jsonl") != metrics["trajectories_sha256"]:
        raise ValueError("Case evidence checksum mismatch")
    task = next(t for t in read_jsonl(item["path"]) if t["id"] == task_id)
    result = next(r for r in read_jsonl(directory / "trajectories.jsonl") if r["task_id"] == task_id)
    return {"run_id": run_id, "task_id": task_id, "user": task["user"], "protocol": record.get("protocol", "legacy"),
            "raw_outputs": result.get("raw_outputs"), "actions": result["actions"], "calls": result["calls"],
            "success": result["success"], "failure": result["failure"], "source": str(directory / "trajectories.jsonl")}
