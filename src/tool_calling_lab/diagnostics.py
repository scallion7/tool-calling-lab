"""Post-hoc failure labels derived from verified, preserved evaluation evidence."""
import json
from collections import Counter
from pathlib import Path

from .evaluation import equal, parse_action
from .io import read_jsonl, sha256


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
        examples, signatures = [], set()
        for trajectory in trajectories:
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
                     "examples": examples,
                     "sources": {"record": str(record_path), "manifest": str(manifest_path),
                                 "trajectories": str(trajectory_path), "dataset": str(dataset_path)}})
    return {"classification_version": "failure-diagnostics-v1",
            "interpretation": "Post-hoc diagnostics; historical success/failure labels are unchanged. "
                              "Subtype counts may overlap and use wrong_answer tasks as denominator. "
                              "Field omissions/additions refer to top-level requested answer fields.",
            "runs": runs}
