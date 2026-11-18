"""Map a supervised R6 training continuation to its original comparison slot."""

import json
from pathlib import Path

from .io import sha256
from .training_checkpoint import IDENTITY_KEYS


def resolve_attempts(jobs, entries, root):
    """Return physical jobs and superseded attempts, in the original matrix order."""
    run_dir = Path(root) / "runs"
    training_ids = {job["run_id"] for job in jobs if job["kind"] == "train"}
    owners = {name: name for name in training_ids}
    leaves = owners.copy()
    planned_ids = {job["run_id"] for job in jobs}
    seen = set()
    superseded = set()
    for entry in entries:
        name = entry["run_id"]
        if name in seen:
            raise ValueError(f"Duplicate ledger run ID: {name}")
        seen.add(name)
        if name in planned_ids:
            if entry.get("resumed_from"):
                raise ValueError("Continuation must use a fresh run ID outside the planned matrix")
            continue
        parent = entry.get("resumed_from")
        if parent not in owners:
            if name.startswith("R6-"):
                raise ValueError(f"Unknown R6 run or missing parent: {name}")
            continue
        slot = owners[parent]
        if parent not in seen or leaves[slot] != parent:
            raise ValueError("R6 continuation must extend the sole latest attempt")
        parent_dir = run_dir / parent
        source = json.loads((parent_dir / "run.json").read_text())
        current = json.loads((run_dir / name / "run.json").read_text())
        checkpoint = parent_dir / "checkpoint.pt"
        digest = sha256(checkpoint)
        if (
            current["run_id"] != name
            or source["run_id"] != parent
            or current["kind"] != "train"
            or source["status"] not in {"paused", "interrupted", "failed", "timeout"}
            or current.get("resume_from") != {"run_id": parent, "path": str(checkpoint), "sha256": digest}
            or source.get("output_sha256", {}).get("checkpoint.pt") != digest
            or any(current.get(key) != source.get(key) for key in IDENTITY_KEYS)
        ):
            raise ValueError("R6 training continuation differs from its recorded parent")
        leaves[slot] = name
        owners[name] = slot
        superseded.add(parent)

    resolved = []
    for job in jobs:
        job = job.copy()
        if job["kind"] == "train":
            job["run_id"] = leaves[job["run_id"]]
        elif job["adapter"]:
            source_id = Path(job["adapter"]).parent.name
            if source_id in leaves:
                job["adapter"] = str(run_dir / leaves[source_id] / "adapter")
        resolved.append(job)
    return resolved, superseded


def ledger_attempts(entries):
    """Read the immutable parent reference from each supervisor record."""
    for entry in entries:
        record = json.loads(Path(entry["record"]).read_text())
        yield {**entry, "resumed_from": (record.get("resume_from") or {}).get("run_id")}
