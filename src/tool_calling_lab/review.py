"""Automatic data checks and explicit, attributable human-review records.

Machine findings are evidence for a reviewer, never human approval. The checks
are intentionally narrower than semantic validation of natural-language tasks.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .io import read_jsonl, sha256, write_json

REVIEW_STATUSES = {"pending", "approved", "rejected", "needs_changes", "needs_revision"}
DECISION_STATUSES = {"approved", "rejected", "needs_changes"}
CHECKLIST = ["User request is unambiguous", "State is coherent",
             "Reference answer follows the stated rule",
             "Tool schema and execution match the intended operation",
             "Answer diversity is meaningful"]


def task_fingerprint(task):
    encoded = json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_manifest(manifest):
    path = None if isinstance(manifest, dict) else Path(manifest).expanduser().resolve()
    meta = deepcopy(manifest) if path is None else json.loads(path.read_text())
    rows = []
    for split, item in meta["files"].items():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen dataset checksum mismatch: {item['path']}")
        tasks = read_jsonl(item["path"])
        for task in tasks:
            if task["split"] != split:
                raise ValueError(f"Task split disagrees with manifest: {task['id']}")
        rows.extend(tasks)
    return path, meta, rows


def inspect_task(manifest, task_id):
    """Resolve exactly one task after verifying every frozen source checksum."""
    _, _, tasks = _load_manifest(manifest)
    found = [task for task in tasks if task["id"] == task_id]
    if len(found) != 1:
        raise ValueError(f"Expected one task, found {len(found)} for {task_id}")
    return found[0]


def _reference_manifest(queue, row):
    name = row.get("dataset_manifest", queue.get("dataset_manifest"))
    digest = row.get("dataset_manifest_sha256", queue.get("dataset_manifest_sha256"))
    if not name or not digest:
        raise ValueError("Review reference requires a manifest and checksum")
    return str(Path(name).expanduser().resolve()), digest


def _queue(value):
    return deepcopy(value) if isinstance(value, dict) else json.loads(Path(value).read_text())


def validate_review_queue(queue):
    """Check references and annotations; no record is approved by this check."""
    queue = _queue(queue)
    known, sources, counts = set(), {}, Counter()
    for row in queue["tasks"]:
        name, digest = _reference_manifest(queue, row)
        if name not in sources:
            if sha256(name) != digest:
                raise ValueError("Review manifest checksum mismatch")
            _, _, tasks = _load_manifest(name)
            by_id = {task["id"]: task for task in tasks}
            if len(by_id) != len(tasks):
                raise ValueError("Duplicate task IDs in review manifest")
            sources[name] = digest, by_id
        elif sources[name][0] != digest:
            raise ValueError("Conflicting review manifest checksums")
        key = name, row["task_id"]
        if key in known:
            raise ValueError("Duplicate review reference")
        known.add(key)
        task = sources[name][1].get(row["task_id"])
        if task is None or any(row[k] != task[k] for k in ("split", "group")):
            raise ValueError("Review reference metadata differs from task")
        if task_fingerprint(task) != row["task_sha256"]:
            raise ValueError("Review task checksum mismatch")
        status = row["review_status"]
        if status not in REVIEW_STATUSES:
            raise ValueError("Unknown human review status")
        reviewer, notes = row.get("reviewer"), row.get("notes")
        if status == "pending":
            if reviewer is not None or notes != "":
                raise ValueError("Pending references cannot contain a human decision")
        elif not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(notes, str) or not notes.strip():
            raise ValueError("Human decisions require a named reviewer and nonempty notes")
        counts[status] += 1
    return {"tasks": len(known), "manifests": len(sources),
            "status_counts": dict(sorted(counts.items())),
            "human_review_complete": bool(known) and counts["pending"] == 0,
            "scope": "Reference and annotation validation only; reviewer identity and judgment are not authenticated."}


def sample_review_references(manifest, per_group=2):
    """Select references only, keeping both members of sampled recovery pairs."""
    if type(per_group) is not int or per_group < 1:
        raise ValueError("per_group must be a positive integer")
    path, _, tasks = _load_manifest(manifest)
    if path is None:
        raise ValueError("Review sampling needs a frozen manifest path")
    digest, groups, references = sha256(path), defaultdict(list), []
    for task in tasks:
        groups[task["split"], task["group"]].append(task)
    for _, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda task: task["id"])
        selected = {task["id"] for task in ordered[:per_group]}
        pair_ids = {task.get("recovery", {}).get("pair_id") for task in ordered if task["id"] in selected}
        pair_ids.discard(None)
        selected.update(task["id"] for task in ordered if task.get("recovery", {}).get("pair_id") in pair_ids)
        for task in ordered:
            if task["id"] not in selected:
                continue
            references.append({"dataset_manifest": str(path), "dataset_manifest_sha256": digest,
                               "task_id": task["id"], "split": task["split"], "group": task["group"],
                               "task_sha256": task_fingerprint(task), "review_status": "pending",
                               "reviewer": None, "notes": ""})
    return references


def merge_review_queue(queue_path, new_references):
    """Append new pending references while retaining every existing row intact."""
    queue_path = Path(queue_path)
    queue = _queue(queue_path) if queue_path.exists() else {
        "review_status": "pending_human_review", "sampling": "first two task ids per group; complete recovery pairs",
        "checklist": CHECKLIST, "tasks": []}
    if queue["tasks"]:
        validate_review_queue(queue)
    existing = {(_reference_manifest(queue, row)[0], row["task_id"]): row for row in queue["tasks"]}
    for new in new_references:
        if new.get("review_status") != "pending" or new.get("reviewer") is not None or new.get("notes") != "":
            raise ValueError("Automatic merging only accepts pending references")
        name, digest = _reference_manifest(queue, new)
        key = name, new["task_id"]
        if key in existing:
            old = existing[key]
            if _reference_manifest(queue, old)[1] != digest or any(old[k] != new[k] for k in ("split", "group", "task_sha256")):
                raise ValueError("Refusing to replace a frozen review reference")
            continue
        row = deepcopy(new)
        row.update(dataset_manifest=name, dataset_manifest_sha256=digest)
        queue["tasks"].append(row)
        existing[key] = row
    result = validate_review_queue(queue)
    queue["review_status"] = "human_review_complete" if result["human_review_complete"] else "pending_human_review"
    encoded = json.dumps(queue, ensure_ascii=False, indent=2) + "\n"
    if not queue_path.exists() or queue_path.read_text() != encoded:
        write_json(queue_path, queue)
    return result


def record_human_review(queue_path, task_id, status, reviewer, notes, *, manifest=None,
                        replace=False, replacement_reason=None):
    """Record an operator's explicit decision; this function does not perform review.

    Replacing an existing decision requires an explicit flag and reason. Prior
    decisions stay as metadata in the same row, not duplicate task documents.
    """
    if status not in DECISION_STATUSES:
        raise ValueError("Decision must be approved, rejected, or needs_changes")
    if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(notes, str) or not notes.strip():
        raise ValueError("Human decisions require a named reviewer and nonempty notes")
    queue = _queue(queue_path)
    validate_review_queue(queue)
    name = str(Path(manifest).expanduser().resolve()) if manifest is not None else None
    found = [row for row in queue["tasks"] if row["task_id"] == task_id
             and (name is None or _reference_manifest(queue, row)[0] == name)]
    if len(found) != 1:
        raise ValueError("Expected one review reference; provide its manifest if ambiguous")
    row = found[0]
    decision = {"review_status": status, "reviewer": reviewer.strip(), "notes": notes.strip()}
    if all(row[k] == v for k, v in decision.items()):
        return deepcopy(row)
    if row["review_status"] != "pending":
        if not replace or not isinstance(replacement_reason, str) or not replacement_reason.strip():
            raise ValueError("Replacing a human decision requires replace and a nonempty reason")
        row.setdefault("review_history", []).append({**{k: row[k] for k in decision},
                                                     "replacement_reason": replacement_reason.strip()})
    row.update(decision)
    result = validate_review_queue(queue)
    queue["review_status"] = "human_review_complete" if result["human_review_complete"] else "pending_human_review"
    write_json(queue_path, queue)
    return deepcopy(row)


def task_machine_flags(task):
    """Narrow deterministic checks; no heuristic flag changes task correctness."""
    flags = []
    terminal = task["goal"]["terminal"]
    value = terminal.get("value")
    fields = set(value) if terminal["type"] == "answer" and isinstance(value, dict) else set()
    declared = task.get("output_fields")
    if declared is not None:
        if (not isinstance(declared, list) or any(not isinstance(x, str) for x in declared)
                or len(set(declared)) != len(declared) or set(declared) != fields):
            flags.append({"code": "output_fields_disagree_with_reference", "severity": "error"})
        elif any(not re.search(r"(?<![A-Za-z0-9_])" + re.escape(field) + r"(?![A-Za-z0-9_])", task["user"])
                 for field in declared):
            flags.append({"code": "declared_output_field_missing_from_request", "severity": "warning"})
    if re.search(r"value\s*只(?:含|包含|保留|返回)", task["user"]):
        sorted_fields = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:必须|需要|需|应)\s*"
                                   r"(?:按[^。；;]{0,20})?(?:升序|降序|排序)", task["user"])
        outside = sorted(set(sorted_fields) - fields)
        if outside:
            flags.append({"code": "sort_field_outside_output_contract", "severity": "warning", "fields": outside,
                          "detail": "Sorting guidance mentions fields omitted from the answer contract; human semantic review required."})
    for order in task.get("state", {}).get("orders", {}).values():
        if order.get("status") != "delivered" and order.get("delivered_days", 0) > 0:
            flags.append({"code": "undelivered_order_has_delivered_days", "severity": "warning"})
            break
    for stock in task.get("state", {}).get("stock", {}).values():
        if not 0 <= stock.get("reserved", 0) <= stock.get("quantity", 0):
            flags.append({"code": "incoherent_stock_state", "severity": "error"})
            break
    return flags


def _recovery_pair(entries):
    if len(entries) != 2 or len({(name, task["split"]) for name, task in entries}) != 1:
        return False
    tasks = [task for _, task in entries]
    marks = [task.get("recovery", {}) for task in tasks]
    if (not marks[0].get("pair_id") or marks[0].get("pair_id") != marks[1].get("pair_id")
            or {mark.get("condition") for mark in marks} != {"clean", "fault"}):
        return False
    clean = next(task for task in tasks if task["recovery"]["condition"] == "clean")
    fault = next(task for task in tasks if task["recovery"]["condition"] == "fault")
    clean_state, fault_state = deepcopy(clean["state"]), deepcopy(fault["state"])
    if clean_state.pop("fault_plan", None) or not fault_state.pop("fault_plan", None):
        return False
    return (clean_state == fault_state and clean["user"] == fault["user"]
            and clean["tools"] == fault["tools"] and clean["goal"] == fault["goal"]
            and clean["max_actions"] == fault["max_actions"])


def quality_audit(manifests, queue=None):
    """Return one source-backed machine report; never writes or changes data."""
    findings, sources = [], []
    ids, users, groups, skeletons = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    pair_groups, group_tasks = defaultdict(list), defaultdict(list)
    explicit_contracts, total = 0, 0

    def reference(name, task):
        return {"manifest": name, "task_id": task["id"], "split": task["split"], "group": task["group"]}

    for path in sorted({str(Path(p).expanduser().resolve()) for p in manifests}):
        try:
            _, meta, tasks = _load_manifest(path)
        except (ValueError, KeyError, OSError) as exc:
            findings.append({"code": "frozen_source_invalid", "severity": "error", "manifest": path, "detail": str(exc)})
            continue
        sources.append({"manifest": path, "manifest_sha256": sha256(path), "version": meta.get("version"),
                        "tasks": len(tasks), "files": meta["files"]})
        total += len(tasks)
        for task in tasks:
            ref = reference(path, task)
            explicit_contracts += "output_fields" in task
            findings.extend({**flag, **ref} for flag in task_machine_flags(task))
            ids[task["id"]].append((path, task))
            users[task["user"]].append((path, task))
            groups[task["group"]].append((path, task))
            group_tasks[path, task["split"], task["group"]].append(task)
            if "skeleton" in task:
                skeletons[_json(task["skeleton"])].append((path, task))
            if task.get("recovery"):
                pair_groups[path, task["split"], task["recovery"].get("pair_id")].append((path, task))
    for name, entries in ids.items():
        if len(entries) > 1:
            findings.append({"code": "duplicate_task_id", "severity": "error", "task_id": name,
                             "references": [reference(path, task) for path, task in entries]})
    paired_duplicates = 0
    for entries in users.values():
        if len(entries) < 2:
            continue
        if _recovery_pair(entries):
            paired_duplicates += 1
        else:
            owners = {(path, task["split"]) for path, task in entries}
            findings.append({"code": "duplicate_exact_request", "severity": "error" if len(owners) > 1 else "warning",
                             "references": [reference(path, task) for path, task in entries],
                             "detail": ("Exact request crosses source manifests or splits." if len(owners) > 1 else
                                        "Repeated wording within one split; task states can differ, so this alone is not split leakage.")})
    for entries in pair_groups.values():
        if not _recovery_pair(entries):
            findings.append({"code": "invalid_recovery_pair", "severity": "error",
                             "references": [reference(path, task) for path, task in entries]})
    for group, entries in groups.items():
        splits = defaultdict(set)
        for path, task in entries:
            splits[path].add(task["split"])
        if any(len(value) > 1 for value in splits.values()):
            findings.append({"code": "group_crosses_splits", "severity": "error", "group": group,
                             "manifest_splits": {p: sorted(value) for p, value in sorted(splits.items())}})
        if len(splits) > 1:
            findings.append({"code": "historical_group_reuse", "severity": "warning", "group": group,
                             "manifest_splits": {p: sorted(value) for p, value in sorted(splits.items())},
                             "detail": "A group name is shared across dataset manifests; inspect semantic reuse and exposure policy."})
    for signature, entries in skeletons.items():
        owners = {(path, task["split"]) for path, task in entries}
        if len(owners) > 1:
            findings.append({"code": "declared_skeleton_reuse", "severity": "warning", "skeleton": json.loads(signature),
                             "manifest_splits": [{"manifest": p, "split": s} for p, s in sorted(owners)],
                             "detail": "Shared declared rule signature requires explicit transfer/exposure interpretation."})
    for (path, split, group), tasks in sorted(group_tasks.items()):
        answers = [task for task in tasks if task["goal"]["terminal"]["type"] == "answer"]
        if len(answers) < 2:
            continue
        values = []
        for task in answers:
            value = task["goal"]["terminal"].get("value")
            field = task.get("quality_checks", {}).get("variable_answer_field")
            if field is not None and (not isinstance(value, dict) or field not in value):
                findings.append({"code": "missing_diversity_target_field", "severity": "error", **reference(path, task)})
            values.append(_json(value[field] if isinstance(value, dict) and field in value else value))
        if len(set(values)) < 2:
            findings.append({"code": "constant_answer_target", "severity": "warning", "manifest": path,
                             "split": split, "group": group, "tasks": len(answers),
                             "detail": "Answer target is constant in this group; this does not establish general computation ability."})
    counts = Counter(finding["severity"] for finding in findings)
    result = {"version": "machine-data-quality-v1", "review_type": "automatic_only_not_human_review",
              "status": "issues_found" if findings else "no_issues_detected", "sources": sources,
              "tasks_checked": total, "explicit_output_contract_tasks": explicit_contracts,
              "valid_recovery_request_pairs": paired_duplicates,
              "finding_counts": dict(sorted(counts.items())), "findings": findings,
              "limitations": ["String, state, hash and metadata checks do not prove semantic correctness or independence.",
                              "Historical task groups may legitimately be exposed for development; warnings do not rewrite frozen tasks.",
                              "Recovery duplicate requests are exempt only for matched clean/fault pairs in one split.",
                              "No automated finding sets human approval or authenticates reviewer identity."]}
    if queue is not None:
        result["review_queue"] = validate_review_queue(queue)
    return result
