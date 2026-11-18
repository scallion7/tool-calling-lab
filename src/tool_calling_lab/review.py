"""Automatic checks on frozen datasets and task lookup."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

from .io import read_jsonl, sha256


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
    return meta, rows


def inspect_task(manifest, task_id):
    """Resolve exactly one task after verifying every frozen source checksum."""
    _, tasks = _load_manifest(manifest)
    found = [task for task in tasks if task["id"] == task_id]
    if len(found) != 1:
        raise ValueError(f"Expected one task, found {len(found)} for {task_id}")
    return found[0]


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
                          "detail": "Sorting guidance mentions fields omitted from the answer contract."})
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


def quality_audit(manifests):
    """Return one source-backed machine report; never writes or changes data."""
    findings, sources = [], []
    ids, users, groups, skeletons = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    pair_groups, group_tasks = defaultdict(list), defaultdict(list)
    explicit_contracts, total = 0, 0

    def reference(name, task):
        return {"manifest": name, "task_id": task["id"], "split": task["split"], "group": task["group"]}

    for path in sorted({str(Path(p).expanduser().resolve()) for p in manifests}):
        try:
            meta, tasks = _load_manifest(path)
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
    return {"version": "machine-data-quality-v1", "review_type": "automatic_only",
            "status": "issues_found" if findings else "no_issues_detected", "sources": sources,
            "tasks_checked": total, "explicit_output_contract_tasks": explicit_contracts,
            "valid_recovery_request_pairs": paired_duplicates,
            "finding_counts": dict(sorted(counts.items())), "findings": findings,
            "limitations": ["String, state, hash and metadata checks do not prove semantic correctness or independence.",
                            "Historical task groups may legitimately be exposed for development; warnings do not rewrite frozen tasks.",
                            "Recovery duplicate requests are exempt only for matched clean/fault pairs in one split."]}
