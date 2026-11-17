from copy import deepcopy
import json

import pytest

from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.research_data import generate_research_dataset
from tool_calling_lab.review import (
    inspect_task, merge_review_queue, quality_audit, record_human_review,
    sample_review_references, task_machine_flags, validate_review_queue,
)


def task(identifier, *, split="test", group="count", value=1):
    return {"id": identifier, "split": split, "group": group, "family": group,
            "user": f"请求 {identifier}。value只保留count。", "tools": {}, "state": {}, "max_actions": 4,
            "output_fields": ["count"], "quality_checks": {"variable_answer_field": "count"},
            "goal": {"required_calls": [], "terminal": {"type": "answer", "value": {"count": value}}}}


def manifest(tmp_path, name, rows):
    files = {}
    for split in sorted({row["split"] for row in rows}):
        source = tmp_path / name / f"{split}.jsonl"
        write_jsonl(source, [row for row in rows if row["split"] == split])
        files[split] = {"path": str(source), "sha256": sha256(source)}
    path = tmp_path / name / "manifest.json"
    write_json(path, {"version": name, "files": files})
    return path


def pair():
    clean = task("pair-clean", split="recovery_test")
    clean["recovery"] = {"pair_id": "pair", "condition": "clean"}
    fault = deepcopy(clean)
    fault["id"] = "pair-fault"
    fault["recovery"]["condition"] = "fault"
    fault["state"]["fault_plan"] = [{"tool": "get_stock", "arguments": {"product_id": "P1"}}]
    return [clean, fault]


def test_generic_flags_find_all_frozen_inventory_count_conflicts():
    tasks = [t for rows in generate_research_dataset().values() for t in rows]
    flagged = [(t, f) for t in tasks for f in task_machine_flags(t)
               if f["code"] == "sort_field_outside_output_contract"]
    assert len(flagged) == 4
    assert all(t["group"] == "filter:inventory_count" and f["fields"] == ["product_ids"] for t, f in flagged)
    corrected = deepcopy(flagged[0][0])
    corrected["user"] = corrected["user"].replace("；product_ids必须按字符串升序", "")
    assert not task_machine_flags(corrected)


def test_output_contract_flags_metadata_mismatch_and_missing_request_field():
    sample = task("t")
    sample["output_fields"] = ["count", "ids"]
    assert task_machine_flags(sample)[0]["code"] == "output_fields_disagree_with_reference"
    sample["output_fields"] = ["count"]
    sample["user"] = "只输出答案。"
    assert task_machine_flags(sample)[0]["code"] == "declared_output_field_missing_from_request"
    sample["goal"]["terminal"] = {"type": "clarify", "field": "order_id"}
    sample["output_fields"] = []
    assert not task_machine_flags(sample)


def test_queue_merge_preserves_legacy_rows_annotations_and_is_idempotent(tmp_path):
    first = manifest(tmp_path, "first", [task("a"), task("b", value=2)])
    second = manifest(tmp_path, "second", [task("c", group="new"), task("d", group="new", value=3)])
    refs = sample_review_references(first)
    legacy = []
    for ref in refs:
        legacy.append({k: v for k, v in ref.items() if k not in {"dataset_manifest", "dataset_manifest_sha256"}})
    legacy[0].update(review_status="needs_revision", reviewer="fixture reviewer", notes="Ambiguous request")
    path = tmp_path / "review_queue.json"
    write_json(path, {"dataset_manifest": str(first), "dataset_manifest_sha256": sha256(first),
                      "review_status": "pending_human_review", "sampling": "legacy", "tasks": legacy})
    merge_review_queue(path, sample_review_references(second))
    stored = json.loads(path.read_text())
    assert stored["tasks"][:2] == legacy
    assert len(stored["tasks"]) == 4
    before = path.read_bytes()
    merge_review_queue(path, sample_review_references(second))
    assert path.read_bytes() == before
    assert validate_review_queue(path)["status_counts"] == {"needs_revision": 1, "pending": 3}
    assert not validate_review_queue(path)["human_review_complete"]


def test_merge_cannot_approve_or_replace_frozen_reference(tmp_path):
    source = manifest(tmp_path, "data", [task("a")])
    refs = sample_review_references(source)
    path = tmp_path / "queue.json"
    merge_review_queue(path, refs)
    before = path.read_bytes()
    forged = deepcopy(refs)
    forged[0].update(review_status="approved", reviewer="robot", notes="automatic")
    with pytest.raises(ValueError, match="only accepts pending"):
        merge_review_queue(path, forged)
    changed = deepcopy(refs)
    changed[0]["task_sha256"] = "changed"
    with pytest.raises(ValueError, match="frozen review reference"):
        merge_review_queue(path, changed)
    assert path.read_bytes() == before


def test_record_decision_requires_evidence_and_explicit_replacement(tmp_path):
    source = manifest(tmp_path, "data", [task("a")])
    queue = tmp_path / "queue.json"
    merge_review_queue(queue, sample_review_references(source))
    for reviewer, notes in [("", "reason"), ("named", " ")]:
        with pytest.raises(ValueError, match="named reviewer"):
            record_human_review(queue, "a", "approved", reviewer, notes)
    record_human_review(queue, "a", "needs_changes", "fixture reviewer", "Output contract is unclear")
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="Replacing"):
        record_human_review(queue, "a", "approved", "different reviewer", "Reviewed")
    assert queue.read_bytes() == before
    updated = record_human_review(queue, "a", "approved", "different reviewer", "Resolved against existing request",
                                  replace=True, replacement_reason="Explicit second review")
    assert updated["review_history"][0]["review_status"] == "needs_changes"
    assert updated["review_history"][0]["reviewer"] == "fixture reviewer"
    assert validate_review_queue(queue)["human_review_complete"]


def test_changed_sources_or_pending_annotations_fail_closed(tmp_path):
    source = manifest(tmp_path, "data", [task("a")])
    queue = tmp_path / "queue.json"
    merge_review_queue(queue, sample_review_references(source))
    assert inspect_task(source, "a")["id"] == "a"
    with pytest.raises(ValueError, match="Expected one task"):
        inspect_task(source, "missing")
    stored = json.loads(queue.read_text())
    stored["tasks"][0]["reviewer"] = "not a decision"
    with pytest.raises(ValueError, match="Pending"):
        validate_review_queue(stored)
    path = tmp_path / "data/test.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        inspect_task(source, "a")
    with pytest.raises(ValueError, match="checksum"):
        record_human_review(queue, "a", "approved", "fixture reviewer", "Cannot approve changed input")
    report = quality_audit([source])
    assert report["findings"][0]["code"] == "frozen_source_invalid"


def test_clean_fault_exact_request_exception_is_narrow_and_sampling_keeps_pair(tmp_path):
    rows = pair()
    source = manifest(tmp_path, "paired", rows)
    report = quality_audit([source])
    assert report["valid_recovery_request_pairs"] == 1
    assert not any(f["code"] in {"duplicate_exact_request", "invalid_recovery_pair"} for f in report["findings"])
    assert len(sample_review_references(source, per_group=1)) == 2
    rows[1]["state"]["different_state"] = True
    invalid = manifest(tmp_path, "invalid", rows)
    report = quality_audit([invalid])
    assert {f["code"] for f in report["findings"]} >= {"duplicate_exact_request", "invalid_recovery_pair"}


def test_group_id_request_and_declared_skeleton_leakage_are_distinct(tmp_path):
    first, second = task("same", split="train"), task("same", split="test")
    first["skeleton"] = second["skeleton"] = {"operation": "count", "rule": "quantity >= threshold"}
    source = manifest(tmp_path, "leaked", [first, second])
    report = quality_audit([source])
    codes = {f["code"] for f in report["findings"]}
    assert codes >= {"duplicate_task_id", "duplicate_exact_request", "group_crosses_splits", "declared_skeleton_reuse"}
    historical = manifest(tmp_path, "historical", [task("old")])
    report = quality_audit([source, historical])
    assert "historical_group_reuse" in {f["code"] for f in report["findings"]}
    assert report["review_type"] == "automatic_only_not_human_review"


def test_target_diversity_ignores_varying_identifiers(tmp_path):
    first, second = task("a"), task("b")
    first["goal"]["terminal"]["value"]["id"] = "a"
    second["goal"]["terminal"]["value"]["id"] = "b"
    for sample in (first, second):
        sample["output_fields"].append("id")
        sample["user"] += "同时包含id。"
    source = manifest(tmp_path, "data", [first, second])
    assert "constant_answer_target" in {f["code"] for f in quality_audit([source])["findings"]}
