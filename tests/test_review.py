from copy import deepcopy

import pytest

from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.research_data import generate_research_dataset
from tool_calling_lab.review import inspect_task, quality_audit, task_machine_flags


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


def test_task_inspection_and_audit_detect_changed_sources(tmp_path):
    source = manifest(tmp_path, "data", [task("a")])
    assert inspect_task(source, "a")["id"] == "a"
    with pytest.raises(ValueError, match="Expected one task"):
        inspect_task(source, "missing")
    path = tmp_path / "data/test.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        inspect_task(source, "a")
    report = quality_audit([source])
    assert report["findings"][0]["code"] == "frozen_source_invalid"


def test_clean_fault_exact_request_exception_is_narrow(tmp_path):
    rows = pair()
    source = manifest(tmp_path, "paired", rows)
    report = quality_audit([source])
    assert report["valid_recovery_request_pairs"] == 1
    assert not any(f["code"] in {"duplicate_exact_request", "invalid_recovery_pair"} for f in report["findings"])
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
    assert report["review_type"] == "automatic_only"


def test_target_diversity_ignores_varying_identifiers(tmp_path):
    first, second = task("a"), task("b")
    first["goal"]["terminal"]["value"]["id"] = "a"
    second["goal"]["terminal"]["value"]["id"] = "b"
    for sample in (first, second):
        sample["output_fields"].append("id")
        sample["user"] += "同时包含id。"
    source = manifest(tmp_path, "data", [first, second])
    assert "constant_answer_target" in {f["code"] for f in quality_audit([source])["findings"]}
