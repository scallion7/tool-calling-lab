from copy import deepcopy
import json

import pytest

from tool_calling_lab import retry_selection as selection
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json, training_examples
from tool_calling_lab.sandbox import SEEN_TOOLS


SPEC = dict(original_input_tokens=120, added_input_tokens=120, token_budget_tolerance=.01)


def pools():
    old = [dict(id=f"old-{i}", group="old", family="old", stratum="original",
                input_tokens=20, loss_tokens=4) for i in range(12)]
    added = [dict(id=f"pair-{i}-{condition}", pair_id=f"pair-{i}", condition=condition,
                  group="new", family="new", stratum="arithmetic",
                  input_tokens=20 if condition == "clean" else 30,
                  loss_tokens=4 if condition == "clean" else 6)
             for i in range(12) for condition in ("clean", "fault")]
    return old, added


def test_same_old_subset_equal_input_budget_but_different_pair_exposure():
    clean, a = selection.select_retry_mixture(*pools(), "clean_random", SPEC, 42)
    fault, b = selection.select_retry_mixture(*pools(), "retry_random", SPEC, 42)
    assert [x["id"] for x in clean[:6]] == [x["id"] for x in fault[:6]]
    assert a["actual_input_tokens"] == b["actual_input_tokens"] == 240
    assert len(a["selected_pair_ids"]) == 6 and len(b["selected_pair_ids"]) == 4
    assert all(t["condition"] == "clean" for t in clean[6:])
    assert all(t["condition"] == "fault" for t in fault[6:])
    assert len(a["task_ids"]) == len(set(a["task_ids"]))
    assert "task_ids" not in a["source_summaries"]["added"]
    assert not any(source["applied"] for source in a["budget_completion"].values())
    assert not any(source["applied"] for source in b["budget_completion"].values())
    assert selection.select_retry_mixture(*pools(), "clean_random", SPEC, 42)[1] == a


def test_completion_can_exceed_target_within_same_tolerance_and_updates_all_counts():
    # Seed 2 selects the 95-token task first; either six-token remainder reaches
    # 101. ID breaks the tie, not category, teacher output or original order.
    bundles = [dict(id=name, group=name, family=name, stratum=name,
                    input_tokens=tokens, loss_tokens=loss)
               for name, tokens, loss in (("prefix", 95, 9), ("z-remainder", 6, 2), ("a-remainder", 6, 3))]
    selected, report = selection._choose_with_completion(bundles, 100, 2, .01)
    assert [b["id"] for b in selected] == ["prefix", "a-remainder"]
    assert report["actual_input_tokens"] == 101 and report["loss_tokens"] == 12
    assert report["tasks"] == 2 and report["tolerance"] == .01
    assert report["groups"] == report["families"] == report["strata"] == {"prefix": 1, "a-remainder": 1}
    assert report["budget_completion"] == {
        "rule": selection.COMPLETION_RULE, "applied": True, "added_task_id": "a-remainder",
        "input_tokens_before_completion": 95, "input_tokens_after_completion": 101}


def test_completion_fails_without_a_single_task_inside_tolerance():
    bundles = [dict(id=str(i), group="g", family="g", stratum="g", input_tokens=n, loss_tokens=1)
               for i, n in enumerate((95, 7))]
    with pytest.raises(ValueError, match="one-task completion"):
        selection._choose_with_completion(bundles, 100, 2, .01)


def test_completion_rule_is_shared_by_common_source_and_both_arms():
    old, added = pools()
    # Both arms need length completion; the common source must still match.
    for source in (old, added):
        for item in source:
            item["input_tokens"] = 101
    spec = dict(original_input_tokens=100, added_input_tokens=100, token_budget_tolerance=.01)
    clean, a = selection.select_retry_mixture(old, added, "clean_random", spec, 42)
    fault, b = selection.select_retry_mixture(old, added, "retry_random", spec, 42)
    assert clean[0]["id"] == fault[0]["id"] == "old-0"
    assert a["actual_input_tokens"] == b["actual_input_tokens"] == 202
    assert all(source["applied"] for source in a["budget_completion"].values())
    assert all(source["applied"] for source in b["budget_completion"].values())
    assert a["task_ids"] == [item["id"] for item in clean]
    assert a["selected_pair_ids"] == [clean[1]["pair_id"]]


@pytest.mark.parametrize("defect", ["overlap", "duplicate_id", "duplicate_pair", "condition", "old_fault", "budget"])
def test_invalid_bundle_pools_fail_closed(defect):
    old, added = pools()
    if defect == "overlap":
        added[0]["id"] = old[0]["id"]
    elif defect == "duplicate_id":
        added[0]["id"] = added[1]["id"]
    elif defect == "duplicate_pair":
        added[0]["pair_id"] = added[2]["pair_id"]
    elif defect == "condition":
        added[0]["condition"] = "unseen_test"
    elif defect == "old_fault":
        old[0]["condition"] = "fault"
    else:
        old = old[:1]
    with pytest.raises(ValueError):
        selection.select_retry_mixture(old, added, "clean_random", SPEC, 42)


def task_pair(i):
    call = {"tool": "get_stock", "arguments": {"product_id": f"P{i}"}}
    action = {"type": "call", **call}
    terminal = {"type": "answer", "value": {"quantity": i + 10}}
    common = {"group": "train-stock", "family": "stock", "split": "train", "category": "fields",
              "user": f"查询P{i}的quantity。", "tools": SEEN_TOOLS, "max_actions": 4,
              "state": {"stock": {f"P{i}": {"quantity": i + 10, "reserved": 1}}},
              "goal": {"required_calls": [call], "terminal": terminal}}
    rows = []
    for condition in ("clean", "fault"):
        task = deepcopy(common)
        task.update(id=f"pair-{i}-{condition}", recovery={"pair_id": f"pair-{i}", "condition": condition})
        task["reference_trace"] = [deepcopy(action), deepcopy(terminal)]
        if condition == "fault":
            task["state"]["fault_plan"] = [deepcopy(call)]
            task["reference_trace"].insert(1, deepcopy(action))
        rows.append(task)
    return rows


@pytest.fixture
def frozen_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(selection, "training_examples", lambda task, *_: [
        {"input_tokens": 10, "loss_tokens": 2} for _ in task["reference_trace"]])
    added = [task for i in range(12) for task in task_pair(i)]
    original = [deepcopy(task_pair(i)[0]) for i in range(12)]
    for task in original:
        task["id"] = "old-" + task["id"]
        task.pop("recovery")
    manifests = {}
    for source, tasks in (("original", original), ("added", added)):
        path = tmp_path / (source + ".jsonl")
        write_jsonl(path, tasks)
        manifest = tmp_path / (source + ".json")
        write_json(manifest, {"files": {"train": {"path": str(path), "sha256": sha256(path)}}})
        manifests[source] = manifest
    config = {"input_token_budget": 240, "token_budget_tolerance": .01, "max_length": 2048}
    config_path = tmp_path / "model.json"
    write_json(config_path, config)
    spec = {"campaign": "retry-training-v1", "model_config": str(config_path),
            "original_training_manifest": str(manifests["original"]),
            "evaluation_manifest": str(manifests["added"]), "mixture": SPEC, "frozen_inputs": {}}
    spec_path = tmp_path / "campaign.json"
    record = {"strategy": "retry_random", "seed": 43, "selection_seed": 42,
              "manifest": str(manifests["added"]),
              "campaign": {"name": spec["campaign"], "path": str(spec_path)}}

    def refreeze():
        for manifest_path in manifests.values():
            manifest = json.loads(manifest_path.read_text())
            item = manifest["files"]["train"]
            item["sha256"] = sha256(item["path"])
            write_json(manifest_path, manifest)
        spec["frozen_inputs"] = {str(path): sha256(path) for path in [config_path, *manifests.values()]}
        write_json(spec_path, spec)
        record["campaign"]["sha256"] = sha256(spec_path)
        record["manifest_sha256"] = sha256(manifests["added"])
    refreeze()
    return record, config, manifests, spec, refreeze


def test_prepare_uses_only_train_pairs_and_records_frozen_provenance(frozen_sources):
    record, config, _, _, _ = frozen_sources
    examples, report = selection.prepare_retry_mixture(record, config, None)
    assert len(examples) == 24 and report["actual_input_tokens"] == 240
    assert report["train_seed"] == 43 and report["selection_seed"] == 42
    assert report["source_summaries"]["added"]["condition"] == "fault"
    assert set(report["source_provenance"]) == {"original", "added"}
    record["strategy"] = "clean_random"
    _, clean = selection.prepare_retry_mixture(record, config, None)
    assert report["task_ids"][:6] == clean["task_ids"][:6]
    assert len(clean["selected_pair_ids"]) == 6


@pytest.mark.parametrize("defect", ["non_train", "pair_business", "no_retry", "fault_target", "missing_pair", "duplicate_pair", "old_fault", "checksum", "data_checksum", "campaign", "frozen_inputs", "config"])
def test_prepare_rejects_bad_sources_and_teachers(frozen_sources, defect):
    record, config, manifests, spec, refreeze = frozen_sources
    source = "original" if defect == "old_fault" else "added"
    manifest = json.loads(manifests[source].read_text())
    path = manifest["files"]["train"]["path"]
    rows = read_jsonl(path)
    if defect == "non_train":
        rows[0]["split"] = "test"
    elif defect == "pair_business":
        rows[0]["user"] += "另一请求"
    elif defect == "no_retry":
        rows[1]["reference_trace"].pop(1)
    elif defect == "fault_target":
        rows[1]["state"]["fault_plan"][0]["arguments"]["product_id"] = "MISSING"
    elif defect == "missing_pair":
        rows.pop(0)
    elif defect == "duplicate_pair":
        rows[2]["recovery"] = deepcopy(rows[0]["recovery"])
    elif defect == "old_fault":
        rows[0]["state"]["fault_plan"] = deepcopy(rows[0]["goal"]["required_calls"])
    elif defect == "campaign":
        record["campaign"]["name"] = "different"
    elif defect == "config":
        config["max_length"] += 1
    elif defect == "data_checksum":
        rows[0]["user"] += "变更后的数据"
    write_jsonl(path, rows)
    if defect not in {"checksum", "data_checksum"}:
        refreeze()
    if defect == "checksum":
        record["manifest_sha256"] = "bad"
    elif defect == "frozen_inputs":
        spec["frozen_inputs"] = {}
        write_json(record["campaign"]["path"], spec)
        record["campaign"]["sha256"] = sha256(record["campaign"]["path"])
    with pytest.raises(ValueError):
        selection.prepare_retry_mixture(record, config, None)


class CharacterTokenizer:
    """Small deterministic template for testing teacher context and loss masks."""
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return list(map(ord, text))


def test_retry_teacher_observes_error_then_real_return_with_assistant_only_loss():
    clean, fault = task_pair(3)
    tokenizer = CharacterTokenizer()
    rows = training_examples(fault, tokenizer, 100_000)
    assert len(rows) == 3 and len(training_examples(clean, tokenizer, 100_000)) == 2
    supervised = ["".join(chr(t) for t in row["labels"] if t != -100) for row in rows]
    assert supervised[0] == supervised[1] == encode_json(fault["reference_trace"][0]) + "</assistant>"
    for row in rows:
        first_target = next(i for i, t in enumerate(row["labels"]) if t != -100)
        assert row["labels"][:first_target] == [-100] * first_target
        assert row["loss_tokens"] == len(row["labels"]) - first_target
    retry_prefix = "".join(map(chr, rows[1]["input_ids"]))
    answer_prefix = "".join(map(chr, rows[2]["input_ids"]))
    assert '"error":"transient_error"' in retry_prefix
    assert '"retry_same_arguments":true' in retry_prefix
    assert '"quantity":13' not in retry_prefix
    assert '工具返回：{"quantity":13,"reserved":1}' in answer_prefix
    assert supervised[2] == encode_json(fault["goal"]["terminal"]) + "</assistant>"
