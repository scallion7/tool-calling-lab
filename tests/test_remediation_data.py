from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.expanded_tools import EXPANDED_TOOLS
from tool_calling_lab.sandbox import SEEN_TOOLS
from tool_calling_lab.remediation_data import (
    build_remediation_dataset, generate_remediation_dataset, normalized_request,
    validate_remediation_dataset,
)


@pytest.fixture(scope="module")
def standard_splits():
    return generate_remediation_dataset(include_recovery=False)


def test_reference_oracles_and_split_coverage(standard_splits):
    report = validate_remediation_dataset(standard_splits)
    assert report["split_counts"] == {"train": 384, "dev": 24, "test": 48, "unseen_test": 24}
    assert report["group_counts"] == {"train": 12, "dev": 6, "test": 12, "unseen_test": 6}
    assert report["reference_validation"]["successes"] == 480
    assert set(report["category_counts"]["train"].values()) == {64}
    assert min(report["answer_diversity"].values()) >= 2


def test_generation_is_deterministic_and_keeps_only_opaque_identifiers(standard_splits):
    assert standard_splits == generate_remediation_dataset(include_recovery=False)
    for tasks in standard_splits.values():
        for task in tasks:
            assert task["request_id"].startswith("R") and len(task["request_id"]) == 13
            assert task["request_id"] in task["user"]
            assert "goal" not in task["user"]


def test_skeleton_leakage_cannot_be_hidden_by_new_group_name(standard_splits):
    changed = deepcopy(standard_splits)
    changed["test"][0]["skeleton"] = changed["train"][0]["skeleton"]
    with pytest.raises(ValueError, match="skeleton"):
        validate_remediation_dataset(changed)


def test_entity_and_number_changes_do_not_hide_lexical_request_overlap(standard_splits):
    left = {"user": "业务 R123456789ABC 查询OABCDEF123456：上海数码，数量19。"}
    right = {"user": "业务 R987654321ABC 查询O123456ABCDEF：长沙服装，数量71。"}
    assert normalized_request(left) == normalized_request(right)
    changed = deepcopy(standard_splits)
    changed["test"][0]["user"] = changed["train"][0]["user"]
    with pytest.raises(ValueError, match="Normalized request"):
        validate_remediation_dataset(changed)


def test_composed_label_matches_independent_state_calculation(standard_splits):
    for task in standard_splits["test"]:
        if task["family"] != "order_product_stock_value":
            continue
        order_call, product_call, stock_call = task["goal"]["required_calls"]
        state = task["state"]
        ordered_product = state["orders"][order_call["arguments"]["order_id"]]["product_id"]
        assert product_call["arguments"]["product_id"] == ordered_product
        assert stock_call["arguments"]["product_id"] == ordered_product
        price = state["products"][ordered_product]["price"]
        inventory = state["stock"][ordered_product]
        # Sum the value of each available unit as an independent construction.
        expected = sum(price for _ in range(inventory["reserved"], inventory["quantity"]))
        assert task["goal"]["terminal"]["value"] == {"stock_value": expected}


def test_three_call_workflow_needs_real_observations_and_correct_arithmetic(standard_splits):
    tasks = [t for t in standard_splits["test"] if t["family"] == "order_product_stock_value"]
    for task in tasks:
        actions = reference_actions(task)
        assert len(actions) == 4
        assert evaluate(task, actions, action_turns=[0, 1, 2, 3])["success"]
        assert not evaluate(task, actions, action_turns=[0, 0, 0, 1])["success"]
        wrong = deepcopy(actions)
        wrong[-1]["value"]["stock_value"] += 1
        assert not evaluate(task, wrong, action_turns=[0, 1, 2, 3])["success"]


def test_crossnight_oracle_uses_minute_precision(standard_splits):
    for task in standard_splits["test"]:
        if task["family"] == "crossnight_net_minutes":
            index = int(task["id"].rsplit("-", 1)[1])
            expected = [210, 210, 195, 180][index]
            assert task["goal"]["terminal"]["value"]["net_minutes"] == expected
            call = task["goal"]["required_calls"][0]
            hours = task["state"]["hours"][call["arguments"]["city"]]
            assert hours["open"] > hours["close"]
            assert "次日" in task["user"]


def test_discount_oracle_never_truncates_fractional_amount(standard_splits):
    for task in standard_splits["test"]:
        if task["family"] == "discounted_quantity":
            index = int(task["id"].rsplit("-", 1)[1])
            pid = task["goal"]["required_calls"][0]["arguments"]["product_id"]
            price = task["state"]["products"][pid]["price"]
            numerator = price * [2, 3, 4, 5][index] * (100-[25, 50, 75, 25][index])
            assert numerator % 100 == 0
            assert task["goal"]["terminal"]["value"]["payable"] == numerator / 100


def test_output_contracts_do_not_repeat_inventory_count_ambiguity(standard_splits):
    for tasks in standard_splits.values():
        for task in tasks:
            terminal = task["goal"]["terminal"]
            expected = list(terminal["value"]) if terminal["type"] == "answer" else []
            assert task["output_fields"] == expected
            if task["family"] == "inventory_count_enough":
                assert "product_ids" not in task["user"]
                assert "排序" not in task["user"]
                assert expected == ["enough"]


def test_semantic_heldout_scope_and_nested_contracts(standard_splits):
    assert all(set(t["tools"]) == {"filter_inventory", "aggregate_orders", "convert_measurement"}
               for t in standard_splits["unseen_test"])
    assert all("convert_measurement" not in t["tools"] for s in ("train", "dev") for t in standard_splits[s])
    wrapped = [t for t in standard_splits["test"] if t["family"] == "policy_wrapped_record"]
    assert all(len(t["goal"]["terminal"]["value"]["rules"]) == 1 for t in wrapped)
    assert all(set(t["goal"]["terminal"]["value"]["rules"][0]) == {"category", "opened_allowed"} for t in wrapped)


@pytest.mark.parametrize("leak", ["analytic_schema_in_train", "analytic_state_in_train",
                                  "seen_schema_in_unseen", "seen_state_in_unseen"])
def test_tool_and_state_leakage_is_rejected(standard_splits, leak):
    changed = deepcopy(standard_splits)
    if leak == "analytic_schema_in_train":
        changed["train"][0]["tools"]["filter_inventory"] = deepcopy(EXPANDED_TOOLS["filter_inventory"])
    elif leak == "analytic_state_in_train":
        changed["train"][0]["state"]["analytics_inventory"] = []
    elif leak == "seen_schema_in_unseen":
        changed["unseen_test"][0]["tools"]["get_order"] = deepcopy(SEEN_TOOLS["get_order"])
    else:
        changed["unseen_test"][0]["state"]["orders"] = {}
    with pytest.raises(ValueError, match="leaked|tool set"):
        validate_remediation_dataset(changed)


def test_category_match_has_independent_counterexamples_for_both_conjuncts(standard_splits):
    tasks = sorted((t for t in standard_splits["dev"] if t["family"] == "order_category_match"), key=lambda t: t["id"])
    assert [t["quality_checks"]["condition_truth"] for t in tasks] == [
        {"category_matches_request": True, "within_cap": True},
        {"category_matches_request": True, "within_cap": False},
        {"category_matches_request": False, "within_cap": True},
        {"category_matches_request": True, "within_cap": True},
    ]
    assert [t["goal"]["terminal"]["value"]["match"] for t in tasks] == [True, False, False, True]
    changed = tasks[2]
    order = next(iter(changed["state"]["orders"].values()))
    product = changed["state"]["products"][order["product_id"]]
    assert order["category"] == product["category"]
    assert changed["oracle_parameters"]["requested_category"] != product["category"]
    assert product["category"] in changed["state"]["policies"]
    assert changed["oracle_parameters"]["requested_category"] in changed["user"]


def test_state_inconsistency_is_rejected(standard_splits):
    changed = deepcopy(standard_splits)
    t = changed["train"][0]
    stock = next(iter(t["state"]["stock"].values()))
    stock["reserved"] = stock["quantity"] + 1
    with pytest.raises(ValueError, match="inventory"):
        validate_remediation_dataset(changed)


def test_build_is_idempotent_and_rejects_changed_frozen_artifact(tmp_path):
    manifest = tmp_path / "data/manifests/remediation.json"
    first = build_remediation_dataset(tmp_path / "artifacts", manifest)
    paths = [manifest, *[Path(i["path"]) for i in first["files"].values()]]
    before = {str(p): p.read_bytes() for p in paths}
    assert build_remediation_dataset(tmp_path / "artifacts", manifest) == first
    assert before == {str(p): p.read_bytes() for p in paths}
    data_path = Path(first["files"]["test"]["path"])
    data_path.write_text(data_path.read_text()+"\n")
    with pytest.raises(ValueError, match="frozen dataset"):
        build_remediation_dataset(tmp_path / "artifacts", manifest)
    assert manifest.read_bytes() == before[str(manifest)]
