from copy import deepcopy
from datetime import date
import json
from pathlib import Path

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.protocol import initial_messages
from tool_calling_lab.remediation_data import generate_remediation_dataset
from tool_calling_lab.retry_data import (
    _historical_tasks, build_retry_dataset, generate_retry_dataset, normalized_request,
    validate_retry_dataset,
)


@pytest.fixture(scope="module")
def splits():
    return generate_retry_dataset()


def _family(splits, split, family, condition=None):
    return sorted((t for t in splits[split] if t["family"] == family
                   and (condition is None or t.get("recovery", {}).get("condition") == condition)),
                  key=lambda t: t["id"])


def test_frozen_coverage_oracles_and_fault_location_transfer(splits):
    result = validate_retry_dataset(splits)
    assert result["split_counts"] == {"train": 384, "dev": 32, "test": 32, "recovery_test": 48}
    assert result["group_counts"] == {"train": 8, "dev": 4, "test": 8, "recovery_test": 6}
    assert result["pair_counts"] == {"train": 192, "dev": 16, "test": 0, "recovery_test": 24}
    assert result["reference_validation"]["successes"] == 496
    assert result["reference_validation"]["controlled_recovery"]["recovery_given_exposure"] == {
        "numerator": 232, "denominator": 232}
    assert set(result["fault_tools"]["train"]) == {"get_order", "get_product", "get_stock", "get_store_hours"}
    assert set(result["fault_tools"]["recovery_test"]) == {"get_shipping", "get_policy"}
    assert not set(result["fault_tools"]["train"]) & set(result["fault_tools"]["recovery_test"])
    assert min(result["answer_diversity"].values()) >= 2


def test_determinism_and_pairs_do_not_advertise_fault_assignment(splits):
    assert splits == generate_retry_dataset()
    pairs = {}
    for tasks in splits.values():
        for task in tasks:
            assert task["request_id"].startswith("R") and len(task["request_id"]) == 13
            if "recovery" in task:
                pairs.setdefault(task["recovery"]["pair_id"], {})[task["recovery"]["condition"]] = task
    for pair in pairs.values():
        assert initial_messages(pair["clean"]) == initial_messages(pair["fault"])
        assert pair["clean"]["goal"] == pair["fault"]["goal"]
        assert len(pair["fault"]["reference_trace"]) == len(pair["clean"]["reference_trace"]) + 1


def test_explicit_retry_needs_later_generation_turn_and_successful_terminal(splits):
    task = _family(splits, "recovery_test", "policy_full_weeks", "fault")[0]
    actions = reference_actions(task)
    good = evaluate(task, actions, action_turns=[0, 1, 2])
    assert good["success"] and good["controlled_recovery"]["recovered"]
    preemptive = evaluate(task, actions, action_turns=[0, 0, 1])
    assert preemptive["success"] and not preemptive["controlled_recovery"]["recovered"]
    wrong = deepcopy(actions)
    wrong[-1]["value"]["weeks"] += 1
    result = evaluate(task, wrong, action_turns=[0, 1, 2])
    assert result["controlled_recovery"]["observed_retries"] == 1
    assert not result["success"] and not result["controlled_recovery"]["recovered"]


def test_dependency_retry_fits_budget_and_requires_previous_observation(splits):
    task = _family(splits, "train", "order_product_price_record", "fault")[0]
    actions = reference_actions(task)
    assert len(actions) == 4
    assert actions[0]["tool"] == "get_order"
    assert actions[1] == actions[2] and actions[1]["tool"] == "get_product"
    result = evaluate(task, actions, action_turns=[0, 1, 2, 3])
    assert result["success"] and result["controlled_recovery"]["recovered"]
    # All successful lookups exist, but none was observed before dependent use.
    assert not evaluate(task, actions, action_turns=[0, 0, 0, 1])["success"]


def test_clean_test_arithmetic_uses_independent_integer_checks(splits):
    for task in splits["test"]:
        p, state, value = task["oracle_parameters"], task["state"], task["goal"]["terminal"]["value"]
        if task["family"] == "order_ratio_remainder":
            total = state["orders"][p["order_id"]]["total"]
            assert value["base_amount"] * p["parts"] + value["remainder"] == total
            assert 0 <= value["remainder"] < p["parts"]
        elif task["family"] == "hours_paid_blocks":
            h = state["hours"][p["city"]]
            start, end = (date.fromisoformat(state["clock"]).isoformat() + "T" + h[key] for key in ("open", "close"))
            from datetime import datetime
            minutes = int((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60)
            payable = max(minutes - p["grace"], 0)
            blocks = value["paid_blocks"]
            assert blocks * p["block"] >= payable
            assert (blocks - 1) * p["block"] < payable or blocks == 0
        elif task["family"] == "stock_after_batch_reservations":
            stock = state["stock"][p["product_id"]]
            remaining = stock["quantity"] - stock["reserved"]
            for _ in range(p["batches"]):
                remaining -= p["batch_size"]
            assert value["remaining"] == max(remaining, 0)


def test_heldout_shipping_dates_and_policy_weeks_are_grounded_in_state(splits):
    for task in splits["recovery_test"]:
        p, state, value = task["oracle_parameters"], task["state"], task["goal"]["terminal"]["value"]
        if task["family"] == "shipping_eta_buffer":
            shifted = date.fromisoformat(value["promised_date"])
            assert (shifted - date.fromisoformat(state["shipping"][p["order_id"]]["eta"])).days == p["buffer"]
        elif task["family"] == "policy_full_weeks":
            assert value["weeks"] * 7 + value["extra_days"] == state["policies"][p["category"]]["days"]
            assert 0 <= value["extra_days"] < 7


def test_conjunctive_decisions_include_each_independent_failure(splits):
    tasks = _family(splits, "test", "product_afford_two_conditions")
    pairs = []
    for task in tasks:
        p = task["oracle_parameters"]
        product = task["state"]["products"][p["product_id"]]
        pairs.append((product["price"] * p["units"] <= p["cap"], product["category"] == p["requested_category"]))
    assert pairs == [(True, True), (False, True), (True, False), (True, True)]
    tasks = _family(splits, "recovery_test", "policy_opened_minimum", "clean")
    pairs = [(t["state"]["policies"][t["oracle_parameters"]["category"]]["opened_allowed"],
              t["state"]["policies"][t["oracle_parameters"]["category"]]["days"] >= t["oracle_parameters"]["minimum"])
             for t in tasks]
    assert set(pairs) == {(True, True), (True, False), (False, True), (False, False)}


@pytest.mark.parametrize("defect", ["goal", "trace", "pair_state", "pair_request", "schema", "inventory", "clock", "output_fields", "fault_location"])
def test_mutated_contract_or_reference_fails_validation(splits, defect):
    changed = deepcopy(splits)
    task = next(t for t in changed["train"] if t["recovery"]["condition"] == "fault")
    if defect == "goal":
        task["goal"]["terminal"]["value"] = {"made_up": 123}
        task["reference_trace"][-1] = deepcopy(task["goal"]["terminal"])
    elif defect == "trace":
        task["reference_trace"].pop(-2)
    elif defect == "pair_state":
        task["state"]["shipping"][task["oracle_parameters"]["order_id"]]["carrier"] = "另一物流"
    elif defect == "pair_request":
        task["user"] += " 改变配对问题。"
    elif defect == "schema":
        task["tools"]["get_stock"]["description"] = "改变规范"
    elif defect == "inventory":
        next(iter(task["state"]["stock"].values()))["reserved"] = 9999
    elif defect == "clock":
        task["state"]["clock"] = "2030-01-01"
    elif defect == "output_fields":
        task["output_fields"] = ["wrong_field"]
    else:
        plan = {"tool": "get_shipping", "arguments": {"order_id": task["oracle_parameters"]["order_id"]}}
        task["goal"]["required_calls"][-1] = plan
        task["state"]["fault_plan"] = [deepcopy(plan)]
    with pytest.raises(ValueError):
        validate_retry_dataset(changed)


@pytest.mark.parametrize("defect", ["skeleton", "normalized", "historical_normalized", "historical_group", "historical_skeleton"])
def test_independence_screens_reject_hidden_reuse(splits, defect):
    changed = deepcopy(splits)
    task = changed["test"][0]
    old = generate_remediation_dataset()["test"][0]
    if defect == "skeleton":
        task["skeleton"] = changed["train"][0]["skeleton"]
    elif defect == "normalized":
        task["user"] = changed["train"][0]["user"].replace(changed["train"][0]["request_id"], task["request_id"])
    elif defect == "historical_normalized":
        task["user"] = old["user"].replace(old["request_id"], task["request_id"])
    elif defect == "historical_group":
        task["group"] = old["group"]
    else:
        task["skeleton"] = old["skeleton"]
    with pytest.raises(ValueError, match="split/history"):
        validate_retry_dataset(changed)


def test_lexical_normalization_removes_opaque_identity_and_numbers():
    a = {"user": "R0123456789AB 查询X123456789ABC 苏州 图书 17.5"}
    b = {"user": "RABCDEF012345 查询X987654321ABC 厦门 数码 38"}
    assert normalized_request(a) == normalized_request(b)


def test_history_can_be_verified_on_another_host_without_silently_changing_it(tmp_path):
    source = json.loads(Path("data/manifests/remediation.json").read_text())
    for split, item in source["files"].items():
        item["path"] = str(tmp_path / "unavailable_server_artifact" / (split + ".jsonl"))
    manifest = tmp_path / "remediation.json"
    manifest.write_text(json.dumps(source))
    assert len(_historical_tasks(tmp_path)) == 1368
    source["files"]["test"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="Historical generator"):
        _historical_tasks(tmp_path)


def test_build_is_idempotent_and_never_overwrites_frozen_data(tmp_path):
    manifest = tmp_path / "manifests/retry.json"
    result = build_retry_dataset(tmp_path / "artifacts", manifest)
    paths = [manifest, *[Path(item["path"]) for item in result["files"].values()]]
    before = {p: p.read_bytes() for p in paths}
    assert build_retry_dataset(tmp_path / "artifacts", manifest) == result
    assert {p: p.read_bytes() for p in paths} == before
    test = Path(result["files"]["test"]["path"])
    test.write_bytes(test.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen dataset"):
        build_retry_dataset(tmp_path / "artifacts", manifest)
    assert manifest.read_bytes() == before[manifest]
