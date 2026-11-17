import calendar
from copy import deepcopy
from datetime import date, datetime
import json
from pathlib import Path

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.prompt_data import (
    _historical_tasks, build_prompt_data, generate_prompt_dataset, validate_prompt_dataset,
)
from tool_calling_lab.protocol import initial_messages
from tool_calling_lab.retry_data import generate_retry_dataset
from tool_calling_lab.sandbox import SEEN_TOOLS


@pytest.fixture(scope="module")
def splits():
    return generate_prompt_dataset()


def _rows(splits, split, family, condition=None):
    return sorted((task for task in splits[split] if task["family"] == family
                   and (condition is None or task.get("recovery",{}).get("condition") == condition)),
                  key=lambda task:task["id"])


def test_coverage_reference_execution_and_known_fault_locations(splits):
    result = validate_prompt_dataset(splits)
    assert result["split_counts"] == {"dev":32,"test":48,"recovery_test":48}
    assert result["group_counts"] == {"dev":4,"test":8,"recovery_test":6}
    assert result["pair_counts"] == {"dev":16,"test":0,"recovery_test":24}
    assert result["historical_tasks_screened"] == 1864
    assert result["reference_validation"]["successes"] == 128
    assert result["reference_validation"]["controlled_recovery"]["recovery_given_exposure"] == {"numerator":40,"denominator":40}
    assert set(result["fault_tools"]["recovery_test"]) == set(SEEN_TOOLS)
    assert min(result["answer_diversity"].values()) >= 2


def test_deterministic_pairs_do_not_expose_fault_or_hidden_reference(splits):
    assert generate_prompt_dataset() == splits
    pairs = {}
    for rows in splits.values():
        for task in rows:
            if "recovery" in task:
                pairs.setdefault(task["recovery"]["pair_id"],{})[task["recovery"]["condition"]] = task
    for pair in pairs.values():
        for protocol in ("legacy","native"):
            assert initial_messages(pair["clean"],protocol) == initial_messages(pair["fault"],protocol)
            changed = deepcopy(pair["fault"])
            changed["goal"]["terminal"] = {"type":"answer","value":{"sentinel":"HIDDEN_ORACLE"}}
            changed["oracle_parameters"]["sentinel"] = "HIDDEN_PARAMETER"
            assert initial_messages(changed,protocol) == initial_messages(pair["fault"],protocol)


def test_dependent_retry_requires_observation_and_four_action_budget(splits):
    task = _rows(splits,"dev","order_policy_remaining","fault")[0]
    actions = reference_actions(task)
    assert len(actions) == 4
    assert actions[0]["tool"] == "get_order"
    assert actions[1] == actions[2] and actions[1]["tool"] == "get_policy"
    result = evaluate(task,actions,4,action_turns=[0,1,2,3])
    assert result["success"] and result["controlled_recovery"]["recovered"]
    assert not evaluate(task,actions,4,action_turns=[0,0,0,1])["success"]
    assert not evaluate(task,actions,3,action_turns=[0,1,2,3])["success"]


def test_normal_arithmetic_satisfies_budget_and_capacity_invariants(splits):
    for task in splits["test"]:
        p, state, answer = task["oracle_parameters"],task["state"],task["goal"]["terminal"]["value"]
        family = task["family"]
        if family == "product_budget_change":
            price = state["products"][p["product_id"]]["price"]
            assert answer["units"]*price + answer["change"] == p["budget"]
            assert 0 <= answer["change"] < price
        elif family == "stock_two_item_kits":
            availability = [state["stock"][p[key]]["quantity"]-state["stock"][p[key]]["reserved"]
                            for key in ("product_id","other_product_id")]
            required = [p["units_a"],p["units_b"]]
            assert all(answer["kits"]*needed <= available for available,needed in zip(availability,required))
            assert any((answer["kits"]+1)*needed > available for available,needed in zip(availability,required))
        elif family == "hours_last_entry":
            close = datetime.fromisoformat(state["clock"]+"T"+state["hours"][p["city"]]["close"])
            entry = datetime.fromisoformat(state["clock"]+"T"+answer["last_entry"])
            assert (close-entry).total_seconds() == p["lead_minutes"]*60
        elif family == "product_policy_late_fee":
            product = state["products"][p["product_id"]]
            days = state["policies"][product["category"]]["days"]
            assert answer["late_fee"] == sum(p["daily_fee"] for day in range(1,p["elapsed_days"]+1) if day > days)


def test_dev_ceiling_and_midpoint_use_explicit_rounding(splits):
    for task in splits["dev"]:
        p,state,answer = task["oracle_parameters"],task["state"],task["goal"]["terminal"]["value"]
        if task["family"] == "order_tax_ceiling":
            amount = state["orders"][p["order_id"]]["total"] * p["tax_percent"]
            assert (answer["tax"]-1)*100 < amount <= answer["tax"]*100
        elif task["family"] == "hours_midpoint":
            hours = state["hours"][p["city"]]
            start,end,mid = (datetime.fromisoformat(state["clock"]+"T"+value) for value in (hours["open"],hours["close"],answer["midpoint"]))
            assert 0 <= (end-mid).total_seconds()-(mid-start).total_seconds() < 120


def test_recovery_date_reference_and_transfer_conservation(splits):
    for task in splits["recovery_test"]:
        p,state,answer = task["oracle_parameters"],task["state"],task["goal"]["terminal"]["value"]
        if task["family"] == "shipping_eta_weekday":
            year,month,day = map(int,state["shipping"][p["order_id"]]["eta"].split("-"))
            assert answer["weekday"] == calendar.weekday(year,month,day)+1
        elif task["family"] == "policy_window_end":
            days = state["policies"][p["category"]]["days"]
            assert (date.fromisoformat(answer["last_date"])-date.fromisoformat(p["start_date"])).days+1 == days
        elif task["family"] == "stock_transfer_balance":
            stock = state["stock"][p["product_id"]]
            assert answer["reserved_after"]+answer["available_after"] == stock["quantity"]
            assert answer["reserved_after"]-stock["reserved"] == p["book"]-p["cancel"]
            assert min(answer.values()) >= 0
        elif task["family"] == "order_capped_refund":
            refund = answer["refund"]
            nominal = state["orders"][p["order_id"]]["total"]*p["percent"]
            assert refund <= p["cap"] and refund*100 <= nominal
            assert refund == p["cap"] or (refund+1)*100 > nominal


def test_decisions_cover_independently_failing_conjuncts(splits):
    cases = []
    for task in _rows(splits,"test","order_even_delivered"):
        order = task["state"]["orders"][task["oracle_parameters"]["order_id"]]
        cases.append((order["total"] % 2 == 0, order["status"] == "delivered"))
    assert set(cases) == {(True,True),(True,False),(False,True),(False,False)}
    cases = []
    for task in _rows(splits,"recovery_test","hours_appointment_fit","clean"):
        p = task["oracle_parameters"]
        hours = task["state"]["hours"][p["city"]]
        start,opening,closing = [datetime.fromisoformat(task["state"]["clock"]+"T"+v) for v in (p["start"],hours["open"],hours["close"])]
        cases.append((start >= opening, (closing-start).total_seconds() >= p["duration"]*60))
    assert set(cases) == {(True,True),(True,False),(False,True),(False,False)}


@pytest.mark.parametrize("defect",["goal","reference","pair_state","pair_request","fault","schema","inventory","clock","output_fields"])
def test_reference_contract_mutations_fail_closed(splits,defect):
    changed = deepcopy(splits)
    task = next(t for t in changed["dev"] if t["recovery"]["condition"] == "fault")
    if defect == "goal":
        task["goal"]["terminal"]["value"] = {"wrong":10}
        task["reference_trace"][-1] = deepcopy(task["goal"]["terminal"])
    elif defect == "reference":
        task["reference_trace"].pop(-2)
    elif defect == "pair_state":
        task["state"]["shipping"][task["oracle_parameters"]["order_id"]]["carrier"] = "另一物流"
    elif defect == "pair_request":
        task["user"] += "改变配对请求"
    elif defect == "fault":
        task["state"]["fault_plan"] = []
    elif defect == "schema":
        task["tools"].pop("get_stock")
    elif defect == "inventory":
        next(iter(task["state"]["stock"].values()))["reserved"] = -10
    elif defect == "clock":
        task["state"]["clock"] = "2026-12-01"
    else:
        task["output_fields"] = []
    with pytest.raises(ValueError):
        validate_prompt_dataset(changed)


@pytest.mark.parametrize("defect",["historical_skeleton","historical_group","historical_normalized","crosssplit_skeleton","crosssplit_normalized"])
def test_independence_screens_include_previously_analyzed_r4(splits,defect):
    changed = deepcopy(splits)
    task = changed["test"][0]
    other = generate_retry_dataset()["test"][0] if defect.startswith("historical") else changed["dev"][0]
    if defect.endswith("skeleton"):
        task["skeleton"] = other["skeleton"]
    elif defect.endswith("group"):
        task["group"] = other["group"]
    else:
        task["user"] = other["user"].replace(other["request_id"],task["request_id"])
    with pytest.raises(ValueError,match="split/history"):
        validate_prompt_dataset(changed)


def test_retry_history_works_off_host_and_rejects_changed_generator_hash(tmp_path):
    manifest = json.loads(Path("data/manifests/retry.json").read_text())
    for split,item in manifest["files"].items():
        item["path"] = str(tmp_path/"missing"/(split+".jsonl"))
    (tmp_path/"retry.json").write_text(json.dumps(manifest))
    assert len(_historical_tasks(tmp_path)) == 1864
    manifest["files"]["test"]["sha256"] = "0"*64
    (tmp_path/"retry.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="Historical retry generator"):
        _historical_tasks(tmp_path)


def test_builder_reuses_canonical_paths_and_refuses_changed_bytes(tmp_path):
    manifest = tmp_path/"manifests"/"prompt.json"
    result = build_prompt_data(tmp_path/"artifacts",manifest)
    paths = [manifest,*[Path(item["path"]) for item in result["files"].values()]]
    before = {p:p.read_bytes() for p in paths}
    assert build_prompt_data(tmp_path/"artifacts",manifest) == result
    assert {p:p.read_bytes() for p in paths} == before
    Path(result["files"]["test"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="frozen dataset"):
        build_prompt_data(tmp_path/"artifacts",manifest)
    assert manifest.read_bytes() == before[manifest]
