from copy import deepcopy

import pytest

from tool_calling_lab.expanded_tools import EXPANDED_TOOLS
from tool_calling_lab.sandbox import Sandbox, SEEN_TOOLS


def test_filter_independent_boundary_oracle_and_state_isolation():
    state = {"analytics_inventory": [
        {"product_id": "B", "category": "图书", "quantity": 5, "price": 40},
        {"product_id": "A", "category": "图书", "quantity": 8, "price": 20},
        {"product_id": "C", "category": "图书", "quantity": 4, "price": 40},
        {"product_id": "D", "category": "图书", "quantity": 5, "price": 41},
        {"product_id": "E", "category": "玩具", "quantity": 5, "price": 40}]}
    original = deepcopy(state)
    env = Sandbox(state, EXPANDED_TOOLS)
    arguments = {"category": "图书", "min_quantity": 5, "max_price": 40}
    result = env.call("filter_inventory", arguments)
    assert result == {"product_ids": ["A", "B"], "count": 2}
    result["product_ids"].append("CORRUPTION")
    assert env.call("filter_inventory", arguments) == {"product_ids": ["A", "B"], "count": 2}
    assert state == original
    assert env.call("filter_inventory", {**arguments, "max_price": 19}) == {"product_ids": [], "count": 0}
    assert Sandbox(state, SEEN_TOOLS).call("filter_inventory", arguments) == {"error": "tool_not_allowed"}


def test_aggregation_independent_hand_calculation():
    env = Sandbox({"analytics_orders": [
        {"order_id": "a", "status": "delivered", "total": 20},
        {"order_id": "b", "status": "delivered", "total": 80},
        {"order_id": "c", "status": "in_transit", "total": 70},
        {"order_id": "d", "status": "delivered", "total": 19}]}, EXPANDED_TOOLS)
    assert env.call("aggregate_orders", {"status": "delivered", "minimum_total": 20}) == {"count": 2, "total": 100}
    assert env.call("aggregate_orders", {"status": "all", "minimum_total": 20}) == {"count": 3, "total": 170}
    assert env.call("aggregate_orders", {"status": "in_transit", "minimum_total": 71}) == {"count": 0, "total": 0}


@pytest.mark.parametrize("value,source,destination,expected", [
    (1, "kg", "g", 1000), (250, "cm", "m", 2.5), (500, "g", "kg", 0.5),
    (1.25, "m", "cm", 125), (0, "cm", "m", 0), (2, "m", "m", 2)])
def test_conversion_hand_calculated_results(value, source, destination, expected):
    env = Sandbox({}, EXPANDED_TOOLS)
    assert env.call("convert_measurement", {"value": value, "from_unit": source, "to_unit": destination}) == {
        "value": expected, "unit": destination}


@pytest.mark.parametrize("bad", [True, False, "1", None, [], float("nan"), float("inf"), -1, 10**400])
def test_conversion_rejects_non_numeric_non_finite_and_out_of_range_values(bad):
    assert Sandbox({}, EXPANDED_TOOLS).call("convert_measurement", {
        "value": bad, "from_unit": "cm", "to_unit": "m"}) == {"error": "invalid_arguments"}


def test_new_tools_reject_wrong_keys_types_enums_and_dimensions():
    env = Sandbox({}, EXPANDED_TOOLS)
    for quantity in [True, 1.5, "1", -1, float("inf"), float("nan")]:
        assert env.call("filter_inventory", {"category": "图书", "min_quantity": quantity, "max_price": 10}) == {
            "error": "invalid_arguments"}
    assert env.call("filter_inventory", {"category": "图书", "min_quantity": 1}) == {"error": "invalid_arguments"}
    assert env.call("aggregate_orders", {"status": "cancelled", "minimum_total": 0}) == {"error": "invalid_arguments"}
    assert env.call("aggregate_orders", {"status": "all", "minimum_total": 0, "extra": 1}) == {"error": "invalid_arguments"}
    assert env.call("convert_measurement", {"value": 1, "from_unit": "cm", "to_unit": "kg"}) == {"error": "incompatible_units"}


def test_schema_integer_accepts_integral_floats_without_boolean_coercion():
    env = Sandbox({"analytics_inventory": [
        {"product_id": "A", "category": "图书", "quantity": 5, "price": 10}]}, EXPANDED_TOOLS)
    for minimum in [5, 5.0]:
        assert env.call("filter_inventory", {"category": "图书", "min_quantity": minimum, "max_price": 10}) == {
            "product_ids": ["A"], "count": 1}


def test_original_lookup_rules_and_results_are_unchanged():
    env = Sandbox({"orders": {"O1": {"total": 17}}}, SEEN_TOOLS)
    assert env.call("get_order", {"order_id": "O1"}) == {"total": 17}
    assert env.call("get_order", {"order_id": 1}) == {"error": "invalid_arguments"}
