from copy import deepcopy
import pytest
from tool_calling_lab.sandbox import Sandbox, SEEN_TOOLS
from tool_calling_lab.evaluation import equal, evaluate


@pytest.fixture
def task():
    return {"id": "t", "group": "g", "family": "shipping", "state": {
        "shipping": {"O1": {"status": "in_transit"}}}, "tools": SEEN_TOOLS,
        "goal": {"required_calls": [{"tool": "get_shipping", "arguments": {"order_id": "O1"}}],
                 "terminal": {"type": "answer", "value": {"status": "in_transit"}}}}


def test_reference_and_state_isolation(task):
    state = deepcopy(task["state"])
    env = Sandbox(state, SEEN_TOOLS)
    output = env.call("get_shipping", {"order_id": "O1"})
    output["status"] = "corrupted"
    assert env.call("get_shipping", {"order_id": "O1"})["status"] == "in_transit"
    assert task["state"] == state
    actions = [{"type": "call", **task["goal"]["required_calls"][0]}, task["goal"]["terminal"]]
    assert evaluate(task, actions)["success"]


def test_no_gold_answer_without_execution(task):
    assert not evaluate(task, [task["goal"]["terminal"]])["success"]


@pytest.mark.parametrize("arguments", [{}, {"order_id": 1}, {"order_id": "O1", "extra": "x"}])
def test_bad_arguments(task, arguments):
    assert Sandbox(task["state"], SEEN_TOOLS).call("get_shipping", arguments) == {"error": "invalid_arguments"}


def test_wrong_tool_and_unknown_id(task):
    assert Sandbox(task["state"], SEEN_TOOLS).call("delete_order", {})["error"] == "tool_not_allowed"
    result = evaluate(task, [{"type": "call", "tool": "get_shipping", "arguments": {"order_id": "O2"}}, task["goal"]["terminal"]])
    assert not result["success"] and result["failure"] == "not_found"


def test_recovery_and_terminal_limits(task):
    good = {"type": "call", **task["goal"]["required_calls"][0]}
    bad = {"type": "call", "tool": "get_shipping", "arguments": {"order_id": "bad"}}
    assert evaluate(task, [bad, good, task["goal"]["terminal"]])["success"]
    assert evaluate(task, [good, good, task["goal"]["terminal"]])["unnecessary_calls"] == 1
    forbidden = {"type": "call", "tool": "delete_order", "arguments": {}}
    assert not evaluate(task, [forbidden, good, task["goal"]["terminal"]])["success"]
    assert not evaluate(task, [good, task["goal"]["terminal"], good])["success"]
    assert not evaluate(task, [good] * 4 + [task["goal"]["terminal"]])["success"]


def test_missing_parameter_and_no_tool(task):
    task["goal"] = {"required_calls": [], "terminal": {"type": "clarify", "field": "order_id"}}
    assert evaluate(task, [task["goal"]["terminal"]])["success"]
    assert not evaluate(task, [{"type": "answer", "value": "请给我信息"}])["success"]
    task["goal"]["terminal"] = {"type": "answer", "value": {"message": "你好"}}
    assert evaluate(task, [task["goal"]["terminal"]])["success"]
    assert not evaluate(task, [{"type": "call", "tool": "get_shipping", "arguments": {"order_id": "O1"}}, task["goal"]["terminal"]])["success"]


@pytest.mark.parametrize("raw", ['```json\n{}\n```', '[]', '{', '{"type":"answer","value":1,"extra":2}'])
def test_invalid_format(task, raw):
    assert not evaluate(task, [raw])["format_valid"]


def test_numeric_equivalence_without_boolean_coercion():
    assert equal({"total": 144}, {"total": 144.0})
    assert not equal({"eligible": True}, {"eligible": 1})
    assert not equal(144, "144")
    assert not equal(float("nan"), float("nan"))


def test_integer_calculator_is_pure_and_requires_real_integers():
    from tool_calling_lab.sandbox import INTEGER_CALCULATOR

    tool = INTEGER_CALCULATOR["name"]
    env = Sandbox({}, {tool: INTEGER_CALCULATOR})
    assert env.call(tool, {"operation": "add", "left": 7, "right": -9}) == {"result": -2}
    assert env.call(tool, {"operation": "subtract", "left": 7, "right": 9}) == {"result": -2}
    assert env.call(tool, {"operation": "multiply", "left": 7003, "right": 991}) == {"result": 6939973}
    assert env.call(tool, {"operation": "subtract", "left": True, "right": 9}) == {"error": "invalid_arguments"}
    assert env.call(tool, {"operation": "divide", "left": 7, "right": 9}) == {"error": "invalid_arguments"}
    assert env.call(tool, {"operation": "add", "left": 7, "right": 9.0}) == {"error": "invalid_arguments"}
    assert not env.state
