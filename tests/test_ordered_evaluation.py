from copy import deepcopy

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import EVALUATOR_VERSION, ORDERED_EVALUATOR_VERSION, equal, evaluate, evaluator_version


def test_order_constraint_rejects_reverse_and_allows_recovery():
    task = deepcopy(next(t for t in generate()["test"] if t["family"] == "returns"))
    actions = reference_actions(task)
    reverse = [actions[1], actions[0], actions[2]]
    assert evaluate(task, reverse)["success"]  # Historical task semantics are unchanged.
    assert evaluator_version([task]) == EVALUATOR_VERSION
    task["goal"]["enforce_call_order"] = True
    assert evaluator_version([task]) == ORDERED_EVALUATOR_VERSION
    assert evaluate(task, actions)["success"]
    assert evaluate(task, reverse)["failure"] == "wrong_call_order"
    bad = {"type": "call", "tool": "get_order", "arguments": {"order_id": "missing"}}
    assert evaluate(task, [bad] + actions)["success"]


def test_large_integer_answer_is_scored_instead_of_crashing():
    assert equal(10**400, 10**400)
    assert not equal(10**400, 6)
    task = next(t for t in generate()["dev"] if t["family"] == "no_tool")
    assert not evaluate(task, [{"type": "answer", "value": {"sum": 10**400}}])["success"]
