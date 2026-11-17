from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.diagnostics import call_diagnostics
from tool_calling_lab.evaluation import evaluate


def test_wrong_argument_is_separate_from_tool_choice_and_recovery():
    task = next(t for t in generate()["dev"] if t["family"] == "get_order")
    reference = reference_actions(task)
    bad = {"type": "call", "tool": "get_order", "arguments": {"order_id": "missing"}}
    result = evaluate(task, [bad] + reference)
    assert result["success"]
    metrics = call_diagnostics(task, result)
    assert metrics["required_tool_name_recall"] == {"numerator": 1, "denominator": 1}
    assert metrics["argument_accuracy_given_relevant_tool"] == {"numerator": 1, "denominator": 2}
    assert metrics["recovery_after_tool_error"] == {"numerator": 1, "denominator": 1}


def test_no_call_tasks_have_no_argument_denominator():
    task = next(t for t in generate()["dev"] if t["family"] == "no_tool")
    actions = [{"type": "call", "tool": "get_order", "arguments": {"order_id": "missing"}}, task["goal"]["terminal"]]
    metrics = call_diagnostics(task, evaluate(task, actions))
    assert metrics["argument_accuracy_given_relevant_tool"] == {"numerator": 0, "denominator": 0}
    assert metrics["recovery_after_tool_error"] == {"numerator": 0, "denominator": 1}
    assert metrics["unneeded_call_task_rate"] == {"numerator": 1, "denominator": 1}
