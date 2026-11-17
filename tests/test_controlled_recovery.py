from copy import deepcopy
import json

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate, evaluator_version, summarize, RECOVERY_EVALUATOR_VERSION
from tool_calling_lab.protocol import execute_model_turn, initial_messages, encode_json
from tool_calling_lab.recovery import generate_recovery_tasks, validate_recovery_tasks
from tool_calling_lab.sandbox import Sandbox, SEEN_TOOLS


def pair(family="product_public_summary", number="000"):
    tasks = generate_recovery_tasks()
    return {t["recovery"]["condition"]: t for t in tasks
            if t["family"] == family and t["recovery"]["pair_id"].endswith(number)}


def test_fault_is_once_per_fresh_episode_and_never_mutates_source():
    task = pair()["fault"]
    before = deepcopy(task)
    call = task["goal"]["required_calls"][0]
    env = Sandbox(task["state"], task["tools"])
    first = env.call(call["tool"], call["arguments"])
    assert first == {"error": "transient_error", "retryable": True, "retry_same_arguments": True}
    actual = env.call(call["tool"], call["arguments"])
    assert "error" not in actual
    actual["price"] = -1
    assert env.call(call["tool"], call["arguments"])["price"] > 0
    assert len(env.fault_events) == 1 and env.fault_events[0]["call_index"] == 0
    assert Sandbox(task["state"], task["tools"]).call(call["tool"], call["arguments"]) == first
    assert task == before


@pytest.mark.parametrize("tool,args,error", [
    ("delete_order", {}, "tool_not_allowed"),
    ("get_product", {}, "invalid_arguments"),
    ("get_product", {"product_id": 123}, "invalid_arguments"),
    ("get_product", {"product_id": "missing"}, "not_found"),
])
def test_invalid_attempts_do_not_consume_fault(tool, args, error):
    task = pair()["fault"]
    env = Sandbox(task["state"], task["tools"])
    assert env.call(tool, args)["error"] == error
    assert not env.fault_events
    call = task["goal"]["required_calls"][0]
    assert env.call(call["tool"], call["arguments"])["error"] == "transient_error"
    assert env.fault_events[0]["call_index"] == 1


def test_valid_other_arguments_do_not_consume_target_fault():
    task = pair()["fault"]
    task["state"]["products"]["other"] = {"name": "other", "price": 4}
    env = Sandbox(task["state"], task["tools"])
    assert env.call("get_product", {"product_id": "other"}) == {"name": "other", "price": 4}
    assert not env.fault_events
    call = task["goal"]["required_calls"][0]
    assert env.call(call["tool"], call["arguments"])["error"] == "transient_error"


@pytest.mark.parametrize("plan", [None, {}, ["bad"], [{"tool": "unknown", "arguments": {}}],
                                [{"tool": "get_order", "arguments": {}, "count": 2}],
                                [{"tool": "get_order", "arguments": {}}] * 2])
def test_invalid_fault_plans_rejected(plan):
    with pytest.raises(ValueError):
        Sandbox({"fault_plan": plan}, SEEN_TOOLS)


def test_observed_retry_is_required_for_recovery_metric():
    task = pair()["fault"]
    actions = reference_actions(task)
    outcome = evaluate(task, actions, action_turns=[0, 1, 2])
    assert outcome["success"]
    evidence = outcome["controlled_recovery"]
    assert evidence["planned"] == evidence["injected"] == evidence["observed_retries"] == 1
    assert evidence["recovered"]
    assert evidence["events"][0]["observed_retry_call_index"] == 1
    assert evidence["events"][0]["generation_turn"] == 0
    for turns in (None, [0, 0, 1]):
        result = evaluate(task, actions, action_turns=turns)
        # A correct business outcome alone is not evidence of reacting to error.
        assert result["success"]
        assert not result["controlled_recovery"]["recovered"]
        assert result["controlled_recovery"]["observed_retries"] == 0


def test_same_turn_native_multi_calls_are_not_observed_recovery():
    task = pair()["fault"]
    call = task["goal"]["required_calls"][0]
    raw = "<tool_call>" + json.dumps({"name": call["tool"], "arguments": call["arguments"]}) + "</tool_call>"
    env = Sandbox(task["state"], task["tools"])
    actions, turns, messages = [], [], initial_messages(task, "native_multi")
    assert execute_model_turn(raw + raw, "native_multi", actions, turns, messages, env, 0, 4)
    assert not execute_model_turn(encode_json(task["goal"]["terminal"]), "native_multi", actions, turns, messages, env, 1, 4)
    assert turns == [0, 0, 1]
    result = evaluate(task, actions, action_turns=turns)
    assert result["success"]
    assert result["controlled_recovery"]["injected"] == 1
    assert not result["controlled_recovery"]["recovered"]


def test_no_tool_attempt_or_no_successful_retry_never_counts_as_recovered():
    task = pair()["fault"]
    actions = reference_actions(task)
    for selected, turns in (([actions[-1]], [0]), ([actions[0], actions[-1]], [0, 1])):
        result = evaluate(task, selected, action_turns=turns)
        assert not result["success"]
        assert not result["controlled_recovery"]["recovered"]
    assert evaluate(task, [actions[-1]], action_turns=[0])["controlled_recovery"]["injected"] == 0


def test_pair_summary_keeps_assignment_and_exposure_denominators_distinct():
    tasks = pair()
    clean = evaluate(tasks["clean"], reference_actions(tasks["clean"]), action_turns=[0, 1])
    no_attempt = evaluate(tasks["fault"], [tasks["fault"]["goal"]["terminal"]], action_turns=[0])
    stats = summarize([clean, no_attempt])["controlled_recovery"]
    assert stats["planned_faults"] == 1 and stats["injected_faults"] == 0
    assert stats["recovery_given_exposure"] == {"numerator": 0, "denominator": 0}
    assert stats["fault_assignment_success"] == {"numerator": 0, "denominator": 1}
    assert stats["clean_assignment_success"] == {"numerator": 1, "denominator": 1}
    assert stats["complete_pairs"] == 1 and stats["mean_paired_success_difference"] == -1
    recovered = evaluate(tasks["fault"], reference_actions(tasks["fault"]), action_turns=[0, 1, 2])
    assert summarize([clean, recovered])["controlled_recovery"]["recovery_given_exposure"] == {"numerator": 1, "denominator": 1}
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([clean, clean])


def test_recovery_pairs_are_blinded_and_references_pass():
    tasks = generate_recovery_tasks()
    assert tasks == generate_recovery_tasks()
    stats = validate_recovery_tasks(tasks)
    assert stats["tasks"] == 24 and stats["pairs"] == 12 and stats["groups"] == 3
    assert stats["reference_validation"]["successes"] == 24
    assert stats["reference_validation"]["controlled_recovery"]["injected_faults"] == 12
    assert evaluator_version(tasks) == RECOVERY_EVALUATOR_VERSION
    for task in tasks:
        assert not any(marker in task["user"] for marker in ("fault", "clean", "transient_error", "重试"))


def test_oracle_and_pair_mismatch_are_rejected():
    tasks = generate_recovery_tasks()
    changed = deepcopy(tasks)
    changed[0]["goal"]["terminal"]["value"][changed[0]["quality_checks"]["variable_answer_field"]] = -999
    with pytest.raises(AssertionError, match="oracle"):
        validate_recovery_tasks(changed)
    with pytest.raises(AssertionError, match="incomplete"):
        validate_recovery_tasks(tasks[:-1])


def test_reference_trace_is_copied_and_checked():
    task = pair()["fault"]
    trace = reference_actions(task)
    trace[0]["arguments"].clear()
    assert task["reference_trace"][0]["arguments"]
    task["reference_trace"] = []
    with pytest.raises(ValueError, match="reference trace"):
        reference_actions(task)


def test_historical_tasks_get_no_new_result_or_summary_fields():
    task = generate()["dev"][0]
    result = evaluate(task, reference_actions(task))
    assert "controlled_recovery" not in result
    assert "controlled_recovery" not in summarize([result])
