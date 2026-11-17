from copy import deepcopy

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.post_tool_diagnostics import post_tool_diagnostics, summarize_post_tool_diagnostics
from tool_calling_lab.protocol import apply_generation_failure
from tool_calling_lab.recovery import generate_recovery_tasks


@pytest.fixture
def task():
    return deepcopy(next(t for t in generate_recovery_tasks()
                         if t["family"] == "stock_safety_margin" and t["recovery"]["condition"] == "clean"))


def row(task, actions=None, turns=None):
    actions = reference_actions(task) if actions is None else actions
    turns = list(range(len(actions))) if turns is None else turns
    return {**apply_generation_failure(evaluate(task, actions, task["max_actions"], action_turns=turns), actions),
            "actions": actions, "action_turns": turns}


def test_correct_observed_inputs_and_answer(task):
    original = row(task)
    preserved = deepcopy(original)
    result = post_tool_diagnostics(task, original)
    assert result["status"] == "ready" and result["required_tool_observations_complete"] is True
    assert result["outcome_given_observed_inputs"] == "task_success"
    assert result["rates"]["task_success_given_observed_inputs"] == {"numerator": 1, "denominator": 1, "rate": 1}
    assert original == preserved


def test_error_only_does_not_make_inputs_observed_but_successful_retry_does(task):
    task["state"]["fault_plan"] = deepcopy(task["goal"]["required_calls"])
    actions = reference_actions(task)
    failure = post_tool_diagnostics(task, row(task, actions))
    assert failure["status"] == "not_ready"
    assert all(rate["denominator"] == 0 for rate in failure["rates"].values())
    retry = [actions[0], actions[0], actions[-1]]
    success = post_tool_diagnostics(task, row(task, retry))
    assert success["status"] == "ready"
    assert success["rates"]["task_success_given_observed_inputs"]["numerator"] == 1


def test_wrong_tool_arguments_not_found_are_not_successful_observations(task):
    actions = reference_actions(task)
    actions[0]["arguments"]["product_id"] = "missing"
    result = post_tool_diagnostics(task, row(task, actions))
    assert result["status"] == "not_ready"


def test_post_terminal_calls_never_supply_evidence(task):
    actions = reference_actions(task)
    result = post_tool_diagnostics(task, row(task, list(reversed(actions))))
    assert result["status"] == "not_ready"
    assert result["decision_action_index"] == 0
    forged = row(task, list(reversed(actions)))
    forged["calls"] = row(task)["calls"]
    with pytest.raises(ValueError, match="pre-terminal"):
        post_tool_diagnostics(task, forged)


def test_same_turn_call_answer_has_no_observed_inputs_even_if_old_score_succeeds(task):
    preserved = row(task, turns=[0, 0])
    assert preserved["success"]
    assert post_tool_diagnostics(task, preserved)["status"] == "not_ready"


@pytest.mark.parametrize("missing,reason", [("action_turns", "missing_turn_evidence"),
                                            ("calls", "missing_call_evidence"),
                                            ("actions", "missing_action_evidence")])
def test_missing_evidence_remains_explicitly_unknown(task, missing, reason):
    preserved = row(task)
    del preserved[missing]
    result = post_tool_diagnostics(task, preserved)
    assert result["status"] == "unknown"
    assert result["required_tool_observations_complete"] is None
    assert result["reason"] == reason
    assert result["rates"]["task_success_given_observed_inputs"]["rate"] is None


@pytest.mark.parametrize("turns", [[0], [0, False], [1, 0], [0, -1]])
def test_contradictory_chronology_fails_closed(task, turns):
    preserved = row(task)
    preserved["action_turns"] = turns
    with pytest.raises(ValueError, match="action-turn"):
        post_tool_diagnostics(task, preserved)


def test_order_and_observed_dependency_are_respected():
    task = deepcopy(next(t for t in generate()["dev"] if t["family"] == "returns"))
    task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    actions = reference_actions(task)
    assert post_tool_diagnostics(task, row(task))["status"] == "ready"
    assert post_tool_diagnostics(task, row(task, turns=[0, 0, 1]))["status"] == "not_ready"
    assert post_tool_diagnostics(task, row(task, [actions[1], actions[0], actions[2]]))["status"] == "not_ready"
    # An early guessed lookup is superseded by a later observed lookup.
    repeated = [actions[0], actions[1], actions[1], actions[2]]
    assert post_tool_diagnostics(task, row(task, repeated, [0, 0, 1, 2]))["status"] == "ready"


@pytest.mark.parametrize("mutation,expected", [("value", "incorrect_values"), ("type", "incorrect_types"),
                                               ("extra", "extra_fields"), ("missing", "missing_fields")])
def test_parsed_wrong_output_separates_contract_types_and_values(task, mutation, expected):
    actions = reference_actions(task)
    value = actions[-1]["value"]
    key = next(iter(value))
    if mutation == "value":
        value[key] += 100
    elif mutation == "type":
        value[key] = str(value[key])
    elif mutation == "extra":
        value["extra"] = True
    else:
        del value[key]
    result = post_tool_diagnostics(task, row(task, actions))
    assert result["status"] == "ready" and result["outcome_given_observed_inputs"] == "wrong_output"
    assert result["wrong_output_subtypes"] == [expected]
    assert result["rates"]["strict_format_failure_given_observed_inputs"]["numerator"] == 0


def test_nested_fields_and_bool_numeric_distinction(task):
    task["goal"]["terminal"]["value"] = {"nested": {"number": 1, "flag": True}}
    task["reference_trace"][-1] = deepcopy(task["goal"]["terminal"])
    actions = reference_actions(task)
    actions[-1]["value"] = {"nested": {"number": 1.0, "flag": 1, "extra": "x"}}
    result = post_tool_diagnostics(task, row(task, actions))
    assert result["wrong_output_subtypes"] == ["extra_fields", "incorrect_types"]


def test_malformed_output_is_not_repaired_or_given_value_subtypes(task):
    actions = reference_actions(task)
    actions[-1] = '{"type":"answer","value":{"available":1}} trailing'
    result = post_tool_diagnostics(task, row(task, actions))
    assert result["status"] == "ready"
    assert result["outcome_given_observed_inputs"] == "strict_format_failure"
    assert result["wrong_output_subtypes"] == []


@pytest.mark.parametrize("sentinel", ["ACTION_LIMIT", "CONTEXT_LIMIT"])
def test_budget_and_context_failures_are_not_json_failures(task, sentinel):
    actions = reference_actions(task)
    actions[-1] = sentinel
    result = post_tool_diagnostics(task, row(task, actions))
    assert result["status"] == "ready" and result["outcome_given_observed_inputs"] == "other_failure"


def test_last_call_without_following_model_turn_is_not_yet_observed(task):
    actions = reference_actions(task)[:1]
    assert post_tool_diagnostics(task, row(task, actions))["status"] == "not_ready"


def test_no_tool_tasks_are_separately_ineligible():
    task = next(t for t in generate()["dev"] if t["family"] == "no_tool")
    result = post_tool_diagnostics(task, row(task))
    assert result["status"] == "not_applicable" and not result["eligible"]
    assert result["required_tool_observations_complete"] is None


def test_false_recorded_success_and_fabricated_tool_result_are_rejected(task):
    preserved = row(task)
    preserved["calls"][0]["result"]["quantity"] += 1
    with pytest.raises(ValueError, match="calls disagree"):
        post_tool_diagnostics(task, preserved)
    actions = reference_actions(task)
    actions[-1]["value"]["available"] += 1
    preserved = row(task, actions)
    preserved["success"] = True
    with pytest.raises(ValueError, match="success contradicts"):
        post_tool_diagnostics(task, preserved)


def test_summary_keeps_unknown_nonready_and_no_tool_denominators(task):
    tasks, trajectories = [], []
    for i in range(3):
        item = deepcopy(task)
        item["id"] = f"t{i}"
        tasks.append(item)
        trajectories.append(row(item))
    del trajectories[1]["action_turns"]
    trajectories[2] = row(tasks[2], [tasks[2]["goal"]["terminal"]])
    no_tool = next(t for t in generate()["dev"] if t["family"] == "no_tool")
    tasks.append(no_tool)
    trajectories.append(row(no_tool))
    result = summarize_post_tool_diagnostics(tasks, trajectories)
    assert result["tasks"] == 4 and result["eligible_tasks"] == 3
    assert result["status_counts"] == {"ready": 1, "not_ready": 1, "unknown": 1, "not_applicable": 1}
    assert result["rates"]["task_success_given_observed_inputs"] == {"numerator": 1, "denominator": 1, "rate": 1}
    for invalid in (trajectories[:-1], trajectories + [trajectories[0]]):
        with pytest.raises(ValueError, match="coverage"):
            summarize_post_tool_diagnostics(tasks, invalid)
