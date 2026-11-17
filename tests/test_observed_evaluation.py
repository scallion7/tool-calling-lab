from copy import deepcopy

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate, evaluator_version, OBSERVED_EVALUATOR_VERSION


def dependent_task():
    task = deepcopy(next(t for t in generate()["dev"] if t["family"] == "returns"))
    task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    return task


def test_same_turn_guess_is_not_observed_dependency():
    task = dependent_task()
    actions = reference_actions(task)
    assert evaluator_version([task]) == OBSERVED_EVALUATOR_VERSION
    assert evaluate(task, actions, action_turns=[0, 1, 2])["success"]
    assert evaluate(task, actions, action_turns=[0, 0, 1])["failure"] == "wrong_observation_order"
    assert evaluate(task, actions)["failure"] == "missing_turn_evidence"
    # A repeated policy lookup after observing the order supplies valid evidence.
    recovered = [actions[0], actions[1], actions[1], actions[2]]
    assert evaluate(task, recovered, action_turns=[0, 0, 1, 2])["success"]


@pytest.mark.parametrize("turns", [[0, 1], [1, 0, 2], [0, False, 2], [0, -1, 2]])
def test_invalid_turn_metadata_fails_closed(turns):
    task = dependent_task()
    with pytest.raises(ValueError, match="action-turn"):
        evaluate(task, reference_actions(task), action_turns=turns)


def test_historical_tasks_do_not_require_new_evidence():
    task = next(t for t in generate()["dev"] if t["family"] == "returns")
    assert evaluate(task, reference_actions(task))["success"]
