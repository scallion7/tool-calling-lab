"""Read-only diagnosis of output failures after observed required tool inputs.

These labels never replace execution success. A successful call only counts as
observed when it precedes the model's terminal/failed output in a strictly
earlier generation turn. No counterfactual answer or repaired JSON is scored.
"""
from collections import Counter

from .evaluation import equal, parse_action
from .sandbox import Sandbox

VERSION = "post-tool-diagnostics-v1"
RATE_NAMES = (
    "task_success_given_observed_inputs",
    "strict_format_failure_given_observed_inputs",
    "wrong_output_given_observed_inputs",
    "other_failure_given_observed_inputs",
)
STATUSES = ("ready", "not_ready", "unknown", "not_applicable")


def _counts(numerator, denominator):
    return {"numerator": int(numerator), "denominator": int(denominator),
            "rate": numerator / denominator if denominator else None}


def _output_subtypes(actual, expected):
    """Structural/type/value differences, including nested output contracts."""
    if equal(actual, expected):
        return set()
    if isinstance(actual, dict) and isinstance(expected, dict):
        labels = set()
        if expected.keys() - actual.keys():
            labels.add("missing_fields")
        if actual.keys() - expected.keys():
            labels.add("extra_fields")
        for key in actual.keys() & expected.keys():
            labels.update(_output_subtypes(actual[key], expected[key]))
        return labels
    if isinstance(actual, list) and isinstance(expected, list):
        labels = {"incorrect_values"} if len(actual) != len(expected) else set()
        for left, right in zip(actual, expected):
            labels.update(_output_subtypes(left, right))
        return labels
    numeric = lambda value: type(value) in (int, float)
    if type(actual) is not type(expected) and not (numeric(actual) and numeric(expected)):
        return {"incorrect_types"}
    return {"incorrect_values"}


def _call_matches(call, required):
    return (call["tool"] == required["tool"]
            and equal(call["arguments"], required["arguments"])
            and "error" not in call["result"])


def _complete_observations(required, calls, goal):
    ordered = goal.get("enforce_call_order") or goal.get("require_observation_between_calls")
    if not ordered:
        return all(any(_call_matches(call, item) for call in calls) for item in required)
    cursor, previous_turn = 0, -1
    for item in required:
        for index in range(cursor, len(calls)):
            call = calls[index]
            if (_call_matches(call, item)
                    and (not goal.get("require_observation_between_calls")
                         or call["turn"] > previous_turn)):
                cursor, previous_turn = index + 1, call["turn"]
                break
        else:
            return False
    return True


def post_tool_diagnostics(task, trajectory):
    """Diagnose one preserved trajectory without changing its recorded score.

    Missing evidence is explicitly unknown and has no conditional denominator.
    Contradictory evidence raises instead of producing a plausible diagnosis.
    With no terminal/failed output, only inputs available before the final
    emitted action can be called observed; a last call alone is insufficient.
    """
    if trajectory.get("task_id") != task["id"]:
        raise ValueError("Post-tool task ID mismatch")
    if type(trajectory.get("success")) is not bool:
        raise ValueError("Post-tool diagnosis requires recorded execution success")
    required = task["goal"]["required_calls"]
    result = {"task_id": task["id"], "eligible": bool(required),
              "status": "not_applicable" if not required else "unknown",
              "required_tool_observations_complete": None,
              "reason": "no_required_calls" if not required else "missing_action_evidence",
              "decision_action_index": None, "decision_generation_turn": None,
              "terminal_type": None, "outcome_given_observed_inputs": None,
              "wrong_output_subtypes": [],
              "rates": {name: _counts(0, 0) for name in RATE_NAMES}}
    if not required:
        return result
    actions, calls, turns = (trajectory.get(name) for name in ("actions", "calls", "action_turns"))
    if actions is None:
        return result
    if not isinstance(actions, list):
        raise ValueError("Invalid post-tool actions")
    if calls is None:
        result["reason"] = "missing_call_evidence"
        return result
    if not isinstance(calls, list):
        raise ValueError("Invalid post-tool calls")
    if turns is None:
        result["reason"] = "missing_turn_evidence"
        return result
    if (not isinstance(turns, list) or len(turns) != len(actions)
            or any(type(turn) is not int or turn < 0 for turn in turns)
            or any(left > right for left, right in zip(turns, turns[1:]))):
        raise ValueError("Invalid post-tool action-turn evidence")

    sandbox = Sandbox(task["state"], task["tools"])
    executed, terminal, decision_index, format_failure = [], None, None, False
    for index, raw in enumerate(actions[:task["max_actions"]]):
        decision_index = index
        try:
            action = parse_action(raw)
        except (ValueError, TypeError):
            # Context/budget sentinels are not malformed generated JSON.
            format_failure = raw not in ("CONTEXT_LIMIT", "ACTION_LIMIT")
            break
        if action["type"] != "call":
            terminal = action
            break
        executed.append({"tool": action["tool"], "arguments": action["arguments"],
                         "result": sandbox.call(action["tool"], action["arguments"]),
                         "action_index": index, "turn": turns[index]})
    preserved = [{key: call[key] for key in ("tool", "arguments", "result")} for call in executed]
    if not equal(preserved, calls):
        raise ValueError("Recorded calls disagree with executed pre-terminal evidence")
    expected = task["goal"]["terminal"]
    if trajectory["success"] and (format_failure or terminal is None or not equal(terminal, expected)):
        raise ValueError("Recorded success contradicts output evidence")
    result["terminal_type"] = terminal["type"] if terminal is not None else None
    result["decision_action_index"] = decision_index
    result["decision_generation_turn"] = turns[decision_index] if decision_index is not None else None
    observed = [call for call in executed if decision_index is not None
                and call["action_index"] < decision_index and call["turn"] < turns[decision_index]]
    ready = _complete_observations(required, observed, task["goal"])
    result.update(status="ready" if ready else "not_ready",
                  required_tool_observations_complete=ready,
                  reason="required_inputs_observed" if ready else "required_inputs_not_observed")
    if not ready:
        return result

    wrong_output = terminal is not None and not equal(terminal, expected)
    if wrong_output:
        if terminal["type"] != expected["type"]:
            result["wrong_output_subtypes"] = ["terminal_type"]
        elif terminal["type"] == "answer":
            result["wrong_output_subtypes"] = sorted(_output_subtypes(terminal["value"], expected["value"]))
        else:
            result["wrong_output_subtypes"] = ["incorrect_values"]
    if trajectory["success"]:
        outcome = "task_success"
    elif format_failure:
        outcome = "strict_format_failure"
    elif wrong_output:
        outcome = "wrong_output"
    else:
        outcome = "other_failure"
    result["outcome_given_observed_inputs"] = outcome
    result["rates"] = {name: _counts(name == outcome + "_given_observed_inputs", 1) for name in RATE_NAMES}
    return result


def summarize_post_tool_diagnostics(tasks, trajectories):
    """Aggregate with exact task coverage; no missing or repeated rows vanish."""
    tasks = list(tasks.values()) if isinstance(tasks, dict) else list(tasks)
    trajectories = list(trajectories)
    task_map = {task["id"]: task for task in tasks}
    row_ids = [row["task_id"] for row in trajectories]
    if (len(task_map) != len(tasks) or len(set(row_ids)) != len(row_ids)
            or set(row_ids) != set(task_map)):
        raise ValueError("Post-tool diagnostic task coverage mismatch")
    rows = [post_tool_diagnostics(task_map[row["task_id"]], row) for row in trajectories]
    statuses = Counter(row["status"] for row in rows)
    reasons = Counter(row["reason"] for row in rows)
    subtypes = Counter(label for row in rows for label in row["wrong_output_subtypes"])
    rates = {name: _counts(sum(row["rates"][name]["numerator"] for row in rows),
                           sum(row["rates"][name]["denominator"] for row in rows)) for name in RATE_NAMES}
    return {"version": VERSION, "tasks": len(rows), "eligible_tasks": sum(row["eligible"] for row in rows),
            "status_counts": {status: statuses[status] for status in STATUSES},
            "reason_counts": dict(sorted(reasons.items())), "rates": rates,
            "wrong_output_subtypes": {"denominator": rates["wrong_output_given_observed_inputs"]["numerator"],
                                      "counts": dict(sorted(subtypes.items()))},
            "definitions": {
                "ready": "All required successful tool results precede the first terminal/failed output (or last emitted action) in strictly earlier generation turns; task call-order/observation requirements also hold.",
                "unknown": "Missing action/call/turn evidence; excluded from conditional rates and explicitly counted.",
                "not_applicable": "No required tool calls; excluded from conditional rates.",
                "strict_format_failure": "An unrepaired output fails the existing action parser after inputs are observed; context/action budget sentinels are separate failures.",
                "wrong_output": "A parsed terminal differs from the frozen target; field/type/value subtypes may overlap and include nested structures.",
                "other_failure": "Observed-input task failed for another reason, including no terminal or an otherwise correct answer with an execution constraint violation.",
            },
            "interpretation": "Conditional diagnosis of preserved execution evidence, not a new success metric or a causal attribution to arithmetic. Recorded success/failure labels remain unchanged; readiness can differ from historical evaluator success."}
