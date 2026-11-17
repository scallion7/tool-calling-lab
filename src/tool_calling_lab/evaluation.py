"""Execution evaluator. Gold state and goal never enter the model prompt."""
import json
import math
from collections import Counter

from .sandbox import Sandbox

EVALUATOR_VERSION = "execution-v1.1-numeric"
ORDERED_EVALUATOR_VERSION = "execution-v1.2-ordered"
OBSERVED_EVALUATOR_VERSION = "execution-v1.3-observed"
RECOVERY_EVALUATOR_VERSION = "execution-v1.4-controlled-recovery"


def evaluator_version(tasks):
    if any("recovery" in t or "fault_plan" in t["state"] for t in tasks):
        return RECOVERY_EVALUATOR_VERSION
    if any(t["goal"].get("require_observation_between_calls") for t in tasks):
        return OBSERVED_EVALUATOR_VERSION
    return ORDERED_EVALUATOR_VERSION if any(t["goal"].get("enforce_call_order") for t in tasks) else EVALUATOR_VERSION


def equal(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is bool and type(b) is bool and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (not isinstance(a, float) or math.isfinite(a)) and (not isinstance(b, float) or math.isfinite(b)) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def parse_action(raw):
    action = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    fields = {"call": {"type", "tool", "arguments"}, "clarify": {"type", "field"},
              "answer": {"type", "value"}}
    kind = action.get("type")
    if not isinstance(kind, str) or kind not in fields or set(action) != fields[kind]:
        raise ValueError("invalid action keys")
    if kind == "call" and (not isinstance(action["tool"], str) or not isinstance(action["arguments"], dict)):
        raise ValueError("invalid call")
    if kind == "clarify" and not isinstance(action["field"], str):
        raise ValueError("invalid clarification")
    return action


def evaluate(task, actions, max_actions=4, action_turns=None):
    if action_turns is not None and (
        len(action_turns) != len(actions)
        or any(type(t) is not int or t < 0 for t in action_turns)
        or any(a > b for a, b in zip(action_turns, action_turns[1:]))
    ):
        raise ValueError("Invalid action-turn evidence")
    sandbox = Sandbox(task["state"], task["tools"])
    calls, errors, call_indices = [], [], []
    terminal = None
    format_valid = True
    for action_index, raw in enumerate(actions[:max_actions]):
        if terminal is not None:
            errors.append("action_after_terminal")
            break
        try:
            action = parse_action(raw)
        except (ValueError, TypeError):
            format_valid = False
            errors.append("invalid_format")
            break
        if action["type"] == "call":
            result = sandbox.call(action["tool"], action["arguments"])
            calls.append({"tool": action["tool"], "arguments": action["arguments"], "result": result})
            call_indices.append(action_index)
            if "error" in result:
                errors.append(result["error"])
        else:
            terminal = action
    if len(actions) > max_actions:
        errors.append("action_limit")
    if terminal is None and len(actions) >= max_actions and "action_limit" not in errors:
        errors.append("action_limit")
    goal = task["goal"]
    matched = [any(c["tool"] == r["tool"] and equal(c["arguments"], r["arguments"])
                   and "error" not in c["result"] for c in calls) for r in goal["required_calls"]]
    if goal.get("enforce_call_order"):
        # Match a successful subsequence with distinct call evidence. Failed
        # attempts may be recovered, but a policy read before its order is not
        # evidence of following the requested order-dependent workflow.
        cursor = 0
        for required in goal["required_calls"]:
            for index in range(cursor, len(calls)):
                call = calls[index]
                if (call["tool"] == required["tool"] and equal(call["arguments"], required["arguments"])
                        and "error" not in call["result"]):
                    cursor = index + 1
                    break
            else:
                if all(matched):
                    errors.append("wrong_call_order")
                break
    if goal.get("require_observation_between_calls"):
        if action_turns is None:
            errors.append("missing_turn_evidence")
        else:
            cursor, previous_turn = 0, -1
            for required in goal["required_calls"]:
                for index in range(cursor, len(calls)):
                    call = calls[index]
                    turn = action_turns[call_indices[index]]
                    if (turn > previous_turn and call["tool"] == required["tool"]
                            and equal(call["arguments"], required["arguments"]) and "error" not in call["result"]):
                        cursor, previous_turn = index + 1, turn
                        break
                else:
                    if all(matched):
                        errors.append("wrong_observation_order")
                    break
    answer_ok = terminal is not None and equal(terminal, goal["terminal"])
    success = answer_ok and all(matched) and format_valid and not any(
        e in errors for e in ["action_limit", "action_after_terminal", "tool_not_allowed", "wrong_call_order",
                             "wrong_observation_order", "missing_turn_evidence"])
    if not goal["required_calls"] and calls:
        success = False
        errors.append("unnecessary_call")
    extra = len(calls) - sum(matched)
    if not success:
        if not errors:
            if goal["terminal"]["type"] == "clarify": errors.append("missing_clarification")
            elif not all(matched): errors.append("wrong_tool_or_arguments")
            else: errors.append("wrong_answer")
        failure = errors[0]
    else:
        failure = None
    result = {"task_id": task["id"], "group": task["group"], "family": task["family"],
            "success": success, "format_valid": format_valid, "failure": failure,
            "calls": calls, "call_count": len(calls), "unnecessary_calls": extra,
            "required_calls": len(matched), "matched_calls": sum(matched),
            "clarification_task": goal["terminal"]["type"] == "clarify",
            "clarification_correct": success and goal["terminal"]["type"] == "clarify",
            "errors": errors}
    if "recovery" in task or "fault_plan" in task["state"]:
        observed_retries = 0
        events = []
        for event in sandbox.fault_events:
            failed_call = event["call_index"]
            failed_turn = action_turns[call_indices[failed_call]] if action_turns is not None else None
            retry_index = None
            for index in range(failed_call + 1, len(calls)):
                call = calls[index]
                if (action_turns is not None
                        and action_turns[call_indices[index]] > failed_turn
                        and call["tool"] == event["tool"]
                        and equal(call["arguments"], event["arguments"])
                        and "error" not in call["result"]):
                    retry_index = index
                    observed_retries += 1
                    break
            events.append({**event, "action_index": call_indices[failed_call],
                           "generation_turn": failed_turn, "observed_retry_call_index": retry_index})
        metadata = task.get("recovery", {})
        result["controlled_recovery"] = {
            "pair_id": metadata.get("pair_id"), "condition": metadata.get("condition", "fault"),
            "planned": len(sandbox.fault_plan), "injected": len(events),
            "observed_retries": observed_retries,
            "recovered": bool(success and events and observed_retries == len(events)),
            "events": events,
        }
    return result


def summarize(results):
    n = len(results)
    required = sum(r["required_calls"] for r in results)
    calls = sum(r["call_count"] for r in results)
    clarification = sum(r["clarification_task"] for r in results)
    summary = {"tasks": n, "successes": sum(r["success"] for r in results),
            "task_success_rate": sum(r["success"] for r in results) / n if n else None,
            "format_valid_rate": sum(r["format_valid"] for r in results) / n if n else None,
            "required_call_recall": {"numerator": sum(r["matched_calls"] for r in results), "denominator": required},
            "clarification": {"numerator": sum(r["clarification_correct"] for r in results), "denominator": clarification},
            "unnecessary_calls": {"numerator": sum(r["unnecessary_calls"] for r in results), "denominator": calls},
            "mean_call_count": calls / n if n else None,
            "failures": dict(Counter(r["failure"] for r in results if r["failure"])),
            "by_family": {family: {"tasks": sum(r["family"] == family for r in results),
                                    "successes": sum(r["success"] for r in results if r["family"] == family)}
                          for family in sorted({r["family"] for r in results})}}
    recovery_rows = [r for r in results if "controlled_recovery" in r]
    if recovery_rows:
        evidence = [r["controlled_recovery"] for r in recovery_rows]
        pairs = {}
        for row in recovery_rows:
            item = row["controlled_recovery"]
            if item["pair_id"] is not None:
                conditions = pairs.setdefault(item["pair_id"], {})
                if item["condition"] in conditions:
                    raise ValueError("Duplicate controlled recovery pair condition")
                conditions[item["condition"]] = row["success"]
        differences = [int(conditions["fault"]) - int(conditions["clean"])
                       for conditions in pairs.values() if set(conditions) == {"clean", "fault"}]
        summary["controlled_recovery"] = {
            "tasks": len(recovery_rows),
            "planned_faults": sum(e["planned"] for e in evidence),
            "injected_faults": sum(e["injected"] for e in evidence),
            "recovery_given_exposure": {"numerator": sum(e["recovered"] for e in evidence),
                                       "denominator": sum(e["injected"] > 0 for e in evidence)},
            "fault_assignment_success": {
                "numerator": sum(r["success"] for r in recovery_rows if r["controlled_recovery"]["condition"] == "fault"),
                "denominator": sum(e["condition"] == "fault" for e in evidence)},
            "clean_assignment_success": {
                "numerator": sum(r["success"] for r in recovery_rows if r["controlled_recovery"]["condition"] == "clean"),
                "denominator": sum(e["condition"] == "clean" for e in evidence)},
            "complete_pairs": len(differences),
            "mean_paired_success_difference": sum(differences) / len(differences) if differences else None,
        }
    return summary
