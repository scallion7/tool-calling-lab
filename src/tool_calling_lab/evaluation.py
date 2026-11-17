"""Execution evaluator. Gold state and goal never enter the model prompt."""
import json
import math
from collections import Counter

from .sandbox import Sandbox

EVALUATOR_VERSION = "execution-v1.1-numeric"
ORDERED_EVALUATOR_VERSION = "execution-v1.2-ordered"


def evaluator_version(tasks):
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


def evaluate(task, actions, max_actions=4):
    sandbox = Sandbox(task["state"], task["tools"])
    calls, errors = [], []
    terminal = None
    format_valid = True
    for raw in actions[:max_actions]:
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
    answer_ok = terminal is not None and equal(terminal, goal["terminal"])
    success = answer_ok and all(matched) and format_valid and not any(
        e in errors for e in ["action_limit", "action_after_terminal", "tool_not_allowed", "wrong_call_order"])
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
    return {"task_id": task["id"], "group": task["group"], "family": task["family"],
            "success": success, "format_valid": format_valid, "failure": failure,
            "calls": calls, "call_count": len(calls), "unnecessary_calls": extra,
            "required_calls": len(matched), "matched_calls": sum(matched),
            "clarification_task": goal["terminal"]["type"] == "clarify",
            "clarification_correct": success and goal["terminal"]["type"] == "clarify",
            "errors": errors}


def summarize(results):
    n = len(results)
    required = sum(r["required_calls"] for r in results)
    calls = sum(r["call_count"] for r in results)
    clarification = sum(r["clarification_task"] for r in results)
    return {"tasks": n, "successes": sum(r["success"] for r in results),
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
