"""Portable, dependency-free semantic checks; no model performance claims."""
from .data import reference_actions
from .evaluation import evaluate
from .protocol import (PROTOCOLS, PROMPT_PROFILES, encode_json, execute_model_turn,
                       initial_messages)
from .sandbox import Sandbox


def run_smoke():
    from .demo import scenario_task
    checks = []
    for name in ("lookup", "dependency", "retry"):
        task = scenario_task(name)
        reference = reference_actions(task)
        for protocol in PROTOCOLS:
            for profile in PROMPT_PROFILES:
                messages = initial_messages(task, protocol, profile)
                env, actions, turns = Sandbox(task["state"], task["tools"]), [], []
                for turn, action in enumerate(reference):
                    if protocol.startswith("native") and action["type"] == "call":
                        raw = "<tool_call>" + encode_json({"name": action["tool"], "arguments": action["arguments"]}) + "</tool_call>"
                    else:
                        raw = encode_json(action)
                    more = execute_model_turn(raw, protocol, actions, turns, messages, env,
                                              turn, task["max_actions"])
                    if not more:
                        break
                result = evaluate(task, actions, task["max_actions"], action_turns=turns)
                if not result["success"]:
                    raise ValueError(f"Reference smoke failed: {name}/{protocol}/{profile}: {result['failure']}")
                checks.append({"scenario": name, "protocol": protocol, "prompt_profile": profile,
                               "check": "reference_executes", "passed": True})
        # Correct answer without the required execution is deliberately invalid.
        skipped = evaluate(task, [reference[-1]], task["max_actions"], action_turns=[0])
        if skipped["success"]:
            raise ValueError("Evaluator accepted an answer without required tool execution")
        checks.append({"scenario": name, "check": "reject_skipped_execution", "passed": True})
    return {"status": "passed", "checks_passed": len(checks), "checks": checks,
            "evidence_type": "reference_execution", "model_inference": False,
            "gpu_used": False, "network_required": False,
            "scope": "Programmed reference actions and negative checks; not model accuracy."}
