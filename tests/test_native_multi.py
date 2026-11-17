from copy import deepcopy
import json

import pytest

from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.protocol import (
    MULTI_PROTOCOL_VERSION, append_observations, apply_generation_failure,
    chat_template_kwargs, encode_json, execute_model_turn, initial_messages,
    parse_model_action, parse_model_actions,
)
from tool_calling_lab.replay import replay, validate_raw_actions
from tool_calling_lab.sandbox import Sandbox, SEEN_TOOLS


def raw_call(name, arguments):
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


@pytest.fixture
def task():
    return {
        "id": "multi-test", "group": "independent-checks", "family": "order_shipping",
        "user": "查询订单 O1 的状态和物流承运人，value 只返回 status 和 carrier。",
        "state": {"orders": {"O1": {"status": "delivered"}},
                  "shipping": {"O1": {"carrier": "中通"}}},
        "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
        "goal": {"required_calls": [
            {"tool": "get_order", "arguments": {"order_id": "O1"}},
            {"tool": "get_shipping", "arguments": {"order_id": "O1"}},
        ], "terminal": {"type": "answer", "value": {"status": "delivered", "carrier": "中通"}}},
    }


def two_calls():
    return raw_call("get_order", {"order_id": "O1"}) + "\n" + raw_call("get_shipping", {"order_id": "O1"})


def execute_episode(task, raw_outputs):
    env = Sandbox(task["state"], task["tools"])
    original_call, actual_calls = env.call, []

    def observed_call(name, arguments):
        actual_calls.append((name, arguments))
        return original_call(name, arguments)

    env.call = observed_call
    messages = initial_messages(task, "native_multi")
    actions, turns = [], []
    for turn, raw in enumerate(raw_outputs):
        again = execute_model_turn(raw, "native_multi", actions, turns, messages, env, turn, 4)
        if not again:
            assert turn == len(raw_outputs) - 1, "Fixture must respect generation termination"
            break
    row = apply_generation_failure(evaluate(task, actions, action_turns=turns), actions)
    row.update(actions=actions, action_turns=turns, raw_outputs=raw_outputs,
               token_counts=[{"input_tokens": 100, "generated_tokens": 20} for _ in raw_outputs],
               protocol="native_multi", latency_seconds=1.5)
    validate_raw_actions(row, "native_multi")
    return row, actual_calls, messages


def test_multiple_calls_preserve_json_values_and_single_action_api():
    raw = raw_call("get_order", {"order_id": "literal </tool_call> and <tool_call> text"})
    actions = parse_model_actions(raw + "\n" + raw_call("get_stock", {"product_id": "P2"}), "native_multi")
    assert actions[0]["arguments"]["order_id"] == "literal </tool_call> and <tool_call> text"
    assert actions[1]["tool"] == "get_stock"
    with pytest.raises(ValueError, match="parse_model_actions"):
        parse_model_action(two_calls(), "native_multi")
    with pytest.raises(ValueError):
        parse_model_actions(two_calls(), "native")


@pytest.mark.parametrize("raw", [
    "I will check. " + two_calls(), two_calls() + "Done.",
    two_calls() + '{"type":"answer","value":{}}',
    '{"type":"answer","value":{}}' + two_calls(),
    two_calls() + '<tool_call>{"name":"get_order","arguments":{"order_id":"O1","order_id":"O2"}}</tool_call>',
    two_calls() + '<tool_call>{"name":"get_order","arguments":{"order_id":NaN}}</tool_call>',
    two_calls() + '<tool_call>{"name":"get_order","arguments":{"order_id":1e999}}</tool_call>',
    two_calls() + '<tool_call>{"name":"get_order","arguments":{}}',
    '<tool_call>{"name":"get_order","arguments":"{}"}</tool_call>',
])
def test_multi_parser_rejects_entire_malformed_or_mixed_turn(raw):
    with pytest.raises(ValueError):
        parse_model_actions(raw, "native_multi")


def test_native_batch_is_one_assistant_turn_and_two_tool_observations(task):
    row, actual_calls, messages = execute_episode(task, [two_calls(), encode_json(task["goal"]["terminal"])])
    assert row["success"] and row["call_count"] == 2
    assert row["action_turns"] == [0, 0, 1]
    assert len(row["token_counts"]) == 2  # Generations, not flattened action count.
    assert len(actual_calls) == 2
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool"]
    assert len(messages[2]["tool_calls"]) == 2
    assert messages[3]["name"] == "get_order" and messages[4]["name"] == "get_shipping"
    assert chat_template_kwargs(task, "native_multi") == chat_template_kwargs(task, "native")


def test_dependent_calls_must_observe_a_previous_turn(task):
    task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    batched, _, _ = execute_episode(task, [two_calls(), encode_json(task["goal"]["terminal"])])
    assert batched["failure"] == "wrong_observation_order"
    sequential, _, _ = execute_episode(task, [raw_call("get_order", {"order_id": "O1"}),
        raw_call("get_shipping", {"order_id": "O1"}), encode_json(task["goal"]["terminal"])])
    assert sequential["success"]


def test_over_budget_first_batch_executes_nothing(task):
    raw = "\n".join([raw_call("get_order", {"order_id": "O1"})] * 5)
    row, actual_calls, _ = execute_episode(task, [raw])
    assert actual_calls == []
    assert row["actions"] == ["ACTION_LIMIT"] and row["action_turns"] == [0]
    assert row["failure"] == "action_limit" and row["format_valid"]
    assert row["call_count"] == 0 and row["errors"] == ["action_limit"]


def test_remaining_budget_cannot_be_bypassed_with_second_batch(task):
    first = "\n".join([raw_call("get_order", {"order_id": "O1"})] * 3)
    row, actual_calls, _ = execute_episode(task, [first, two_calls()])
    assert len(actual_calls) == row["call_count"] == 3
    assert row["actions"][-1] == "ACTION_LIMIT" and row["action_turns"] == [0, 0, 0, 1]
    assert row["failure"] == "action_limit" and row["format_valid"]


def test_four_calls_exhaust_budget_including_terminal(task):
    raw = "\n".join([raw_call("get_order", {"order_id": "O1"})] * 4)
    row, actual_calls, _ = execute_episode(task, [raw])
    assert len(actual_calls) == 4 and row["failure"] == "action_limit"
    assert row["action_turns"] == [0, 0, 0, 0]


def test_invalid_later_call_does_not_partially_execute_batch(task):
    raw = two_calls() + '<tool_call>{"name":"get_order","arguments":{"order_id":NaN}}</tool_call>'
    row, actual_calls, _ = execute_episode(task, [raw])
    assert actual_calls == []
    assert row["actions"] == ["PROTOCOL_ERROR"] and not row["format_valid"]


@pytest.mark.parametrize("defect", ["turns", "missing_turns", "extra_output", "token_coverage"])
def test_replay_rejects_forged_batch_evidence(task, defect):
    row, _, _ = execute_episode(task, [two_calls(), encode_json(task["goal"]["terminal"])])
    if defect == "turns":
        row["action_turns"] = [0, 1, 2]
    elif defect == "missing_turns":
        del row["action_turns"]
    elif defect == "extra_output":
        row["raw_outputs"].append(two_calls())
    else:
        row["token_counts"].append({"input_tokens": 100, "generated_tokens": 20})
    with pytest.raises(ValueError):
        validate_raw_actions(row, "native_multi")


def test_multi_replay_preserves_turns_and_budget_diagnostic(task, tmp_path, monkeypatch):
    monkeypatch.setattr("tool_calling_lab.replay.subprocess.check_output", lambda *a, **k: "replay-commit\n")
    raw = "\n".join([raw_call("get_order", {"order_id": "O1"})] * 5)
    row, _, _ = execute_episode(task, [raw])
    write_jsonl(tmp_path / "data.jsonl", [task])
    write_json(tmp_path / "manifest.json", {"files": {"test": {
        "path": str(tmp_path / "data.jsonl"), "sha256": sha256(tmp_path / "data.jsonl")}}})
    run_dir = tmp_path / "run"
    write_jsonl(run_dir / "trajectories.jsonl", [row])
    write_json(run_dir / "run.json", {"kind": "eval", "status": "completed", "split": "test",
        "protocol": "native_multi", "limit_tasks": None, "manifest": str(tmp_path / "manifest.json")})
    write_json(run_dir / "metrics.json", {"trajectories_sha256": sha256(run_dir / "trajectories.jsonl"),
                                         "evaluator_version": "previous"})
    metrics = replay(run_dir)
    updated = read_jsonl(run_dir / "trajectories.jsonl")[0]
    for key in ["actions", "action_turns", "raw_outputs", "token_counts", "latency_seconds"]:
        assert updated[key] == row[key]
    assert updated["failure"] == "action_limit" and updated["format_valid"]
    assert metrics["protocol_version"] == MULTI_PROTOCOL_VERSION
    assert metrics["total_input_tokens"] == 100 and metrics["total_generated_tokens"] == 20


def test_non_multi_observation_api_rejects_batch(task):
    batch = parse_model_actions(two_calls(), "native_multi")
    with pytest.raises(ValueError, match="only supports one"):
        append_observations(initial_messages(task, "native"), batch, [{}, {}], "native")
