"""Protocol boundary tests; no model download or GPU is required."""
from copy import deepcopy
import json

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.protocol import (
    PROTOCOLS, SYSTEM, append_observation, chat_template_kwargs, encode_json,
    initial_messages, parse_model_action,
)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_protocol_inputs_exclude_hidden_state_and_goal(protocol):
    task = generate()["dev"][0]
    altered = deepcopy(task)
    altered["state"] = {"private": "CANARY_STATE"}
    altered["goal"] = {"private": "CANARY_ANSWER"}
    assert initial_messages(task, protocol) == initial_messages(altered, protocol)
    assert chat_template_kwargs(task, protocol) == chat_template_kwargs(altered, protocol)


def test_legacy_prompt_and_observation_remain_unchanged():
    task = generate()["dev"][0]
    messages = initial_messages(task)
    assert messages == [
        {"role": "system", "content": SYSTEM + "\n可用工具：" + encode_json(list(task["tools"].values()))},
        {"role": "user", "content": task["user"]},
    ]
    action = {"type": "call", "tool": "get_order", "arguments": {"order_id": "O1"}}
    append_observation(messages, action, {"status": "delivered"})
    assert messages[-2:] == [
        {"role": "assistant", "content": encode_json(action)},
        {"role": "user", "content": '工具返回：{"status":"delivered"}'},
    ]
    assert chat_template_kwargs(task) == {}


def test_native_schema_and_tool_observation_use_transformers_contract():
    task = generate()["dev"][0]
    kwargs = chat_template_kwargs(task, "native")
    assert kwargs["tools"] == [
        {"type": "function", "function": spec} for spec in task["tools"].values()
    ]
    messages = initial_messages(task, "native")
    action = {"type": "call", "tool": "get_order", "arguments": {"order_id": "O1"}}
    append_observation(messages, action, {"error": "not_found"}, "native")
    assert messages[-2] == {
        "role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_order", "arguments": {"order_id": "O1"}}}
        ],
    }
    assert messages[-1] == {"role": "tool", "name": "get_order", "content": '{"error":"not_found"}'}


@pytest.mark.parametrize("raw", [
    '<tool_call>{"name":"get_order","arguments":{"order_id":"O1"}}</tool_call>',
    ' \n<tool_call>\n{"name": "get_order", "arguments": {"order_id": "O1"}}\n</tool_call> \n',
])
def test_native_call_parses_without_value_changes(raw):
    assert parse_model_action(raw, "native") == {
        "type": "call", "tool": "get_order", "arguments": {"order_id": "O1"}
    }


@pytest.mark.parametrize("raw", [
    '{"type":"call","tool":"get_order","arguments":{"order_id":"O1"}}',
    '<tool_call>{"name":"get_order","arguments":"{\\"order_id\\":\\"O1\\"}"}</tool_call>',
    '<tool_call>{"name":"get_order","arguments":{},"extra":true}</tool_call>',
    '<tool_call>{"name":"get_order","arguments":{}}</tool_call><tool_call>{"name":"get_stock","arguments":{}}</tool_call>',
    'Let me check. <tool_call>{"name":"get_order","arguments":{}}</tool_call>',
    '<tool_call>{"name":"get_order","arguments":{}}</tool_call>Done.',
    '```json\n{"type":"answer","value":{}}\n```',
    '<tool_call>{"name":"get_order","arguments":{}}</tool_call',
    '<tool_call>{"name":"get_order","arguments":{"order_id":"O1","order_id":"O2"}}</tool_call>',
    '<tool_call>{"name":"get_order","arguments":{"order_id":NaN}}</tool_call>',
])
def test_native_parser_does_not_repair_invalid_outputs(raw):
    with pytest.raises(ValueError):
        parse_model_action(raw, "native")


@pytest.mark.parametrize("protocol", ["explicit_json", "native"])
@pytest.mark.parametrize("raw", [
    '{"type":"answer","type":"clarify","field":"order_id"}',
    '{"type":"answer","value":{"x":NaN}}',
    '{"type":"answer","value":{"x":Infinity}}',
    '{"type":"answer","value":{"x":-Infinity}}',
])
def test_new_protocols_reject_ambiguous_or_non_json_terminals(protocol, raw):
    with pytest.raises(ValueError):
        parse_model_action(raw, protocol)


@pytest.mark.parametrize("terminal", [
    {"type": "answer", "value": {"quantity": 0, "eligible": False}},
    {"type": "clarify", "field": "order_id"},
])
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_terminal_contract_is_shared(protocol, terminal):
    assert parse_model_action(json.dumps(terminal), protocol) == terminal


def test_normalized_native_reference_trajectories_share_execution_evaluator():
    seen = set()
    for task in generate()["dev"]:
        if task["family"] in seen:
            continue
        seen.add(task["family"])
        actions = []
        for action in reference_actions(task):
            if action["type"] == "call":
                raw = '<tool_call>' + json.dumps({"name": action["tool"], "arguments": action["arguments"]}) + '</tool_call>'
            else:
                raw = json.dumps(action)
            actions.append(parse_model_action(raw, "native"))
        assert evaluate(task, actions)["success"]


def test_unknown_protocol_fails_closed():
    with pytest.raises(ValueError, match="Unknown protocol"):
        initial_messages(generate()["dev"][0], "typo")
