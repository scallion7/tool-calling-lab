from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.io import read_jsonl, write_json
from tool_calling_lab.protocol import (
    PROTOCOLS, RETRY_RULES, encode_json, initial_messages, prompt_profile_metadata,
)
from tool_calling_lab.retry_data import generate_retry_dataset
from tool_calling_lab.sandbox import SEEN_TOOLS
from tool_calling_lab.worker import eval_model, train_model


@pytest.mark.parametrize("protocol,expected", [
    ("legacy", "3e3ac772abe2588d84a5c143956aefeccfd648ac6e16ea2afbcf6fe2afc906b7"),
    ("explicit_json", "5c4092303708952bdde1024ca34da880d122f2894157967af1869a3fb2333c16"),
    ("native", "7fc4d69aac8a13ed828f25ab39a0a9b4983384a4c2bfff2da2c6af299750fa0b"),
    ("native_multi", "64e530c9e7260c172c4b09e9351ebeaa199ccedc1bb0a9e53594faf51f8e4dc3"),
])
def test_standard_messages_keep_historical_bytes(protocol, expected):
    # Golden messages computed from the unchanged R4 execution protocol. This
    # protects the control against an accidental shared prompt intervention.
    task = {"user": "查询订单 O1 的状态。", "tools": {"get_order": SEEN_TOOLS["get_order"]}}
    messages = initial_messages(task, protocol, "standard")
    assert messages == initial_messages(task, protocol)
    assert hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest() == expected


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_retry_profile_is_only_task_independent_system_guidance(protocol):
    task = {"user": "查询订单 O1 的状态。", "tools": {"get_order": SEEN_TOOLS["get_order"]}}
    standard = initial_messages(task, protocol)
    strong = initial_messages(task, protocol, "retry_explicit")
    assert strong[0]["content"] == standard[0]["content"] + RETRY_RULES
    assert strong[1:] == standard[1:]
    hidden = deepcopy(task)
    hidden.update(state={"secret": "HIDDEN_RESULT"}, goal={"terminal": "HIDDEN_ANSWER"},
                  reference_trace=["HIDDEN_TRACE"], recovery={"condition": "fault"})
    assert strong == initial_messages(hidden, protocol, "retry_explicit")
    for term in ("retryable=true", "retry_same_arguments=true", "下一生成轮", "同一工具",
                 "完全相同的参数", "不要再次重复已成功", "没有额外动作额度"):
        assert term in RETRY_RULES


def test_unknown_profile_and_training_intervention_rejected():
    with pytest.raises(ValueError, match="Unknown prompt profile"):
        initial_messages({}, "legacy", "typo")
    with pytest.raises(ValueError, match="evaluation-only"):
        train_model({"prompt_profile": "retry_explicit"}, {}, None, None)


class _Input:
    def __init__(self, length):
        self.shape = (1, length)

    def to(self, device):
        assert device == "cuda"
        return self


class _Tokens(list):
    def tolist(self):
        return list(self)


class _Output:
    def __init__(self, input_length, token):
        self.shape = (1, input_length + 1)
        self.token = token

    def __getitem__(self, key):
        assert key == (0, slice(self.shape[1] - 1, None))
        return _Tokens([self.token])


class _Tokenizer:
    eos_token_id = 0

    def __init__(self, outputs):
        self.outputs = outputs
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        return _Input(len(json.dumps(messages, ensure_ascii=False)))

    def decode(self, tokens, **kwargs):
        return self.outputs[tokens[0] - 1]


class _Model:
    def __init__(self):
        self.calls = []

    def eval(self):
        return self

    def generate(self, ids, **kwargs):
        self.calls.append(kwargs)
        return _Output(ids.shape[1], len(self.calls))


@pytest.mark.parametrize("protocol", ["legacy", "native"])
@pytest.mark.parametrize("prompt_profile", ["standard", "retry_explicit"])
def test_worker_records_and_executes_the_selected_profile_without_automatic_retry(
        tmp_path, monkeypatch, protocol, prompt_profile):
    task = next(t for t in generate_retry_dataset()["recovery_test"]
                if t["family"] == "policy_full_weeks" and t["recovery"]["condition"] == "fault")
    actions = reference_actions(task)
    outputs = [
        "<tool_call>" + encode_json({"name": action["tool"], "arguments": action["arguments"]}) + "</tool_call>"
        if protocol == "native" and action["type"] == "call" else encode_json(action)
        for action in actions
    ]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        inference_mode=nullcontext, ones_like=lambda _: None,
        cuda=SimpleNamespace(synchronize=lambda: None)))
    monkeypatch.setattr("tool_calling_lab.worker.load_split", lambda *args: [task])
    record = {"run_dir": str(tmp_path), "split": "recovery_test", "limit_tasks": None,
              "protocol": protocol, **prompt_profile_metadata(prompt_profile)}
    config = {"max_actions": 4, "max_new_tokens": 160, "max_length": 100000}
    tokenizer, model = _Tokenizer(outputs), _Model()
    eval_model(record, config, model, tokenizer)
    row = read_jsonl(tmp_path / "trajectories.jsonl")[0]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert row["success"] and row["controlled_recovery"]["recovered"]
    assert row["action_turns"] == [0, 1, 2]
    assert tokenizer.messages[0] == initial_messages(task, protocol, prompt_profile)
    assert '"retryable":true' in tokenizer.messages[1][-1]["content"]
    assert '"error"' not in tokenizer.messages[2][-1]["content"]
    assert row["raw_outputs"] == outputs
    assert len(model.calls) == len(outputs) == 3
    for call in model.calls:
        assert call["do_sample"] is False and call["max_new_tokens"] == 160
    for key, value in prompt_profile_metadata(prompt_profile).items():
        assert row[key] == metrics[key] == value
    assert metrics["total_input_tokens"] == sum(t["input_tokens"] for t in row["token_counts"])

    # A model which answers immediately after the error still fails: selecting
    # a stronger prompt must not silently inject the missing retry action.
    missing_retry = _Tokenizer([outputs[0], outputs[-1]])
    eval_model(record, config, _Model(), missing_retry)
    failed = read_jsonl(tmp_path / "trajectories.jsonl")[0]
    assert not failed["success"]
    assert failed["controlled_recovery"]["observed_retries"] == 0
    assert len(failed["raw_outputs"]) == 2


def test_worker_refuses_instruction_hash_drift_before_trajectory_write(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr("tool_calling_lab.worker.load_split", lambda *args: [])
    record = {"run_dir": str(tmp_path), "split": "test", "limit_tasks": None,
              **prompt_profile_metadata("retry_explicit")}
    record["prompt_profile_sha256"] = "different-instructions"
    with pytest.raises(ValueError, match="metadata differs"):
        eval_model(record, {}, _Model(), None)
    assert not (tmp_path / "trajectories.jsonl").exists()
