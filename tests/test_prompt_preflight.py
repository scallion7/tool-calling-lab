from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.prompt_data import COUNTS, DATA_VERSION, generate_prompt_dataset
from tool_calling_lab.prompt_preflight import _load_tokenizer, check_prompt_inputs


class RecordingTokenizer:
    def __init__(self, overlength=False):
        self.calls = []
        self.overlength = overlength

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), deepcopy(kwargs)))
        # Make an overlength case arise only after the fault has actually been
        # observed. Checking just the first message must not pass this fixture.
        observed_error = any('"retryable":true' in message.get("content", "") for message in messages)
        length = 1900 if self.overlength and observed_error else 100 + len(messages)
        return list(range(length))


@pytest.fixture
def inputs(tmp_path):
    splits = generate_prompt_dataset()
    manifest = {"version": DATA_VERSION, "split_counts": dict(COUNTS), "files": {}}
    for split, tasks in splits.items():
        path = tmp_path / (split + ".jsonl")
        write_jsonl(path, tasks)
        manifest["files"][split] = {"path": str(path), "sha256": sha256(path)}
    manifest_path = tmp_path / "manifest.json"
    write_json(manifest_path, manifest)
    config_path = tmp_path / "model.json"
    write_json(config_path, json.loads(Path("configs/model.json").read_text()))
    return tmp_path, manifest_path, config_path, splits


def test_offline_loader_uses_same_pinned_worker_cache_without_model_load(tmp_path, monkeypatch):
    seen = {}
    def from_pretrained(name, **kwargs):
        seen.update(name=name, **kwargs)
        return "tokenizer"
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained)))
    config = json.loads(Path("configs/model.json").read_text())
    assert _load_tokenizer(tmp_path, config) == "tokenizer"
    assert seen == {"name": config["model_id"], "revision": config["revision"],
                    "cache_dir": str(tmp_path / "hf" / "hub"), "local_files_only": True,
                    "trust_remote_code": False}


def test_preflight_checks_every_reference_prefix_with_real_observations(inputs, monkeypatch):
    root, manifest, config, splits = inputs
    tokenizer = RecordingTokenizer()
    monkeypatch.setattr("tool_calling_lab.prompt_preflight._load_tokenizer", lambda *args: tokenizer)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    result = check_prompt_inputs(root, manifest, config)
    assert result["reference_tasks_verified"] == 128
    assert len(result["inputs"]) == 4
    expected = {split: sum(len(t["reference_trace"]) for t in tasks) for split, tasks in splits.items()}
    for summary in result["inputs"]:
        assert summary["prefixes_by_split"] == expected
        assert summary["prefixes"] == sum(expected.values())
        assert summary["max_input_tokens"] + result["max_new_tokens"] <= result["max_length"]
    assert len(tokenizer.calls) == 4 * sum(expected.values())
    assert any('"retryable":true' in messages[-1]["content"] for messages, _ in tokenizer.calls)
    assert any('"retryable":true' in messages[-3].get("content", "")
               and '"error"' not in messages[-1]["content"]
               for messages, _ in tokenizer.calls if len(messages) >= 6)
    for messages, kwargs in tokenizer.calls:
        assert kwargs["tokenize"] is True and kwargs["add_generation_prompt"] is True
        if "tools" in kwargs:
            assert all(tool["type"] == "function" for tool in kwargs["tools"])
            assert all(message["role"] != "user" for message in messages[2:])
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}


def test_post_fault_prefix_is_checked_against_full_generation_allowance(inputs, monkeypatch):
    root, manifest, config, _ = inputs
    tokenizer = RecordingTokenizer(overlength=True)
    monkeypatch.setattr("tool_calling_lab.prompt_preflight._load_tokenizer", lambda *args: tokenizer)
    with pytest.raises(ValueError, match=r"Reference prefix exceeds context: .*1900\+160>2048"):
        check_prompt_inputs(root, manifest, config)
    assert len(tokenizer.calls) > 1


@pytest.mark.parametrize("defect", ["checksum", "reference", "coverage", "revision"])
def test_invalid_inputs_fail_before_loading_tokenizer(inputs, monkeypatch, defect):
    root, manifest_path, config, splits = inputs
    def forbidden(*args):
        pytest.fail("Tokenizer loaded before validating input evidence")
    monkeypatch.setattr("tool_calling_lab.prompt_preflight._load_tokenizer", forbidden)
    manifest = json.loads(manifest_path.read_text())
    path = Path(manifest["files"]["test"]["path"])
    if defect == "checksum":
        path.write_text(path.read_text() + "\n")
    elif defect == "reference":
        splits["test"][0]["reference_trace"][-1]["value"] = {"wrong": "answer"}
        write_jsonl(path, splits["test"])
        manifest["files"]["test"]["sha256"] = sha256(path)
        write_json(manifest_path, manifest)
    elif defect == "coverage":
        manifest["split_counts"]["test"] -= 1
        write_json(manifest_path, manifest)
    else:
        model = json.loads(config.read_text())
        model["revision"] = "main"
        write_json(config, model)
    with pytest.raises(ValueError):
        check_prompt_inputs(root, manifest_path, config)
