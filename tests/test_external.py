from contextlib import nullcontext
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tool_calling_lab.external import (external_comparison, external_messages, fetch_external,
    load_external, prediction_costs, score_call, score_predictions, score_rows, select_external)
from tool_calling_lab.external_worker import eval_external
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json


def source_rows():
    questions, answers = [], []
    for index in (10, 2, 1, 0):
        properties = {"n": {"type": "integer"}, "unit": {"type": "string"}}
        candidates = {"n": [index + 2], "unit": ["units", ""]}
        if index == 2:
            properties["n"] = {"type": "array", "items": {"type": "integer"}}
            candidates["n"] = [[2, 3]]
        questions.append({"id": f"simple_python_{index}", "question": [[{"role": "user", "content": f"Read sample {index}."}]],
            "function": [{"name": "measure.read", "description": "Read a measurement.",
                          "parameters": {"type": "dict", "properties": properties, "required": ["n"]}}]})
        answers.append({"id": f"simple_python_{index}", "ground_truth": [{"measure.read": candidates}]})
    return questions, answers


@pytest.fixture
def frozen(tmp_path):
    questions, answers = source_rows()
    root = tmp_path / "artifacts"
    directory = root / "data/external/bfcl-simple-python"
    write_jsonl(directory / "questions.jsonl", questions)
    write_jsonl(directory / "answers.jsonl", answers)
    (directory / "LICENSE").write_text("Fixture license only; not third-party data.\n")
    config = json.loads(Path("configs/external.json").read_text())
    config["subset_limit"] = 2
    for source in config["sources"].values():
        source["sha256"] = sha256(directory / source["filename"])
    config_path = tmp_path / "external.json"
    write_json(config_path, config)
    manifest = tmp_path / "manifest.json"
    result = fetch_external(root, manifest, config_path)
    tasks, _ = load_external(manifest)
    return root, config_path, manifest, result, tasks


def raw(task, protocol="legacy", arguments=None):
    arguments = arguments if arguments is not None else {"n": task["candidates"]["n"][0]}
    if protocol == "legacy":
        return encode_json({"type": "call", "tool": task["function"]["name"], "arguments": arguments})
    return "<tool_call>" + encode_json({"name": task["function"]["name"], "arguments": arguments}) + "</tool_call>"


def predictions(tasks, protocol="legacy"):
    return [{"task_id": task["task_id"], "raw_output": raw(task, protocol)} for task in tasks]


def test_deterministic_numeric_subset_distinguishes_excluded_and_unselected():
    tasks, coverage = select_external(*source_rows(), limit=2)
    assert [t["task_id"] for t in tasks] == ["simple_python_0", "simple_python_1"]
    assert coverage["source_tasks"] == 4 and coverage["eligible_tasks"] == 3
    assert coverage["selected_tasks"] == 2 and coverage["eligible_not_selected"] == 1
    assert coverage["excluded_reason_counts"] == {"non_scalar_parameter": 1}


def test_download_is_opt_in_and_pinned_checksum_checked(tmp_path, monkeypatch):
    called = []
    def network(url, **kwargs):
        called.append(url)
        return nullcontext(io.BytesIO(b"wrong bytes"))
    monkeypatch.setattr("tool_calling_lab.external.urlopen", network)
    with pytest.raises(FileNotFoundError, match="--download"):
        fetch_external(tmp_path, tmp_path / "manifest.json")
    assert called == []
    with pytest.raises(ValueError, match="Downloaded external source checksum"):
        fetch_external(tmp_path, tmp_path / "manifest.json", download=True)
    assert len(called) == 1 and "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8" in called[0]
    assert not list(tmp_path.rglob("questions.jsonl"))


def test_offline_import_idempotent_and_every_source_verified(frozen):
    root, config_path, manifest, result, _ = frozen
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    manifest_bytes = manifest.read_bytes()
    assert fetch_external(root, manifest, config_path) == result
    assert manifest.read_bytes() == manifest_bytes
    assert before == {p: p.read_bytes() for p in before}
    Path(result["sources"]["answers"]["path"]).write_text("tampered\n")
    with pytest.raises(ValueError, match="checksum"):
        load_external(manifest)


def test_manifest_selection_cannot_silently_change(frozen):
    _, _, manifest, result, _ = frozen
    result["selection"]["selected_ids"].reverse()
    write_json(manifest, result)
    with pytest.raises(ValueError, match="selection"):
        load_external(manifest)


@pytest.mark.parametrize("protocol", ["legacy", "native"])
def test_strict_calls_omission_and_type_boundaries(frozen, protocol):
    task = frozen[-1][0]
    assert score_call(task, raw(task, protocol), protocol)["matched"]
    assert score_call(task, raw(task, protocol, {"n": 2, "unit": "units"}), protocol)["matched"]
    assert score_call(task, raw(task, protocol, {"n": 2.0}), protocol)["matched"]
    for arguments in ({"n": True}, {"n": 2.5}, {"n": 2, "unit": "UNITS"},
                      {"n": 2, "unit": ""}, {"n": 2, "extra": 0}, {}):
        result = score_call(task, raw(task, protocol, arguments), protocol)
        assert not result["matched"] and result["format_valid"]


@pytest.mark.parametrize("bad", [
    '{"type":"call","tool":"measure.read","arguments":{"n":2,"n":2}}',
    '{"type":"call","tool":"measure.read","arguments":{"n":NaN}}',
    '```json\n{"type":"call","tool":"measure.read","arguments":{"n":2}}\n```',
    'measure.read(n=__import__("os").system("echo unsafe"))',
    '{"type":"answer","value":2}',
])
def test_no_code_execution_json_repair_or_noncall_credit(frozen, bad):
    result = score_call(frozen[-1][0], bad, "legacy")
    assert result["failure"] == "invalid_format" and not result["matched"]


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate"])
def test_prediction_coverage_is_exact(frozen, mutation):
    tasks = frozen[-1]
    rows = predictions(tasks)
    if mutation == "missing": rows.pop()
    elif mutation == "extra": rows.append({"task_id": "unknown", "raw_output": "invalid"})
    else: rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError):
        score_rows(tasks, rows, "legacy")


def test_invalid_output_remains_in_denominator_and_zero_is_real_score(frozen, tmp_path):
    manifest, tasks = frozen[2], frozen[-1]
    rows = predictions(tasks)
    rows[1]["raw_output"] = "not JSON"
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    result = score_predictions(manifest, path, "legacy")
    assert result["tasks"] == 2 and result["matches"] == 1 and result["match_rate"] == .5
    assert result["failures"] == {"invalid_format": 1}
    assert result["evidence_type"] == "provided_predictions"
    assert "task_success_rate" not in result and "successes" not in result
    with pytest.raises(ValueError, match="overwrite input"):
        score_predictions(manifest, path, "legacy", output=path)


def test_model_prompt_cannot_see_reference_candidates(frozen):
    task = deepcopy(frozen[-1][0])
    for protocol in ("legacy", "native"):
        before = external_messages(task, protocol)
        task["candidates"] = {"private_answer": ["SECRET_REFERENCE_VALUE"]}
        assert external_messages(task, protocol) == before
        assert "SECRET_REFERENCE_VALUE" not in json.dumps(before)
    with pytest.raises(ValueError):
        external_messages(task, "native_multi")


def test_required_empty_sentinel_is_excluded_not_guessed():
    q, a = source_rows()
    a[-1]["ground_truth"][0]["measure.read"]["n"].append("")
    _, coverage = select_external(q, a, limit=2)
    assert coverage["excluded_reason_counts"]["required_empty_string_ambiguous"] == 1


def test_supervised_worker_generates_and_scores_without_tools(frozen, tmp_path, monkeypatch):
    manifest, tasks = frozen[2], frozen[-1]
    class Tensor:
        def __init__(self, values): self.values = values; self.shape = (1, len(values))
        def to(self, device): assert device == "cuda"; return self
        def __getitem__(self, key): return Tensor(self.values[key[1]])
        def tolist(self): return self.values
    class Tokenizer:
        eos_token_id = 0
        count = 0
        def apply_chat_template(self, messages, **kwargs):
            assert "candidates" not in json.dumps(messages)
            self.count += 1
            return Tensor([1] * (25 if self.count == 1 else 95))
        def decode(self, values, **kwargs): return raw(tasks[0])
    class Model:
        def eval(self): return self
        def generate(self, ids, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["max_new_tokens"] == 10
            return Tensor(ids.values + [6, 7])
    fake_torch = SimpleNamespace(inference_mode=nullcontext, ones_like=lambda x: x,
                                 cuda=SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    directory = tmp_path / "run"; directory.mkdir()
    config = {"max_length": 100, "max_new_tokens": 10}
    record = {"kind": "external_eval", "split": "test", "limit_tasks": None,
              "manifest": str(manifest), "manifest_sha256": sha256(manifest),
              "protocol": "legacy", "run_dir": str(directory)}
    metrics = eval_external(record, config, Model(), Tokenizer())
    assert metrics["tasks"] == 2 and metrics["matches"] == 1
    assert metrics["failures"] == {"context_limit": 1}
    assert metrics["total_input_tokens"] == 25 and metrics["rejected_context_input_tokens"] == 95
    assert metrics["total_generated_tokens"] == 2
    saved = read_jsonl(directory / "predictions.jsonl")
    assert prediction_costs(saved, config)["total_input_tokens"] == 25
    config_path = tmp_path / "model.json"
    write_json(config_path, config)
    record.update(run_id="EXT-fixture", status="completed", config=str(config_path),
                  config_sha256=sha256(config_path), output_sha256={
                      name: sha256(directory / name) for name in ("metrics.json", "predictions.jsonl")})
    write_json(directory / "run.json", record)
    summary_row = {**{k: record[k] for k in ("run_id", "kind", "status", "protocol")},
                   "record": str(directory / "run.json")}
    compared = external_comparison([summary_row])
    assert compared["completed_runs"] == 1 and compared["runs"][0]["match_rate"] == .5
    metrics["total_input_tokens"] += 1
    write_json(directory / "metrics.json", metrics)
    record["output_sha256"]["metrics.json"] = sha256(directory / "metrics.json")
    write_json(directory / "run.json", record)
    with pytest.raises(ValueError, match="metrics disagree"):
        external_comparison([summary_row])
    saved[0]["token_counts"]["generated_tokens"] += 1
    with pytest.raises(ValueError, match="cost evidence"):
        prediction_costs(saved, config)


def test_empty_external_report_does_not_fabricate_results():
    result = external_comparison([{"kind": "eval"}])
    assert result["completed_runs"] == 0 and result["runs"] == []
    assert result["metric"] == "strict_static_call_match"
