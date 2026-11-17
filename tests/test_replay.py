import json

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate, ORDERED_EVALUATOR_VERSION
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json, parse_model_action, prompt_profile_metadata
from tool_calling_lab.replay import replay, validate_raw_actions


def make_run(tmp_path, monkeypatch, protocol="native"):
    monkeypatch.setattr("tool_calling_lab.replay.subprocess.check_output", lambda *args, **kwargs: "replay-commit\n")
    task = next(task for task in generate()["dev"] if task["family"] == "returns")
    task["goal"]["enforce_call_order"] = True
    dataset = tmp_path / "data.jsonl"
    write_jsonl(dataset, [task])
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": {"dev": {"path": str(dataset), "sha256": sha256(dataset)}}})
    run_dir = tmp_path / "run"
    record = {"kind": "eval", "status": "completed", "manifest": str(manifest),
              "split": "dev", "limit_tasks": None, "git_commit": "generation-commit", "gpu_hours": 0.01}
    actions = reference_actions(task)
    row = evaluate(task, actions)
    row.update(actions=[encode_json(action) for action in actions], latency_seconds=1.25,
               retained_metadata="opaque-generation-evidence")
    if protocol == "native":
        record["protocol"] = protocol
        row.update(protocol=protocol, raw_outputs=[
            " \n<tool_call>\n" + json.dumps({"name": action["tool"], "arguments": action["arguments"]}) + "\n</tool_call> \n"
            if action["type"] == "call" else " \n" + json.dumps(action) + " \n" for action in actions
        ], token_counts=[{"input_tokens": 100 + i, "generated_tokens": 20} for i in range(len(actions))])
    write_jsonl(run_dir / "trajectories.jsonl", [row])
    write_json(run_dir / "run.json", record)
    metrics = {"trajectories_sha256": sha256(run_dir / "trajectories.jsonl"),
               "evaluator_version": "previous-evaluator", "retained_metric": "generation-info"}
    if protocol == "native":
        metrics.update(protocol=protocol, protocol_version="original-protocol-version")
    write_json(run_dir / "metrics.json", metrics)
    return run_dir, row, record


def test_replay_preserves_native_evidence_and_recomputes_metrics(tmp_path, monkeypatch):
    run_dir, original, record = make_run(tmp_path, monkeypatch)
    result = replay(run_dir)
    updated = read_jsonl(run_dir / "trajectories.jsonl")[0]
    for key in ["actions", "raw_outputs", "token_counts", "protocol", "latency_seconds", "retained_metadata"]:
        assert updated[key] == original[key]
    assert result["evaluator_version"] == ORDERED_EVALUATOR_VERSION
    assert result["total_input_tokens"] == 303
    assert result["total_generated_tokens"] == 60
    assert result["protocol"] == "native"
    assert result["protocol_version"] == "original-protocol-version"
    assert result["retained_metric"] == "generation-info"
    updated_record = json.loads((run_dir / "run.json").read_text())
    assert all(updated_record[key] == value for key, value in record.items())
    assert updated_record["evaluation_replay"]["to_evaluator_version"] == ORDERED_EVALUATOR_VERSION
    assert "numeric" not in updated_record["evaluation_replay"]["reason"]


def test_replay_legacy_evidence_does_not_invent_raw_text_or_tokens(tmp_path, monkeypatch):
    run_dir, original, _ = make_run(tmp_path, monkeypatch, protocol="legacy")
    result = replay(run_dir)
    updated = read_jsonl(run_dir / "trajectories.jsonl")[0]
    assert updated["actions"] == original["actions"]
    assert "raw_outputs" not in updated
    assert "token_counts" not in updated
    assert "total_generated_tokens" not in result
    assert "protocol_version" not in result


@pytest.mark.parametrize("defect", ["action", "raw", "token_coverage", "protocol"])
def test_replay_rejects_contradictory_evidence_before_writing(tmp_path, monkeypatch, defect):
    run_dir, row, _ = make_run(tmp_path, monkeypatch)
    if defect == "action":
        row["actions"][-1] = '{"type":"answer","value":{"remaining_days":999}}'
    elif defect == "raw":
        row["raw_outputs"][-1] = '{"type":"answer","value":{"remaining_days":999}}'
    elif defect == "token_coverage":
        row["token_counts"].pop()
    else:
        row["protocol"] = "explicit_json"
    write_jsonl(run_dir / "trajectories.jsonl", [row])
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["trajectories_sha256"] = sha256(run_dir / "trajectories.jsonl")
    write_json(metrics_path, metrics)
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(ValueError):
        replay(run_dir)
    assert before == {path.name: path.read_bytes() for path in run_dir.iterdir()}


def test_replay_accepts_preserved_parser_failure_and_context_limit():
    validate_raw_actions({"raw_outputs": ["bad json"], "actions": ["PROTOCOL_ERROR"]}, "native")
    validate_raw_actions({"raw_outputs": [], "actions": ["CONTEXT_LIMIT"]}, "native")
    raw = '<tool_call>{"name":"get_order","arguments":{"order_id":"O1"}}</tool_call>'
    validate_raw_actions({"raw_outputs": [raw], "actions": [encode_json(parse_model_action(raw, "native")), "CONTEXT_LIMIT"]}, "native")
    with pytest.raises(ValueError, match="terminal"):
        validate_raw_actions({"raw_outputs": ['{"type":"answer","value":{}}'],
                              "actions": ['{"type":"answer","value":{}}', "CONTEXT_LIMIT"]}, "native")


@pytest.mark.parametrize("protocol", ["explicit_json", "native"])
@pytest.mark.parametrize("number", ["1e999", "-1e999"])
def test_strict_protocol_rejects_exponent_overflow(protocol, number):
    with pytest.raises(ValueError, match="Non-finite JSON number"):
        parse_model_action('{"type":"answer","value":{"x":' + number + '}}', protocol)


def test_replay_refreshes_changed_output_hashes_and_keeps_previous_evidence(tmp_path, monkeypatch):
    run_dir, _, record = make_run(tmp_path, monkeypatch)
    (run_dir / "stdout.log").write_text("original generation log\n")
    original_hashes = {name: sha256(run_dir / name)
                       for name in ["trajectories.jsonl", "metrics.json", "stdout.log"]}
    record["output_sha256"] = dict(original_hashes)
    write_json(run_dir / "run.json", record)
    replay(run_dir)
    updated = json.loads((run_dir / "run.json").read_text())
    assert updated["output_sha256"] == {name: sha256(run_dir / name) for name in original_hashes}
    assert updated["output_sha256"]["stdout.log"] == original_hashes["stdout.log"]
    assert updated["output_sha256"]["metrics.json"] != original_hashes["metrics.json"]
    assert updated["evaluation_replay"]["old_trajectories_sha256"] == original_hashes["trajectories.jsonl"]
    assert updated["evaluation_replay"]["old_metrics_sha256"] == original_hashes["metrics.json"]


def test_replay_does_not_refresh_a_previously_tampered_output_hash(tmp_path, monkeypatch):
    run_dir, _, record = make_run(tmp_path, monkeypatch)
    record["output_sha256"] = {name: sha256(run_dir / name)
                               for name in ["trajectories.jsonl", "metrics.json"]}
    write_json(run_dir / "run.json", record)
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["retained_metric"] = "tampered after supervisor settlement"
    write_json(metrics_path, metrics)
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(ValueError, match="Recorded output checksum mismatch: metrics.json"):
        replay(run_dir)
    assert before == {path.name: path.read_bytes() for path in run_dir.iterdir()}


def _add_prompt_evidence(run_dir, row, record):
    metadata = prompt_profile_metadata("retry_explicit")
    record.update(metadata)
    row.update(metadata)
    write_json(run_dir / "run.json", record)
    write_jsonl(run_dir / "trajectories.jsonl", [row])
    metrics = json.loads((run_dir / "metrics.json").read_text())
    metrics.update(metadata, trajectories_sha256=sha256(run_dir / "trajectories.jsonl"))
    write_json(run_dir / "metrics.json", metrics)
    return metadata


def test_replay_preserves_prompt_profile_evidence(tmp_path, monkeypatch):
    run_dir, row, record = make_run(tmp_path, monkeypatch)
    metadata = _add_prompt_evidence(run_dir, row, record)
    metrics = replay(run_dir)
    updated = read_jsonl(run_dir / "trajectories.jsonl")[0]
    for key, value in metadata.items():
        assert metrics[key] == updated[key] == value


@pytest.mark.parametrize("location,key,value", [
    ("run.json", "prompt_profile", "unknown"),
    ("run.json", "prompt_profile_sha256", "changed"),
    ("metrics.json", "prompt_profile_version", "different"),
    ("trajectories.jsonl", "prompt_profile", "standard"),
    ("trajectories.jsonl", "prompt_profile_sha256", None),
])
def test_replay_rejects_changed_or_incomplete_prompt_evidence_before_writing(
        tmp_path, monkeypatch, location, key, value):
    run_dir, row, record = make_run(tmp_path, monkeypatch)
    _add_prompt_evidence(run_dir, row, record)
    path = run_dir / location
    data = json.loads(path.read_text())
    if value is None:
        del data[key]
    else:
        data[key] = value
    write_json(path, data) if location != "trajectories.jsonl" else write_jsonl(path, [data])
    if location == "trajectories.jsonl":
        metrics = json.loads((run_dir / "metrics.json").read_text())
        metrics["trajectories_sha256"] = sha256(path)
        write_json(run_dir / "metrics.json", metrics)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    with pytest.raises(ValueError, match="[Pp]rompt"):
        replay(run_dir)
    assert before == {p.name: p.read_bytes() for p in run_dir.iterdir()}
