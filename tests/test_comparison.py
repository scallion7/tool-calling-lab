import json
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
from threading import Thread

import pytest

from tool_calling_lab.comparison import compare, replay_regression
from tool_calling_lab.data import reference_actions
from tool_calling_lab.demo import SCENARIOS, scenario_task
from tool_calling_lab.io import write_json, write_jsonl
from tool_calling_lab.protocol import encode_json


def predictions():
    return [{"task_id": task["id"], "raw_outputs": [encode_json(a) for a in reference_actions(task)]}
            for task in (scenario_task(key) for key in SCENARIOS)]


def test_cli_gate_and_offline_replay(tmp_path):
    base = [sys.executable, "-m", "tool_calling_lab.cli"]
    run = subprocess.run(base + ["compare", "--baseline", "reference", "--candidate", "omit-retry",
                                 "--fail-on-regression"], capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    data = json.loads(run.stdout)
    assert data["improved_task_ids"] == []
    assert data["regressed_task_ids"] == ["demo-retry"]
    assert (data["baseline"]["successes"], data["candidate"]["successes"]) == (3, 2)
    assert data["delta_fault_assignment_success_rate"] == -1
    assert data["first_regression"]["candidate"]["diagnosis"] == "missing_observed_retry"
    report = tmp_path / "comparison.json"
    report.write_text(run.stdout)
    replay = subprocess.run(base + ["replay-regression", str(report)], capture_output=True, text=True, check=True)
    assert json.loads(replay.stdout)["candidate"]["timeline"] == data["first_regression"]["candidate"]["timeline"]
    data["first_regression"]["baseline"]["timeline"][0]["observation"] = {}
    write_json(report, data)
    with pytest.raises(ValueError, match="Replay differs"):
        replay_regression(report)


def test_task_pairing_and_normal_regression_without_fault_exposure(tmp_path):
    rows = predictions()
    rows[2]["raw_outputs"] = ['{"type":"answer","value":{}}']
    left = deepcopy(rows)
    left[0]["raw_outputs"] = ["invalid"]
    rows[1]["raw_outputs"] = ["invalid"]
    p, q = tmp_path / "base.jsonl", tmp_path / "new.jsonl"
    write_jsonl(p, reversed(left))
    write_jsonl(q, rows)
    result = compare(str(p), str(q))
    assert result["delta_recovery_given_exposure"] is None
    assert result["delta_fault_assignment_success_rate"] == 0
    assert result["regressed_task_ids"] == ["demo-dependency"]
    assert result["improved_task_ids"] == ["demo-lookup"]
    assert result["delta_success_rate"] == 0
    report = tmp_path / "comparison.json"
    write_json(report, result)
    assert replay_regression(report)["task_id"] == "demo-dependency"


@pytest.mark.parametrize("defect", ["duplicate", "missing", "trailing", "contradictory", "extra", "incomplete"])
def test_import_rejects_inconsistent_predictions(tmp_path, defect):
    rows = predictions()
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "missing":
        rows.pop()
    elif defect == "incomplete":
        rows[0]["raw_outputs"].pop()
    elif defect == "extra":
        rows.append(dict(rows[0], task_id="out-of-suite"))
    elif defect == "trailing":
        rows[0]["raw_outputs"].append("after terminal")
    else:
        rows[0]["success"] = False
    path = tmp_path / "input.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError):
        compare("reference", str(path))


def test_live_prompt_pair_uses_prior_observations_and_replays_without_endpoint(tmp_path):
    seen = []
    task = scenario_task("retry")
    actions = list(map(encode_json, reference_actions(task)))

    class Chat(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            seen.append((request["model"], deepcopy(messages)))
            count = sum(m["role"] == "assistant" for m in messages)
            omit = "SKIP_RETRY" in messages[0]["content"]
            content = actions[-1] if count and omit else actions[count]
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Chat)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        left, right = tmp_path / "base.json", tmp_path / "candidate.json"
        write_json(left, {"model": "a", "endpoint": endpoint})
        write_json(right, {"model": "b", "endpoint": endpoint, "system_suffix": "SKIP_RETRY"})
        suite = tmp_path / "tasks.jsonl"
        write_jsonl(suite, [task])
        result = compare(str(left), str(right), suite)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(seen) == 5
    for _, messages in seen:
        assert set(messages[0]) == {"role", "content"}
        assert messages[1] == {"role": "user", "content": task["user"]}
        assert "2026-11-20" not in messages[0]["content"] and "fault_plan" not in str(messages)
    assert 'transient_error' in seen[1][1][-1]["content"]
    assert result["baseline"]["model"] == "a" and result["candidate"]["model"] == "b"
    report = tmp_path / "report.json"
    write_json(report, result)
    assert replay_regression(report)["candidate"]["diagnosis"] == "missing_observed_retry"


def test_zero_fault_suite_and_context_failure(tmp_path):
    task = scenario_task("lookup")
    path, suite = tmp_path / "outputs.jsonl", tmp_path / "tasks.jsonl"
    write_jsonl(suite, [task])
    write_jsonl(path, [{"task_id": task["id"], "raw_outputs": [], "actions": ["CONTEXT_LIMIT"], "action_turns": [0]}])
    result = compare("reference", str(path), suite)
    assert result["delta_fault_assignment_success_rate"] is None
    assert result["first_regression"]["candidate"]["failure"] == "context_limit"
