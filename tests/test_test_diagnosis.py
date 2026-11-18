from copy import deepcopy
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler
from threading import Thread

import pytest

from tool_calling_lab import comparison
from tool_calling_lab.demo_server import make_server
from tool_calling_lab.io import write_json, write_jsonl
from tool_calling_lab.protocol import encode_json, parse_model_actions
from tool_calling_lab.test_diagnosis import junit_tasks

REPORT = Path(__file__).resolve().parents[1] / "examples/test_diagnosis/pytest.xml"


def test_report_contract_replays_original_failures_and_assigned_faults():
    tasks = junit_tasks(REPORT)
    assert len(tasks) == 4
    assert tasks[0]["goal"]["terminal"]["value"]["location"] == "tests/test_protocol.py:17"
    assert tasks[-1]["goal"]["terminal"]["value"]["evidence"] == "assert 0 == 1"
    report = comparison.compare("reference", "reference", junit_path=REPORT)
    assert report["baseline"]["fault_assignment_success"] == {"numerator": 2, "denominator": 2}
    assert report["baseline"]["recovery_given_exposure"] == {"numerator": 2, "denominator": 2}
    negative = comparison.compare("reference", "omit-retry", junit_path=REPORT)
    assert negative["regressed_task_ids"] == ["T001-fault", "T002-fault"]
    assert negative["candidate"]["successes"] == 2
    for task_id in negative["regressed_task_ids"]:
        assert comparison.replay_case(negative, task_id)["candidate"]["diagnosis"] == "missing_observed_retry"


@pytest.mark.parametrize("xml", ["<bad", "<testsuite><testcase/></testsuite>",
                                "<testsuite><testcase name='a'><error>no location</error></testcase></testsuite>"])
def test_invalid_or_unscorable_failures_are_explicit(tmp_path, xml):
    path = tmp_path / "report.xml"
    path.write_text(xml)
    with pytest.raises(ValueError):
        junit_tasks(path)


def call_message(calls):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": key, "type": "function", "function": {"name": name, "arguments": args}} for key, name, args in calls]}


def test_native_tools_keep_ids_observations_and_hidden_state_separate(tmp_path, monkeypatch):
    task = junit_tasks(REPORT)[0]
    seen = []

    def chat(config, payload, protocol):
        seen.append(deepcopy(payload))
        assert protocol == "chat_tools" and len(payload["tools"]) == 2
        turns = [m for m in payload["messages"] if m["role"] == "tool"]
        if not turns:
            return encode_json(call_message([("a", "inspect_test", '{"case_id":"T001"}')]))
        if len(turns) == 1:
            assert turns[0]["tool_call_id"] == "a"
            return encode_json(call_message([("b", "read_failure_log", '{"log_id":"L001"}')]))
        assert turns[-1]["tool_call_id"] == "b"
        return encode_json({"role": "assistant", "content": encode_json(task["goal"]["terminal"])})

    monkeypatch.setattr(comparison, "_chat", chat)
    path, suite = tmp_path / "model.json", tmp_path / "tasks.jsonl"
    write_json(path, {"endpoint": "http://127.0.0.1:1/chat", "model": "fixture", "protocol": "chat_tools"})
    write_jsonl(suite, [task])
    report = comparison.compare("reference", str(path), suite)
    assert report["candidate"]["successes"] == 1
    assert len(seen) == 3 and task["goal"]["terminal"]["value"]["evidence"] not in str(seen[0])
    assert task["system_prompt"] == seen[0]["messages"][0]["content"]
    case = comparison.replay_case(report, task["id"])
    assert case["candidate"]["chat_requests"]["turn_sha256"]
    report["other_live_cases"][task["id"]]["candidate"]["chat_requests"]["turn_sha256"].pop()
    with pytest.raises(ValueError, match="request sequence"):
        comparison.replay_case(report, task["id"])


def test_all_regressions_in_report_and_viewer_including_legacy_reports(tmp_path):
    tasks = junit_tasks(REPORT)
    path = tmp_path / "candidate.jsonl"
    write_jsonl(path, [{"task_id": t["id"], "raw_outputs": ["invalid"]} for t in reversed(tasks)])
    report = comparison.compare("reference", str(path), junit_path=REPORT)
    ids = report["regressed_task_ids"]
    assert len(ids) == 4 and list(report["additional_regressions"]) == ids[1:]
    file = tmp_path/"comparison.json"
    write_json(file, report)
    server = make_server(port=0, comparison_path=file)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        opener = build_opener(ProxyHandler({}))
        url = f"http://127.0.0.1:{server.server_port}/api/comparison"
        with opener.open(url) as response:
            assert json.load(response) == report
        with pytest.raises(HTTPError):
            opener.open(url+"?path=other")
        assert comparison.replay_regression(file, ids[-1])["candidate"]["success"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    legacy = deepcopy(report)
    del legacy["additional_regressions"]
    del legacy["other_live_cases"]
    assert comparison.replay_case(legacy)["task_id"] == ids[0]
    with pytest.raises(ValueError, match="No preserved trajectory"):
        comparison.replay_case(legacy, ids[1])
    del report["additional_regressions"][ids[-1]]
    write_json(file, report)
    with pytest.raises(ValueError, match="case index"):
        make_server(port=0, comparison_path=file)


@pytest.mark.parametrize("calls", [[("same", "a", "{}"), ("same", "b", "{}")],
                                   [("a", "x", "{")], [("a", "x", '{"x":1,"x":2}')],
                                   [("a", "x", "[]")]])
def test_native_malformed_batch_fails_as_a_whole(calls):
    with pytest.raises(ValueError):
        parse_model_actions(encode_json(call_message(calls)), "chat_tools")


def test_native_batches_preserve_assistant_call_ids(tmp_path, monkeypatch):
    task = junit_tasks(REPORT)[0]
    batch = call_message([("a", "inspect_test", '{"case_id":"T001"}'), ("b", "inspect_test", '{"case_id":"T001"}')])
    task["max_actions"] = 2
    cfg = tmp_path / "chat.json"
    write_json(cfg, {"endpoint": "http://localhost/chat", "model": "fixed", "protocol": "chat_tools"})
    monkeypatch.setattr(comparison, "_chat", lambda *_: encode_json(batch))
    meta, source = comparison._source(str(cfg), {})
    row = comparison._execute(task, meta, source)
    assert row["action_turns"] == [0, 0] and len(row["calls"]) == 2
    task["max_actions"] = 1
    row = comparison._execute(task, meta, source)
    assert row["actions"] == ["ACTION_LIMIT"] and not row["calls"]
