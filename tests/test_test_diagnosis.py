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


def test_ordered_tools_require_successful_observation_and_replay(tmp_path, monkeypatch):
    task = junit_tasks(REPORT)[1]
    trace = task["reference_trace"]
    requests = []

    def chat(_, payload, protocol):
        assert protocol == "chat_tools"
        index = len(requests)
        available = [item["function"]["name"] for item in payload["tools"]]
        requests.append(available)
        action = trace[index]
        if index == 2:
            assert json.loads(payload["messages"][-1]["content"])["error"] == "transient_error"
        if action["type"] == "answer":
            return encode_json({"role": "assistant", "content": encode_json(action)})
        return encode_json(call_message([(str(index), action["tool"], encode_json(action["arguments"]))]))

    monkeypatch.setattr(comparison, "_chat", chat)
    config = tmp_path / "model.json"
    write_json(config, {"endpoint": "http://localhost/chat", "model": "fixture", "protocol": "chat_tools",
                        "tool_sequence": ["inspect_test", "read_failure_log"]})
    tasks = tmp_path / "tasks.jsonl"
    write_jsonl(tasks, [task])
    report = comparison.compare("reference", str(config), tasks)
    assert requests == [["inspect_test"], ["read_failure_log"], ["read_failure_log"], []]
    assert report["candidate"]["pytest_diagnosis"] == {"read_success": 1, "fault_exposed": 1, "observed_retry": 1}
    assert comparison.replay_case(report, task["id"])["candidate"]["success"]

    batch = call_message([("a", "inspect_test", '{"case_id":"T001"}'),
                          ("b", "read_failure_log", '{"log_id":"L001"}')])
    monkeypatch.setattr(comparison, "_chat", lambda *_: encode_json(batch))
    rejected = comparison.compare("reference", str(config), tasks)
    case = comparison.replay_case(rejected, task["id"])["candidate"]
    assert case["actions"] == ["TOOL_UNAVAILABLE"]
    assert not case["controlled_recovery"]["injected"]
    assert case["failure"] == "tool_unavailable"


def test_ordered_tools_do_not_advance_after_lookup_error(tmp_path, monkeypatch):
    task = junit_tasks(REPORT)[0]
    requests = []
    responses = [call_message([("a", "inspect_test", '{"case_id":"missing"}')]),
                 call_message([("b", "read_failure_log", '{"log_id":"L001"}')])]
    def chat(_, payload, _protocol):
        requests.append([tool["function"]["name"] for tool in payload["tools"]])
        return encode_json(responses.pop(0))
    monkeypatch.setattr(comparison, "_chat", chat)
    config = tmp_path / "model.json"
    write_json(config, {"endpoint": "http://localhost/chat", "model": "fixture", "protocol": "chat_tools",
                        "tool_sequence": ["inspect_test", "read_failure_log"]})
    meta, source = comparison._source(str(config), {task["id"]: task})
    row = comparison._execute(task, meta, source)
    assert requests == [["inspect_test"], ["inspect_test"]]
    assert row["actions"][-1] == "TOOL_UNAVAILABLE"
    assert len(row["calls"]) == 1


def test_structured_answer_schema_is_checked_before_scoring_and_replay(tmp_path, monkeypatch):
    task = junit_tasks(REPORT)[0]
    task["goal"] = {"terminal": {"type": "answer", "value": {"total": 17}}, "required_calls": []}
    task["family"] = "structured_answer_fixture"
    config = tmp_path / "model.json"
    write_json(config, {"endpoint": "http://localhost/chat", "model": "fixture", "protocol": "chat_tools",
                        "answer_field": "total", "omit_tools": ["read_failure_log"]})
    tasks = tmp_path / "tasks.jsonl"
    write_jsonl(tasks, [task])
    for args, expected in (('{"total":17}', True), ('{"total":17.0}', False), ('{"total":true}', False), ('{"total":"17"}', False),
                           ('{"total":17,"extra":0}', False), ('{"total":18}', False)):
        def chat(_, payload, _protocol):
            specs = {tool["function"]["name"]: tool["function"]["parameters"] for tool in payload["tools"]}
            assert set(specs) == {"inspect_test", "submit_answer"}
            assert specs["submit_answer"]["properties"] == {"total": {"type": "integer"}}
            return encode_json(call_message([("final", "submit_answer", args)]))
        monkeypatch.setattr(comparison, "_chat", chat)
        report = comparison.compare(str(config), str(config), tasks)
        case = comparison.replay_case(report, task["id"])["candidate"]
        assert case["success"] == expected
        assert len(case["timeline"]) == 1 and "observation" not in case["timeline"][0]

    standalone = encode_json({"role": "assistant", "content": '{"type":"answer","value":{"total":17}}'})
    with pytest.raises(ValueError, match="submit_answer"):
        parse_model_actions(standalone, "chat_tools", answer_field="total")
