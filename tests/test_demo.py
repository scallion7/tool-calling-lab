import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.demo import (catalog, live_demo, project_summary, reference_demo,
                                   saved_demo, scenario_task)
from tool_calling_lab.demo_server import make_server
from tool_calling_lab.evaluation import evaluate, summarize
from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json, prompt_profile_metadata


def urlopen(request):
    # Local integration tests must not inherit a corporate HTTP proxy.
    return build_opener(ProxyHandler({})).open(request, timeout=5)


@pytest.mark.parametrize("scenario", ["lookup", "dependency", "retry"])
def test_reference_is_real_execution_without_model_cost_claim(scenario):
    before = scenario_task(scenario)
    result = reference_demo(scenario)
    assert result["evidence_type"] == "reference_execution"
    assert result["success"] is True
    assert all(result["costs"][name] is None for name in ("input_tokens", "generated_tokens", "latency_seconds"))
    observations = [event["observation"] for event in result["timeline"] if "observation" in event]
    assert len(observations) == result["costs"]["tool_calls"]
    assert scenario_task(scenario) == before
    if scenario == "retry":
        assert observations[0]["retryable"] is True and "error" not in observations[1]
        assert result["controlled_recovery"]["observed_retries"] == 1


def test_reference_negative_controls_do_not_hide_failure():
    missed = reference_demo("retry", "omit_retry")
    assert not missed["success"]
    assert missed["controlled_recovery"]["injected"] == 1
    assert missed["controlled_recovery"]["observed_retries"] == 0
    for scenario in ("lookup", "dependency", "retry"):
        result = reference_demo(scenario, "wrong_answer")
        assert not result["success"]
        assert result["timeline"][-1]["action"]["value"] == {"incorrect_demo_value": True}
    with pytest.raises(ValueError):
        reference_demo("lookup", "omit_retry")


def test_reference_variants_do_not_modify_goal_or_later_calls():
    good = reference_demo("retry")
    reference_demo("retry", "wrong_answer")
    reference_demo("retry", "omit_retry")
    assert reference_demo("retry") == good


def saved_fixture(tmp_path, profile=None):
    task = scenario_task("retry")
    dataset, manifest = tmp_path / "tasks.jsonl", tmp_path / "manifest.json"
    write_jsonl(dataset, [task])
    write_json(manifest, {"files": {"dev": {"path": str(dataset), "sha256": sha256(dataset)}}})
    actions = reference_actions(task)
    row = evaluate(task, actions, 4, action_turns=list(range(len(actions))))
    row.update(actions=[encode_json(action) for action in actions], protocol="legacy",
               raw_outputs=[encode_json(action) for action in actions],
               action_turns=list(range(len(actions))), latency_seconds=1.25,
               token_counts=[{"input_tokens": 20 + i, "generated_tokens": 2} for i in range(len(actions))],
               generated_token_ids=[[7, 8] for _ in actions])
    record = {"run_id": "DEMO-fixture", "kind": "eval", "status": "completed", "split": "dev",
              "manifest": str(manifest), "manifest_sha256": sha256(manifest), "git_commit": "fixture",
              "limit_tasks": None, "protocol": "legacy"}
    if profile is not None:
        row.update(prompt_profile_metadata(profile))
        record.update(prompt_profile_metadata(profile))
    directory = tmp_path / "runs" / "DEMO-fixture"
    write_jsonl(directory / "trajectories.jsonl", [row])
    metrics = summarize([row])
    metrics["trajectories_sha256"] = sha256(directory / "trajectories.jsonl")
    if profile is not None:
        metrics.update(prompt_profile_metadata(profile))
    write_json(directory / "metrics.json", metrics)
    record["output_sha256"] = {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}
    write_json(directory / "run.json", record)
    return directory, task, row, record


def refresh_fixture(directory, row, record):
    write_jsonl(directory / "trajectories.jsonl", [row])
    metrics = json.loads((directory / "metrics.json").read_text())
    metrics.update(summarize([row]), trajectories_sha256=sha256(directory / "trajectories.jsonl"))
    write_json(directory / "metrics.json", metrics)
    record["output_sha256"] = {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}
    write_json(directory / "run.json", record)


@pytest.mark.parametrize("profile", [None, "standard", "retry_explicit"])
def test_saved_evidence_is_read_only_and_has_actual_costs(tmp_path, profile):
    directory, task, _, _ = saved_fixture(tmp_path, profile)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = saved_demo(tmp_path, "DEMO-fixture", task["id"])
    assert result["evidence_type"] == "saved_model" and result["success"]
    assert result["costs"] == {"input_tokens": 63, "generated_tokens": 6, "latency_seconds": 1.25,
                               "tool_calls": 2, "actions": 3}
    assert result["timeline"][0]["observation"]["error"] == "transient_error"
    assert result["post_tool_diagnostics"]["outcome_given_observed_inputs"] == "task_success"
    assert result["sources"]["trajectory_sha256"] == sha256(directory / "trajectories.jsonl")
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_saved_checksum_change_rejected_without_repair(tmp_path):
    directory, task, row, _ = saved_fixture(tmp_path)
    row["latency_seconds"] = 100
    write_jsonl(directory / "trajectories.jsonl", [row])
    before = {p: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(ValueError, match="checksum"):
        saved_demo(tmp_path, "DEMO-fixture", task["id"])
    assert before == {p: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("defect", ["tokens", "calls", "raw", "latency", "profile"])
def test_saved_rejects_contradictory_evidence_even_with_refreshed_files(tmp_path, defect):
    directory, task, row, record = saved_fixture(tmp_path, "standard")
    if defect == "tokens":
        row["generated_token_ids"][0].append(9)
    elif defect == "calls":
        row["calls"][-1]["result"]["eta"] = "wrong"
    elif defect == "raw":
        row["raw_outputs"][-1] = '{"type":"answer","value":{}}'
    elif defect == "latency":
        row["latency_seconds"] = float("nan")
    else:
        row["prompt_profile"] = "retry_explicit"
    refresh_fixture(directory, row, record)
    with pytest.raises(ValueError):
        saved_demo(tmp_path, "DEMO-fixture", task["id"])


def test_saved_rejects_duplicate_task_rows(tmp_path):
    directory, task, row, record = saved_fixture(tmp_path)
    write_jsonl(directory / "trajectories.jsonl", [row, row])
    metrics = summarize([row])
    metrics.update(tasks=2, successes=2)
    metrics["trajectories_sha256"] = sha256(directory / "trajectories.jsonl")
    write_json(directory / "metrics.json", metrics)
    record["output_sha256"] = {name: sha256(directory / name) for name in ("metrics.json", "trajectories.jsonl")}
    write_json(directory / "run.json", record)
    with pytest.raises(ValueError, match="coverage"):
        saved_demo(tmp_path, "DEMO-fixture", task["id"])


def test_live_dirty_source_fails_before_artifact_creation(tmp_path, monkeypatch):
    monkeypatch.setattr("tool_calling_lab.demo.subprocess.check_output", lambda *a, **kw: " M demo.py\n")
    with pytest.raises(ValueError, match="Commit changes before"):
        live_demo("retry", "DEMO-live", budget=tmp_path / "absent-budget.json")
    assert list(tmp_path.iterdir()) == []


def test_live_delegates_to_existing_supervisor_without_private_run_path(tmp_path, monkeypatch):
    budget, config = tmp_path / "budget.json", tmp_path / "model.json"
    write_json(budget, {"artifact_root": str(tmp_path / "artifacts")})
    write_json(config, {"seed": 42})
    monkeypatch.setattr("tool_calling_lab.demo.subprocess.check_output", lambda *a, **kw: "")
    received = []
    monkeypatch.setattr("tool_calling_lab.runtime.supervise", received.append)
    monkeypatch.setattr("tool_calling_lab.demo.saved_demo", lambda *a: {"evidence_type": "saved_model", "success": False})
    result = live_demo("retry", "DEMO-live", budget=budget, config=config, protocol="native",
                       prompt_profile="retry_explicit", adapter="/adapter", hours=.08)
    assert len(received) == 1
    args = received[0]
    assert (args.kind, args.run_id, args.hours, args.adapter, args.prompt_profile) == (
        "eval", "DEMO-live", .08, "/adapter", "retry_explicit")
    manifest = json.loads(Path(args.manifest).read_text())
    dataset = Path(manifest["files"]["dev"]["path"])
    assert manifest["purpose"] == "live_demonstration_not_research_holdout"
    assert sha256(dataset) == manifest["files"]["dev"]["sha256"]
    assert result["evidence_type"] == "live_model" and result["success"] is False


@pytest.fixture
def server(tmp_path):
    instance = make_server(tmp_path, tmp_path / "no-report.json", port=0)
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(instance.server_port)
    finally:
        instance.shutdown()
        instance.server_close()
        thread.join(timeout=2)


def test_http_has_offline_reference_ui_without_server_artifacts(server):
    with urlopen(server + "/") as response:
        html = response.read().decode()
        assert "CPU参考执行" in html and "历史真实模型" in html
        assert "textContent" in html and "innerHTML" not in html
        assert response.headers["X-Frame-Options"] == "DENY"
    with urlopen(server + "/api/reference?scenario=retry&variant=omit_retry") as response:
        result = json.load(response)
        assert result["evidence_type"] == "reference_execution" and not result["success"]
    with urlopen(server + "/api/catalog") as response:
        result = json.load(response)
        assert result["http_read_only"] is True
        for pair in result["saved_comparisons"]:
            for side in ("left", "right"):
                case = pair[side]
                assert case["available"]
                with urlopen(server + f"/api/saved?run_id={case['run_id']}&task_id={case['task_id']}") as reply:
                    trace = json.load(reply)
                assert trace["sources"]["artifact"] == "packaged_excerpt"
                assert trace["timeline"][0]["raw_model_output"]
                assert trace["timeline"][0]["observation"]
                if pair["id"] == "recovery":
                    assert trace["success"] is (side == "right")
    with urlopen(server + "/api/summary") as response:
        assert json.load(response)["available"] is False
    with pytest.raises(HTTPError) as exc:
        urlopen(server + "/api/results/r6")
    assert exc.value.code == 404


@pytest.mark.parametrize("path", ["/../../configs/budget.json", "/api/live", "/api/catalog?root=/tmp", "/api/reference?scenario=retry&scenario=lookup"])
def test_http_rejects_unknown_routes_or_ambiguous_queries(server, path):
    with pytest.raises(HTTPError) as error:
        urlopen(server + path)
    assert error.value.code in (400, 404)


def test_http_refuses_write_and_nonlocal_host(server):
    with pytest.raises(HTTPError) as error:
        urlopen(Request(server + "/api/live", method="POST", data=b"{}"))
    assert error.value.code == 405
    with pytest.raises(HTTPError) as error:
        urlopen(Request(server + "/api/catalog", headers={"Host": "external.example"}))
    assert error.value.code == 403


def test_nonloopback_listener_rejected(tmp_path):
    for host in ("0.0.0.0", "192.168.1.1", "example.com"):
        with pytest.raises(ValueError, match="loopback"):
            make_server(tmp_path, host=host, port=0)


def test_summary_reads_canonical_numbers_and_keeps_incomplete_null(tmp_path):
    report = tmp_path / "report.json"
    write_json(report, {"runs": [{"run_id": "real"}], "total_gpu_hours": .2, "remaining_gpu_hours": 11.8,
        "retry_comparison": {"methods": {"example": {"test": {"mean_success_rate": .5, "tasks_per_seed": 10},
            "recovery_test": {"by_condition": {"fault": {"mean_success_rate": .25, "tasks_per_seed": 4}}}}}},
        "prompt_comparison": {"planned_runs": 48, "completed_runs": 0, "complete": False,
                              "success_assessment": {"status": "incomplete", "supported": None}}})
    before = report.read_bytes()
    result = project_summary(report)
    assert result["r4_methods"][0]["fault_assignment_success_rate"] == .25
    assert result["r5"]["success_assessment"]["supported"] is None
    assert result["total_gpu_hours"] == .2
    assert report.read_bytes() == before


def test_comparison_binds_archived_run_to_task_state_and_hashes(tmp_path):
    from tool_calling_lab.comparison import compare

    directory, task, _, _ = saved_fixture(tmp_path)
    suite = tmp_path / "tasks.jsonl"
    original = suite.read_bytes()
    assert compare("reference", str(directory), suite)["regressed_task_ids"] == []
    other = tmp_path / "other.jsonl"
    task["state"]["shipping"]["DEMO-ORDER"]["eta"] = "2027-01-01"
    write_jsonl(other, [task])
    with pytest.raises(ValueError, match="different task inputs"):
        compare("reference", str(directory), other)
    assert suite.read_bytes() == original
    (directory / "trajectories.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        compare("reference", str(directory), suite)
