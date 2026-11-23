"""Paired execution regression checks on the same ordered tool tasks."""
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen
from urllib.parse import urlsplit

from .data import reference_actions
from .demo import SCENARIOS, _timeline, scenario_task
from .demo_server import is_loopback
from .test_diagnosis import junit_tasks
from .evaluation import equal, evaluate, summarize
from .io import read_jsonl, sha256
from .post_tool_diagnostics import post_tool_diagnostics
from .protocol import (PROTOCOLS, apply_generation_failure, chat_template_kwargs, encode_json, execute_model_turn,
                       initial_messages)
from .replay import validate_raw_actions
from .sandbox import Sandbox

CHAT_OPTIONS = {"tool_sequence", "omit_tools", "answer_field"}


def _by_id(rows, field):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each task or prediction must be a JSON object")
        key = row[field]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key}")
        result[key] = row
    return result


def _check_archive(path, tasks):
    """Bind lab-generated trajectory files to their recorded dataset and run."""
    record = json.loads(path.with_name("run.json").read_text())
    if record["kind"] != "eval" or record["status"] != "completed":
        raise ValueError("Comparison requires completed evaluation runs")
    metrics_path = path.with_name("metrics.json")
    metrics = json.loads(metrics_path.read_text())
    if (sha256(path) != metrics["trajectories_sha256"]
            or sha256(record["manifest"]) != record["manifest_sha256"]):
        raise ValueError("Archived evaluation checksum mismatch")
    for name, item in ((path.name, path), ("metrics.json", metrics_path)):
        if record.get("output_sha256") and sha256(item) != record["output_sha256"].get(name):
            raise ValueError(f"Archived output checksum mismatch: {name}")
    dataset = json.loads(Path(record["manifest"]).read_text())["files"][record["split"]]
    if sha256(dataset["path"]) != dataset["sha256"]:
        raise ValueError("Archived task checksum mismatch")
    archived = read_jsonl(dataset["path"])[:record.get("limit_tasks") or None]
    if not equal(_by_id(archived, "id"), tasks):
        raise ValueError("Archived run used different task inputs")
    return record


def _source(spec, tasks):
    if spec in ("reference", "omit-retry"):
        return {"kind": "reference_fixture", "variant": spec}, {}
    path = Path(spec).expanduser()
    if path.suffix == ".json":
        cfg = json.loads(path.read_text())
        if not isinstance(cfg, dict) or set(cfg) - ({"endpoint", "model", "system_suffix", "protocol"} | CHAT_OPTIONS):
            raise ValueError("Unrecognized model config fields")
        parsed = urlsplit(cfg.get("endpoint", ""))
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Supply an explicit HTTP chat completions endpoint")
        if not isinstance(cfg.get("model"), str) or not cfg["model"].strip() or not isinstance(cfg.get("system_suffix", ""), str):
            raise ValueError("Invalid model or system_suffix in model config")
        protocol = cfg.get("protocol", "legacy")
        if protocol not in ("legacy", "chat_tools"):
            raise ValueError("Endpoint protocol must be legacy or chat_tools")
        options = {key: cfg[key] for key in sorted(CHAT_OPTIONS & cfg.keys())}
        _validate_chat_options(options, protocol, tasks.values())
        return {"kind": "chat_endpoint", "protocol": protocol, "model": cfg["model"],
                "config_sha256": sha256(path), **options}, cfg

    archive = None
    if path.is_dir():
        path = path / "trajectories.jsonl"
        if not path.with_name("run.json").is_file():
            raise ValueError("Run directory is missing run.json")
    if path.name == "trajectories.jsonl" and path.with_name("run.json").is_file():
        archive = _check_archive(path, tasks)
    rows = _by_id(read_jsonl(path), "task_id")
    if rows.keys() != tasks.keys():
        missing, extra = sorted(tasks.keys() - rows.keys()), sorted(rows.keys() - tasks.keys())
        raise ValueError(f"Prediction coverage mismatch: missing={missing}, extra={extra}")
    metadata = {"kind": "recorded_outputs", "path": str(path), "sha256": sha256(path)}
    if archive:
        metadata.update(run_id=archive["run_id"], protocol=archive.get("protocol", "legacy"),
                        prompt_profile=archive.get("prompt_profile", "standard"))
    return metadata, rows


def _validate_chat_options(options, protocol, tasks):
    if options and protocol != "chat_tools":
        raise ValueError("Tool and answer controls require the chat_tools protocol")
    if "tool_sequence" in options and "omit_tools" in options:
        raise ValueError("Use either tool_sequence or omit_tools")
    for key in ("tool_sequence", "omit_tools"):
        if key in options:
            names = options[key]
            if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
                    or len(set(names)) != len(names) or any(not set(names) <= task["tools"].keys() for task in tasks)):
                raise ValueError(f"{key} needs distinct declared tools")
    if "answer_field" in options:
        name = options["answer_field"]
        if not isinstance(name, str) or not name or any("submit_answer" in task["tools"] for task in tasks):
            raise ValueError("answer_field needs a field name and reserves the submit_answer tool")


def _payload(model, messages, tools, protocol):
    payload = {"model": model, "messages": messages, "temperature": 0,
               "max_tokens": 160, "stream": False}
    if protocol == "chat_tools":
        payload.update(chat_template_kwargs({"tools": tools}, "native_multi"))
    return payload


def _chat(config, payload, protocol):
    request = Request(config["endpoint"], data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        open_request = (build_opener(ProxyHandler({})).open
                        if is_loopback(urlsplit(config["endpoint"]).hostname) else urlopen)
        with open_request(request, timeout=60) as response:
            message = json.load(response)["choices"][0]["message"]
    except (URLError, TimeoutError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Chat endpoint did not return a completion: {exc}") from exc
    if not isinstance(message, dict):
        raise ValueError("Invalid chat response message")
    if protocol == "chat_tools":
        return encode_json(message)
    if message.get("tool_calls") or message.get("function_call"):
        # This endpoint adapter requests text JSON actions. Preserve a structured
        # reply in full so it scores as an invalid action under that protocol.
        return encode_json(message)
    if not isinstance(message.get("content"), str):
        raise ValueError("Chat response is missing text content")
    return message["content"]


def _score(task, protocol, actions, turns, outputs):
    row = apply_generation_failure(evaluate(task, actions, task["max_actions"], action_turns=turns), actions)
    row.update(protocol=protocol, actions=actions, action_turns=turns, raw_outputs=outputs)
    return row


def _execute(task, meta, source):
    kind = meta["kind"]
    saved = {}
    protocol = meta.get("protocol", "legacy")
    if kind == "recorded_outputs":
        saved = source[task["id"]]
        protocol = saved.get("protocol", meta.get("protocol", "legacy"))
        if protocol not in (*PROTOCOLS, "chat_tools") or ("protocol" in meta and protocol != meta["protocol"]):
            raise ValueError("Invalid or inconsistent prediction protocol")
        outputs = saved.get("raw_outputs")
        if not isinstance(outputs, list) or any(not isinstance(raw, str) for raw in outputs):
            raise ValueError("Predictions need raw_outputs as an array of per-turn strings")
    elif kind == "reference_fixture":
        trace = reference_actions(task)
        if meta["variant"] == "omit-retry" and task["state"].get("fault_plan"):
            reference = evaluate(task, trace, task["max_actions"], action_turns=list(range(len(trace))))
            retries = {event["observed_retry_call_index"] for event in reference["controlled_recovery"]["events"]}
            call_indices = [i for i, action in enumerate(trace) if action["type"] == "call"]
            omitted = {call_indices[i] for i in retries if i is not None}
            trace = [action for i, action in enumerate(trace) if i not in omitted]
        outputs = [encode_json(action) for action in trace]
    else:
        outputs = []

    actions, turns = [], []
    env = Sandbox(task["state"], task["tools"])
    messages = initial_messages(task, "native_multi" if protocol == "chat_tools" else protocol)
    if "system_prompt" in task or protocol == "chat_tools":
        system = task.get("system_prompt", '使用工具查询业务信息，最后输出 {"type":"answer","value":...} 或 clarify 动作。')
        if protocol == "legacy":
            system += "\n可用工具：" + encode_json(list(task["tools"].values()))
        messages[0]["content"] = system
    request_info = source if kind == "chat_endpoint" else saved.get("chat_requests")
    options = {key: request_info[key] for key in sorted(CHAT_OPTIONS) if request_info and key in request_info}
    _validate_chat_options(options, protocol, (task,))
    sequence = options.get("tool_sequence")
    omitted = options.get("omit_tools", ())
    answer_field = options.get("answer_field")
    sequence_step = 0
    tools_by_turn = [] if sequence or omitted else None
    request_hashes = []
    if request_info and request_info.get("system_suffix"):
        messages[0]["content"] += "\n" + request_info["system_suffix"]
    if answer_field is not None:
        messages[0]["content"] += f"\n最终答复必须调用 submit_answer，提交整数 {answer_field}，不输出文字或 JSON 答案。"
        answer_tool = {"name": "submit_answer", "description": "提交最终答案并结束任务",
                       "parameters": {"type": "object", "properties": {answer_field: {"type": "integer"}},
                                      "required": [answer_field], "additionalProperties": False}}
    more = True
    for turn in range(task["max_actions"]):
        if kind != "chat_endpoint" and turn >= len(outputs):
            break
        available = None
        if sequence:
            available = {name: task["tools"][name] for name in sequence[sequence_step:sequence_step + 1]}
        elif omitted:
            available = {name: spec for name, spec in task["tools"].items() if name not in omitted}
        if tools_by_turn is not None:
            tools_by_turn.append(list(available))
        if request_info:
            tools = task["tools"] if available is None else available
            if answer_field is not None:
                tools = {**tools, "submit_answer": answer_tool}
            payload = _payload(request_info["model"], messages, tools, protocol)
            request_hashes.append(hashlib.sha256(encode_json(payload).encode()).hexdigest())
            if kind == "chat_endpoint":
                outputs.append(_chat(source, payload, protocol))
        before_observations = len(messages)
        more = execute_model_turn(outputs[turn].strip(), protocol, actions, turns, messages, env,
                                  turn, task["max_actions"], available_tools=available, answer_field=answer_field)
        if sequence and any("error" not in json.loads(message["content"])
                            for message in messages[before_observations:] if message["role"] == "tool"):
            sequence_step += 1
        if not more:
            if turn + 1 < len(outputs):
                raise ValueError("Recorded output continues after termination or action limit")
            break

    if kind == "recorded_outputs" and more and saved.get("actions", [])[-1:] != ["CONTEXT_LIMIT"]:
        raise ValueError(f"Incomplete model turns for {task['id']}: missing the next completion")
    if "actions" in saved:
        validate_raw_actions(saved, protocol, task["max_actions"], tools_by_turn=tools_by_turn, answer_field=answer_field)
        if saved["actions"][-1:] == ["CONTEXT_LIMIT"] and saved["actions"][:-1] == actions:
            actions.append("CONTEXT_LIMIT")
            turns.append(len(outputs))
    row = _score(task, protocol, actions, turns, outputs)
    if request_info:
        row["chat_requests"] = {"model": request_info["model"], "system_suffix": request_info.get("system_suffix", ""),
                                "initial_system": messages[0]["content"], "turn_sha256": request_hashes}
        row["chat_requests"].update(options)
        if "chat_requests" in saved and saved["chat_requests"] != row["chat_requests"]:
            raise ValueError("Recorded request sequence differs from replay")
    validate_raw_actions(row, protocol, task["max_actions"], tools_by_turn=tools_by_turn, answer_field=answer_field)
    for key in ("actions", "action_turns", "success", "failure", "calls", "controlled_recovery"):
        if key in saved and not equal(row.get(key), saved[key]):
            raise ValueError(f"Supplied evidence disagrees with replay for {task['id']}: {key}")
    return row


def _side_summary(rows):
    stats = summarize(rows)
    recovery = stats.get("controlled_recovery", {})
    assigned = recovery.get("fault_assignment_success", {"numerator": 0, "denominator": 0})
    summary = {"successes": stats["successes"], "tasks": stats["tasks"], "success_rate": stats["task_success_rate"],
            "fault_assignment_success": assigned,
            "recovery_given_exposure": recovery.get("recovery_given_exposure", {"numerator": 0, "denominator": 0})}
    diagnosis = [row for row in rows if row["family"] == "pytest_diagnosis"]
    if diagnosis:
        summary["pytest_diagnosis"] = {
            "read_success": sum(any(call["tool"] == "read_failure_log" and "error" not in call["result"]
                                    for call in row["calls"]) for row in diagnosis),
            "fault_exposed": sum(bool(row.get("controlled_recovery", {}).get("injected")) for row in diagnosis),
            "observed_retry": sum(bool(row.get("controlled_recovery", {}).get("observed_retries")) for row in diagnosis),
        }
    return summary


def _difference(before, after):
    if not before["denominator"] or not after["denominator"]:
        return None
    return after["numerator"] / after["denominator"] - before["numerator"] / before["denominator"]


def _case_side(task, row):
    evidence = {key: row[key] for key in ("protocol", "raw_outputs", "actions", "action_turns", "success", "failure")}
    if "chat_requests" in row:
        evidence["chat_requests"] = row["chat_requests"]
    recovery = row.get("controlled_recovery", {})
    if recovery.get("injected") and not recovery["observed_retries"]:
        diagnosis = "missing_observed_retry"
    else:
        diagnosis = post_tool_diagnostics(task, row)["outcome_given_observed_inputs"] or row["failure"]
    return {**evidence, "diagnosis": diagnosis, "controlled_recovery": row.get("controlled_recovery"),
            "timeline": _timeline(task, row["actions"], row["calls"], row["action_turns"], row["raw_outputs"])}


def compare(baseline, candidate, task_path=None, junit_path=None):
    if junit_path is not None and task_path is not None:
        raise ValueError("Specify one task source")
    if junit_path is not None:
        suite = junit_tasks(junit_path)
    elif task_path is not None:
        suite = read_jsonl(Path(task_path).expanduser())
    else:
        suite = [scenario_task(name) for name in SCENARIOS]
    tasks = _by_id(suite, "id")
    if not tasks:
        raise ValueError("Comparison needs at least one task")
    for task in tasks.values():
        if type(task.get("max_actions")) is not int or task["max_actions"] <= 0:
            raise ValueError("Tasks must declare a positive integer action budget")
    sides = [_source(spec, tasks) for spec in (baseline, candidate)]
    rows = [[], []]
    improved, regressed = [], []
    first = None
    additional, live_cases = {}, {}
    live = any(meta["kind"] == "chat_endpoint" for meta, _ in sides)
    for task in tasks.values():
        before, after = [_execute(task, meta, source) for meta, source in sides]
        rows[0].append(before)
        rows[1].append(after)
        regression = before["success"] and not after["success"]
        if live or regression:
            case = {"task": task, "baseline": _case_side(task, before), "candidate": _case_side(task, after)}
        if live and not regression:
            live_cases[task["id"]] = case
        if regression:
            regressed.append(task["id"])
            if first is None:
                first = case
            else:
                additional[task["id"]] = case
        elif after["success"] and not before["success"]:
            improved.append(task["id"])
    left, right = map(_side_summary, rows)
    return {"suite": str(task_path or junit_path or "demo"),
            "suite_sha256": hashlib.sha256(encode_json(list(tasks.values())).encode()).hexdigest(),
            "baseline": {**sides[0][0], **left}, "candidate": {**sides[1][0], **right},
            "delta_success_rate": right["success_rate"] - left["success_rate"],
            "delta_fault_assignment_success_rate": _difference(left["fault_assignment_success"], right["fault_assignment_success"]),
            "delta_recovery_given_exposure": _difference(left["recovery_given_exposure"], right["recovery_given_exposure"]),
            "improved_task_ids": improved, "regressed_task_ids": regressed, "first_regression": first,
            "additional_regressions": additional, "other_live_cases": live_cases}


def replay_regression(report_path, task_id=None):
    return replay_case(json.loads(Path(report_path).read_text()), task_id)


def replay_case(report, task_id=None):
    case = report["first_regression"]
    ids = report["regressed_task_ids"]
    if case and ids[:1] != [case["task"]["id"]]:
        raise ValueError("Regression task does not match report order")
    if task_id is not None and (not case or case["task"]["id"] != task_id):
        case = report.get("additional_regressions", {}).get(task_id) or report.get("other_live_cases", {}).get(task_id)
        if not case or case["task"]["id"] != task_id:
            raise ValueError("No preserved trajectory for the selected task")
    if not case:
        raise ValueError("No regression in this comparison")
    task = case["task"]
    result = {"task_id": task["id"], "user": task["user"]}
    for side in ("baseline", "candidate"):
        evidence = case[side]
        row = _execute(task, {"kind": "recorded_outputs"}, {task["id"]: evidence})
        replayed = _case_side(task, row)
        if not equal(evidence, replayed):
            raise ValueError(f"Replay differs from the recorded regression: {side}")
        result[side] = replayed
    if (result["baseline"]["success"] and not result["candidate"]["success"]) != (task["id"] in ids):
        raise ValueError("Regression classification differs from replay")
    return result
