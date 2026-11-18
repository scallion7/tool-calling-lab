"""Portable reference demos and read-only views of real generation evidence."""
import argparse
from functools import lru_cache
import hashlib
from importlib.resources import files
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import subprocess

from .data import reference_actions
from .diagnostics import show_case
from .evaluation import equal, evaluate, parse_action
from .io import read_jsonl, sha256, write_json, write_jsonl
from .post_tool_diagnostics import post_tool_diagnostics
from .protocol import apply_generation_failure, encode_json, prompt_profile_metadata
from .replay import validate_prompt_profile, validate_raw_actions
from .sandbox import SEEN_TOOLS, TASK_CLOCK

SCENARIOS = {"lookup": "商品价格查询", "dependency": "订单到商品的依赖查询", "retry": "物流临时错误与重试"}
VARIANTS = ("reference", "omit_retry", "wrong_answer")
SAVED_COMPARISONS = (
    ("recovery", "恢复成功：同题历史模型对照", "recovery_test", "retry-recovery_test-shipping_eta_buffer-000-fault"),
    ("arithmetic", "重试之后仍然算错", "recovery_test", "retry-recovery_test-policy_remaining_days-003-fault"),
    ("format", "查询正确但最终格式失败", "test", "retry-test-order_product_payload-000"),
)


def scenario_task(name):
    """Small demo fixtures, never independent research-test evidence."""
    if name not in SCENARIOS:
        raise ValueError("Unknown demo scenario")
    task = {"id": "demo-" + name, "group": "demo:" + name, "family": name,
            "split": "dev", "version": "demo-fixtures-v1", "category": "demo",
            "max_actions": 4, "tools": deepcopy(SEEN_TOOLS),
            "state": {"clock": TASK_CLOCK,
                      "orders": {"DEMO-ORDER": {"product_id": "DEMO-PRODUCT", "total": 38,
                                                "category": "日用品", "status": "in_transit", "delivered_days": 0}},
                      "products": {"DEMO-PRODUCT": {"name": "演示水杯", "price": 19, "category": "日用品"}},
                      "shipping": {"DEMO-ORDER": {"eta": "2026-11-20", "carrier": "演示承运商", "status": "in_transit"}}}}
    product = {"tool": "get_product", "arguments": {"product_id": "DEMO-PRODUCT"}}
    if name == "lookup":
        task["user"] = '查询商品DEMO-PRODUCT。最终answer的value只包含price，复制工具返回的价格。'
        calls, value = [product], {"price": 19}
    elif name == "dependency":
        task["user"] = '先查询订单DEMO-ORDER，收到返回后按product_id查询商品。最终answer的value只含name和price。'
        calls = [{"tool": "get_order", "arguments": {"order_id": "DEMO-ORDER"}}, product]
        value = {"name": "演示水杯", "price": 19}
    else:
        task["user"] = '查询订单DEMO-ORDER的物流。最终answer的value只包含eta，复制真实物流返回的日期。'
        calls = [{"tool": "get_shipping", "arguments": {"order_id": "DEMO-ORDER"}}]
        value = {"eta": "2026-11-20"}
        task["state"]["fault_plan"] = deepcopy(calls)
        task["recovery"] = {"pair_id": "demo-retry", "condition": "fault"}
    task["goal"] = {"required_calls": calls, "terminal": {"type": "answer", "value": value}}
    if name == "dependency":
        task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    task["reference_trace"] = [{"type": "call", **deepcopy(call)} for call in calls]
    if name == "retry":
        task["reference_trace"].append(deepcopy(task["reference_trace"][-1]))
    task["reference_trace"].append(deepcopy(task["goal"]["terminal"]))
    return task


def _timeline(task, actions, calls, turns=None, raw_outputs=None):
    events, cursor, ended = [], 0, False
    for index, raw in enumerate(actions):
        turn = turns[index] if turns is not None else None
        event = {"action_index": index, "generation_turn": turn, "raw_action": raw,
                 "executed": not ended and index < task["max_actions"]}
        if raw_outputs is not None and turn is not None and turn < len(raw_outputs):
            event["raw_model_output"] = raw_outputs[turn]
        try:
            action = parse_action(raw)
        except (ValueError, TypeError):
            event.update(kind="limit" if raw in ("CONTEXT_LIMIT", "ACTION_LIMIT") else "invalid", action=None)
            ended = True
        else:
            event.update(kind=action["type"], action=action)
            if action["type"] == "call" and event["executed"]:
                if cursor >= len(calls):
                    raise ValueError("Missing executed tool observation")
                call = calls[cursor]
                if not equal({k: call[k] for k in ("tool", "arguments")},
                             {k: action[k] for k in ("tool", "arguments")}):
                    raise ValueError("Tool observations do not follow action order")
                event["observation"] = call["result"]
                cursor += 1
            if action["type"] != "call":
                ended = True
        events.append(event)
    if cursor != len(calls):
        raise ValueError("Unaccounted tool observation")
    return events


def reference_demo(scenario="retry", variant="reference"):
    if variant not in VARIANTS:
        raise ValueError("Unknown reference demonstration variant")
    if variant == "omit_retry" and scenario != "retry":
        raise ValueError("omit_retry applies only to the retry scenario")
    task = scenario_task(scenario)
    actions = reference_actions(task)
    if variant == "omit_retry":
        actions.pop(-2)
    elif variant == "wrong_answer":
        actions[-1] = {"type": "answer", "value": {"incorrect_demo_value": True}}
    turns = list(range(len(actions)))
    result = evaluate(task, actions, task["max_actions"], action_turns=turns)
    encoded = [encode_json(action) for action in actions]
    return {"evidence_type": "reference_execution", "label": "CPU参考执行（不是模型输出）",
            "scenario": scenario, "variant": variant, "task_id": task["id"], "user": task["user"],
            "protocol": "canonical_actions", "prompt_profile": None,
            "success": result["success"], "failure": result["failure"],
            "timeline": _timeline(task, encoded, result["calls"], turns),
            "controlled_recovery": result.get("controlled_recovery"),
            "costs": {"input_tokens": None, "generated_tokens": None, "latency_seconds": None,
                        "tool_calls": len(result["calls"]), "actions": len(actions)},
            "sources": {"definition": "tool_calling_lab.demo.scenario_task"},
            "scope": "Fixed reference or deliberately incorrect actions executed by the real sandbox/evaluator; not model performance."}


def saved_demo(root, run_id, task_id):
    """Read and recheck saved evidence without refreshing hashes or scores."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    if not (Path(root).expanduser() / "runs" / run_id).exists():
        return _portable_demo(run_id, task_id)
    case = show_case(root, run_id, task_id)
    directory = Path(root).expanduser() / "runs" / run_id
    record = json.loads((directory / "run.json").read_text())
    metrics = json.loads((directory / "metrics.json").read_text())
    for name in ("metrics.json", "trajectories.jsonl"):
        if record.get("output_sha256") and record["output_sha256"].get(name) != sha256(directory / name):
            raise ValueError(f"Saved output checksum mismatch: {name}")
    meta = json.loads(Path(record["manifest"]).read_text())
    tasks = read_jsonl(meta["files"][record["split"]]["path"])
    if record.get("limit_tasks"):
        tasks = tasks[:record["limit_tasks"]]
    rows = read_jsonl(directory / "trajectories.jsonl")
    if (len({t["id"] for t in tasks}) != len(tasks) or len(rows) != len(tasks)
            or {r["task_id"] for r in rows} != {t["id"] for t in tasks}):
        raise ValueError("Saved task coverage is inconsistent")
    task = next(t for t in tasks if t["id"] == task_id)
    row = next(r for r in rows if r["task_id"] == task_id)
    if (metrics["tasks"] != len(rows) or metrics["successes"] != sum(r["success"] for r in rows)
            or metrics["task_success_rate"] != metrics["successes"] / len(rows)):
        raise ValueError("Saved metric denominator is inconsistent")
    profile = record.get("prompt_profile", "standard")
    for evidence in (record, metrics, row):
        validate_prompt_profile(evidence, profile, require_metadata="prompt_profile" in record)
    sources = {"record": str(directory / "run.json"), "trajectory": case["source"],
               "manifest": record["manifest"], "trajectory_sha256": sha256(directory / "trajectories.jsonl")}
    return _saved_trace(task, row, run_id, case["protocol"], profile, record["git_commit"], sources)


def _saved_trace(task, row, run_id, protocol, profile, commit, sources):
    validate_raw_actions(row, protocol, task["max_actions"])
    calculated = apply_generation_failure(evaluate(task, row["actions"], task["max_actions"],
                                                   action_turns=row.get("action_turns")), row["actions"])
    for key in ("success", "failure", "calls", "controlled_recovery"):
        if not equal(calculated.get(key), row.get(key)):
            raise ValueError(f"Saved execution evidence disagrees with evaluator: {key}")
    latency = row.get("latency_seconds")
    if latency is not None and (type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0):
        raise ValueError("Invalid saved latency")
    counts = row.get("token_counts")
    return {"evidence_type": "saved_model", "label": "已保存的真实模型轨迹（只读回放）",
            "run_id": run_id, "task_id": task["id"], "user": task["user"], "protocol": protocol,
            "prompt_profile": profile, "git_commit": commit,
            "success": row["success"], "failure": row["failure"],
            "timeline": _timeline(task, row["actions"], row["calls"], row.get("action_turns"), row.get("raw_outputs")),
            "controlled_recovery": row.get("controlled_recovery"),
            "post_tool_diagnostics": post_tool_diagnostics(task, row),
            "costs": {"input_tokens": sum(c["input_tokens"] for c in counts) if counts is not None else None,
                        "generated_tokens": sum(c["generated_tokens"] for c in counts) if counts is not None else None,
                        "latency_seconds": latency, "tool_calls": len(row["calls"]), "actions": len(row["actions"])},
            "sources": sources,
            "scope": "One preserved model case; selected examples do not replace aggregate benchmark results."}


def _execution_task_digest(task):
    fields = ("id", "group", "family", "user", "state", "tools", "goal", "max_actions", "recovery")
    payload = {key: task[key] for key in fields if key in task}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@lru_cache(maxsize=1)
def _portable_cases():
    resource = files(__package__).joinpath("static/model_cases.json")
    return json.loads(resource.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def _portable_tasks():
    from .retry_data import generate_retry_dataset
    selected = {task_id for _, _, _, task_id in SAVED_COMPARISONS}
    return {task["id"]: task for tasks in generate_retry_dataset().values()
            for task in tasks if task["id"] in selected}


def _portable_demo(run_id, task_id):
    run = _portable_cases().get(run_id, {})
    excerpt = run.get("cases", {}).get(task_id)
    if excerpt is None:
        raise FileNotFoundError("No archived or packaged trajectory for this case")
    task = _portable_tasks()[task_id]
    if _execution_task_digest(task) != excerpt["execution_task_sha256"]:
        raise ValueError("Packaged task no longer matches the recorded execution inputs")
    row = excerpt["trajectory"]
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    if hashlib.sha256(line).hexdigest() != excerpt["line_sha256"] or row["task_id"] != task_id:
        raise ValueError("Packaged trajectory checksum mismatch")
    sources = {"artifact": "packaged_excerpt", "record": f"runs/{run_id}/run.json",
               "trajectory": f"runs/{run_id}/trajectories.jsonl:{excerpt['line_number']}",
               "line_sha256": excerpt["line_sha256"], "trajectory_sha256": run["trajectory_sha256"],
               "dataset_sha256": run["dataset_sha256"]}
    return _saved_trace(task, row, run_id, run["protocol"], run["prompt_profile"], run["git_commit"], sources)


def catalog(root):
    root = Path(root).expanduser()
    saved = []
    for identifier, title, split, task_id in SAVED_COMPARISONS:
        pair = {"id": identifier, "title": title, "task_id": task_id}
        for side, method in (("left", "r3_random"), ("right", "retry_random")):
            run_id = f"R4-{method}-train42-{split}"
            directory = root / "runs" / run_id
            available = ((directory / "run.json").is_file() if directory.exists()
                         else task_id in _portable_cases().get(run_id, {}).get("cases", {}))
            pair[side] = {"run_id": run_id, "task_id": task_id, "available": available}
        saved.append(pair)
    return {"reference_scenarios": [{"id": name, "title": title} for name, title in SCENARIOS.items()],
            "reference_variants": list(VARIANTS), "saved_comparisons": saved,
            "http_read_only": True, "live_inference": "CLI only; existing source and cumulative GPU budget checks apply"}


def report_file(report_path=None):
    if report_path is not None:
        return Path(report_path).expanduser()
    local = Path("reports/experiments.json")
    if local.is_file():
        return local.resolve()
    checkout = Path(__file__).resolve().parents[2] / "reports/experiments.json"
    installed = Path(__file__).parent / "reports/experiments.json"
    return installed if installed.is_file() else checkout


def project_summary(report_path=None):
    path = report_file(report_path)
    if not path.exists():
        return {"available": False, "reason": "Canonical experiment report is not installed; reference demos remain available."}
    report = json.loads(path.read_text())
    methods = []
    for name, splits in report.get("retry_comparison", {}).get("methods", {}).items():
        normal = splits.get("test", {})
        fault = splits.get("recovery_test", {}).get("by_condition", {}).get("fault", {})
        methods.append({"method": name, "normal_success_rate": normal.get("mean_success_rate"),
                        "fault_assignment_success_rate": fault.get("mean_success_rate"),
                        "normal_tasks_per_seed": normal.get("tasks_per_seed"),
                        "fault_tasks_per_seed": fault.get("tasks_per_seed")})
    reliability = report.get("reliability_comparison", {})
    prompt = report.get("prompt_comparison", {})
    return {"available": True, "source": str(path), "source_sha256": sha256(path),
            "recorded_runs": len(report.get("runs", [])), "total_gpu_hours": report.get("total_gpu_hours"),
            "remaining_gpu_hours": report.get("remaining_gpu_hours"), "r4_methods": methods,
            "r6": {key: reliability.get(key) for key in ("completed_runs", "planned_runs", "assessment", "comparisons")},
            "r5": {key: prompt.get(key) for key in ("planned_runs", "completed_runs", "complete", "success_assessment")},
            "limitations": ["任务来自合成的只读工具环境。", "故障任务按全部分配计分，不能替换为仅实际暴露的分母。",
                            "恢复收益伴随正常任务退化，不能宣称全面提高。", "本页只读规范报告；历史回放和CPU参考执行不消耗GPU。"]}


def live_demo(scenario, run_id, *, budget="configs/budget.json", config="configs/model.json",
              protocol="native", prompt_profile="standard", adapter=None, hours=.1):
    """Run one fixed request through the existing paid-resource supervisor."""
    from .runtime import supervise
    task = scenario_task(scenario)
    if not re.fullmatch(r"DEMO-[A-Za-z0-9_-]+", run_id):
        raise ValueError("Live demo run ID must start with DEMO- and use safe identifier characters")
    if protocol not in ("legacy", "explicit_json", "native", "native_multi"):
        raise ValueError("Unknown tool protocol")
    prompt_profile_metadata(prompt_profile)
    if type(hours) not in (int, float) or not math.isfinite(hours) or hours <= 0:
        raise ValueError("Live demo hours must be positive and finite")
    # Check before writing input artifacts; supervise repeats the source gate
    # under its resource lock, so this helper never weakens that invariant.
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Commit changes before a model run so source provenance is exact")
    settings = json.loads(Path(budget).read_text())
    model = json.loads(Path(config).read_text())
    root = Path(settings["artifact_root"]).expanduser()
    if (root / "runs" / run_id).exists():
        raise ValueError("Run already exists; inspect its saved evidence")
    directory = root / "demo_inputs" / run_id
    dataset, manifest = directory / "dev.jsonl", directory / "manifest.json"
    encoded = json.dumps(task, ensure_ascii=False) + "\n"
    if dataset.exists() and dataset.read_text() != encoded:
        raise ValueError("Refusing to replace existing live demo inputs")
    if not dataset.exists():
        write_jsonl(dataset, [task])
    metadata = {"version": "demo-fixtures-v1", "purpose": "live_demonstration_not_research_holdout",
                "files": {"dev": {"path": str(dataset.resolve()), "sha256": sha256(dataset)}}}
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Refusing to replace existing live demo manifest")
    if not manifest.exists():
        write_json(manifest, metadata)
    args = argparse.Namespace(run_id=run_id, kind="eval", budget=str(budget), config=str(config),
        manifest=str(manifest), hours=hours, strategy="random", split="dev", seed=model["seed"],
        selection_seed=model["seed"], campaign=None, adapter=adapter, dev_errors=None, pool_errors=None,
        limit_tasks=None, protocol=protocol, prompt_profile=prompt_profile)
    supervise(args)
    result = saved_demo(root, run_id, task["id"])
    result.update(evidence_type="live_model", label="本次现场模型运行（已计入GPU账本）")
    result["scope"] = "One live model demonstration on a fixed visible fixture; not an independent research-test score."
    return result
