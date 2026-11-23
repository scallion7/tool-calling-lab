"""Run or replay the frozen CPU diagnosis and arithmetic comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tool_calling_lab.comparison import compare, replay_case
from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json
from tool_calling_lab.sandbox import INTEGER_CALCULATOR, SEEN_TOOLS
from tool_calling_lab.test_diagnosis import junit_tasks


HOLDOUT = Path("examples/test_diagnosis/holdout.xml")
DIAGNOSIS = Path("reports/test_diagnosis_sequence.json")
ARITHMETIC = Path("reports/cpu_arithmetic.json")
HOLDOUT_SHA256 = "de8548f9b100131f6c12a432224161ae9715cb85809ef96ceeaa71c7f2961649"
PROFILES = ("diagnosis", "arithmetic")
SCENARIOS = (
    ("add", "商品价与运费之和", "price_cents", "shipping_cents", 18765, 8764, 27529),
    ("add", "商品价与运费之和", "price_cents", "shipping_cents", 53978, 1598, 55576),
    ("subtract", "商品价减去折扣", "price_cents", "discount_cents", 48327, 6978, 41349),
    ("subtract", "商品价减去折扣", "price_cents", "discount_cents", 70283, 9139, 61144),
    ("multiply", "单价乘以件数", "unit_cents", "quantity", 1387, 43, 59641),
    ("multiply", "单价乘以件数", "unit_cents", "quantity", 2763, 73, 201699),
)


def arithmetic_tasks():
    tools = {"get_order": SEEN_TOOLS["get_order"], "calculate_integer": INTEGER_CALCULATOR}
    tasks = []
    for index, (operation, rule, left_key, right_key, left, right, expected) in enumerate(SCENARIOS, 1):
        order = f"CPU{index:02}"
        call = {"tool": "get_order", "arguments": {"order_id": order}}
        final = {"type": "answer", "value": {"total": expected}}
        tasks.append({
            "id": f"cpu-arithmetic-{index:02}", "group": operation, "family": "cpu_arithmetic",
            "user": f"查询订单 {order}，用订单里的 {left_key} 和 {right_key} 计算{rule}。金额单位是分，字段名 total。",
            "system_prompt": ('先查询订单，再使用真实返回值计算。若提供计算工具，可以用工具计算。'
                              '最终只输出 {"type":"answer","value":{"total":整数}}。'),
            "state": {"orders": {order: {left_key: left, right_key: right}}}, "tools": tools,
            "max_actions": 4, "goal": {"terminal": final, "required_calls": [call]},
            "reference_trace": [{"type": "call", **call}, final],
        })
    return tasks


def check_inputs():
    if sha256(HOLDOUT) != HOLDOUT_SHA256:
        raise ValueError("Frozen diagnosis XML has changed")
    diagnosis = junit_tasks(HOLDOUT)
    arithmetic = arithmetic_tasks()
    for tasks in (diagnosis, arithmetic):
        with TemporaryDirectory(prefix="tool-lab-reference-") as directory:
            path = Path(directory) / "tasks.jsonl"
            write_jsonl(path, tasks)
            result = compare("reference", "reference", task_path=path)
        if result["baseline"]["successes"] != len(tasks):
            raise ValueError("A frozen task failed reference execution")
    return diagnosis, arithmetic


def checked_cases(report):
    ids = report["regressed_task_ids"] + list(report["other_live_cases"])
    if len(set(ids)) != len(ids) or len(ids) != report["baseline"]["tasks"]:
        raise ValueError("Comparison lacks complete paired evidence")
    return [replay_case(report, task_id) for task_id in ids]


def arithmetic_metrics(cases, side):
    sides = [case[side] for case in cases]
    metrics = dict(order_reads=0, calculator_results=0, valid_integer_answers=0)
    for evidence in sides:
        for tool, key in (("get_order", "order_reads"), ("calculate_integer", "calculator_results")):
            metrics[key] += any(event.get("kind") == "call" and event["action"]["tool"] == tool
                                and "error" not in event["observation"] for event in evidence["timeline"])
        final = evidence["timeline"][-1].get("action") if evidence["timeline"] else None
        value = final.get("value") if final else None
        metrics["valid_integer_answers"] += (
            isinstance(value, dict) and value.keys() == {"total"} and type(value["total"]) is int)
    return metrics


def verify(profile):
    if profile == "diagnosis":
        report = json.loads(DIAGNOSIS.read_text())
        tasks = junit_tasks(HOLDOUT)
        if report["suite_sha256"] != hashlib.sha256(encode_json(tasks).encode()).hexdigest():
            raise ValueError("Diagnosis report was generated from a different suite")
        return len(checked_cases(report))
    matrix = json.loads(ARITHMETIC.read_text())
    expected = hashlib.sha256(encode_json(arithmetic_tasks()).encode()).hexdigest()
    count = 0
    for report in matrix["comparisons"].values():
        if report["suite_sha256"] != expected:
            raise ValueError("Arithmetic report was generated from a different suite")
        cases = checked_cases(report)
        count += len(cases)
        for side in ("baseline", "candidate"):
            if report[side]["arithmetic_diagnostics"] != arithmetic_metrics(cases, side):
                raise ValueError("Arithmetic diagnostics disagree with replay")
    return count


def run(profile, endpoint, arithmetic):
    model = json.loads(Path("configs/model.json").read_text())
    config = {"endpoint": endpoint, "model": model["model_id"], "protocol": "chat_tools"}
    environment = {"model_revision": model["revision"], "precision": "float32",
                   "device": "cpu", "model_server": "scripts/serve_cpu_model.py", "temperature": 0,
                   "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    with TemporaryDirectory(prefix="tool-lab-cpu-compare-") as directory:
        baseline, candidate, tasks = (Path(directory) / name for name in ("baseline.json", "candidate.json", "tasks.jsonl"))
        if profile == "diagnosis":
            stored_prompt = json.loads(Path("examples/test_diagnosis/candidate.json").read_text())["system_suffix"]
            baseline_config = config | {"system_suffix": stored_prompt}
            write_json(baseline, baseline_config)
            write_json(candidate, baseline_config | {"tool_sequence": ["inspect_test", "read_failure_log"]})
            report = compare(str(baseline), str(candidate), junit_path=HOLDOUT)
            report["verification_environment"] = environment | {"junit_sha256": sha256(HOLDOUT)}
            checked_cases(report)
            write_json(DIAGNOSIS, report)
            print(f"Diagnosis {report['baseline']['successes']} → {report['candidate']['successes']}", flush=True)
            return

        write_jsonl(tasks, arithmetic)
        matrix = {"verification_environment": environment, "comparisons": {}}
        for name, answer in (("json_answer", {}), ("structured_answer", {"answer_field": "total"})):
            write_json(baseline, config | answer | {"omit_tools": ["calculate_integer"]})
            write_json(candidate, config | answer)
            report = compare(str(baseline), str(candidate), task_path=tasks)
            report["suite"] = "cpu-arithmetic-v1"
            cases = checked_cases(report)
            for side in ("baseline", "candidate"):
                report[side]["arithmetic_diagnostics"] = arithmetic_metrics(cases, side)
            matrix["comparisons"][name] = report
            print(f"Arithmetic {name}: {report['baseline']['successes']} → {report['candidate']['successes']}", flush=True)
        write_json(ARITHMETIC, matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=(*PROFILES, "all"), default="all")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18765/v1/chat/completions")
    parser.add_argument("--verify", action="store_true", help="Replay saved evidence offline")
    parser.add_argument("--check-inputs", action="store_true", help="Check reference tasks without an endpoint")
    args = parser.parse_args()
    diagnosis, arithmetic = check_inputs()
    if args.check_inputs:
        print(f"Reference execution passed for {len(diagnosis)} diagnosis and {len(arithmetic)} arithmetic tasks")
        return
    phases = PROFILES if args.phase == "all" else (args.phase,)
    for phase in phases:
        if args.verify:
            print(f"{phase}: {verify(phase)} paired cases replayed")
        else:
            run(phase, args.endpoint, arithmetic)


if __name__ == "__main__":
    main()
