"""Run or replay the frozen CPU diagnosis and arithmetic comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from tool_calling_lab.comparison import CHAT_OPTIONS, compare, replay_case
from tool_calling_lab.demo_server import is_loopback
from tool_calling_lab.evaluation import equal
from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.protocol import encode_json
from tool_calling_lab.sandbox import INTEGER_CALCULATOR, SEEN_TOOLS
from tool_calling_lab.test_diagnosis import junit_tasks


HOLDOUT = Path("examples/test_diagnosis/holdout.xml")
DIAGNOSIS = Path("reports/test_diagnosis_sequence.json")
ARITHMETIC = Path("reports/cpu_arithmetic.json")
HOLDOUT_SHA256 = "de8548f9b100131f6c12a432224161ae9715cb85809ef96ceeaa71c7f2961649"
PROFILES = ("diagnosis", "arithmetic")
ARITHMETIC_ANSWERS = {"json_answer": {}, "structured_answer": {"answer_field": "total"}}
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


def checked_cases(report, tasks):
    expected = {task["id"]: task for task in tasks}
    stored = dict(report["additional_regressions"])
    if report["first_regression"]:
        stored[report["first_regression"]["task"]["id"]] = report["first_regression"]
    other = report["other_live_cases"]
    regressed = report["regressed_task_ids"]
    if (len(regressed) != len(stored) or set(regressed) != stored.keys() or stored.keys() & other.keys()
            or set(stored) | other.keys() != expected.keys()):
        raise ValueError("Comparison lacks complete paired evidence")
    stored.update(other)
    if any(not equal(case["task"], expected[task_id]) for task_id, case in stored.items()):
        raise ValueError("A saved case disagrees with the frozen task")
    cases = [replay_case(report, task_id) for task_id in expected]
    if report["improved_task_ids"] != [
            case["task_id"] for case in cases if case["candidate"]["success"] and not case["baseline"]["success"]]:
        raise ValueError("Improved case index disagrees with replay")
    for label in ("baseline", "candidate"):
        results = [case[label] for case in cases]
        successes = sum(result["success"] for result in results)
        side = report[label]
        if (side["tasks"], side["successes"], side["success_rate"]) != (len(cases), successes, successes / len(cases)):
            raise ValueError(f"{label} summary disagrees with the replayed cases")
        for result in results:
            requests = result["chat_requests"]
            if any(side.get(key) != requests.get(key) for key in ("model", *CHAT_OPTIONS)):
                raise ValueError(f"{label} settings disagree with the replayed requests")
        if all(task["family"] == "pytest_diagnosis" for task in tasks):
            recovery = [result["controlled_recovery"] for result in results]
            reads = sum(any(event.get("kind") == "call" and event["action"]["tool"] == "read_failure_log"
                            and "error" not in event["observation"] for event in result["timeline"])
                        for result in results)
            counters = {
                "read_success": reads,
                "fault_exposed": sum(bool(row["injected"]) for row in recovery),
                "observed_retry": sum(bool(row["observed_retries"]) for row in recovery),
            }
            fault = [result for result in results if result["controlled_recovery"]["condition"] == "fault"]
            assigned = {"numerator": sum(result["success"] for result in fault), "denominator": len(fault)}
            recovered = {"numerator": sum(row["recovered"] for row in recovery),
                         "denominator": counters["fault_exposed"]}
            if (side["pytest_diagnosis"], side["fault_assignment_success"], side["recovery_given_exposure"]) != (
                    counters, assigned, recovered):
                raise ValueError(f"{label} diagnosis counts disagree with replay")
    if report["delta_success_rate"] != report["candidate"]["success_rate"] - report["baseline"]["success_rate"]:
        raise ValueError("Success-rate difference disagrees with replay")
    return cases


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
        if (report["baseline"].get("tool_sequence") is not None
                or report["candidate"].get("tool_sequence") != ["inspect_test", "read_failure_log"]):
            raise ValueError("Diagnosis report does not contain the frozen tool sequence comparison")
        return len(checked_cases(report, tasks))
    matrix = json.loads(ARITHMETIC.read_text())
    tasks = arithmetic_tasks()
    expected = hashlib.sha256(encode_json(tasks).encode()).hexdigest()
    if matrix["comparisons"].keys() != ARITHMETIC_ANSWERS.keys():
        raise ValueError("Arithmetic report does not include both answer conditions")
    count = 0
    for name, report in matrix["comparisons"].items():
        if report["suite_sha256"] != expected:
            raise ValueError("Arithmetic report was generated from a different suite")
        cases = checked_cases(report, tasks)
        count += len(cases)
        for side in ("baseline", "candidate"):
            settings = report[side]
            if (settings.get("answer_field") != ARITHMETIC_ANSWERS[name].get("answer_field")
                    or settings.get("omit_tools") != (["calculate_integer"] if side == "baseline" else None)
                    or settings["arithmetic_diagnostics"] != arithmetic_metrics(cases, side)):
                raise ValueError("Arithmetic diagnostics disagree with replay")
    return count


def model_info(endpoint):
    parsed = urlsplit(endpoint)
    if parsed.scheme != "http" or not parsed.hostname or not is_loopback(parsed.hostname):
        raise ValueError("CPU interventions require a local HTTP model server")
    url = parsed._replace(path="/cpu-model-info", query="", fragment="").geturl()
    with build_opener(ProxyHandler({})).open(url, timeout=10) as response:
        info = json.load(response)
    model = json.loads(Path("configs/model.json").read_text())
    if info != {"model": model["model_id"], "model_revision": model["revision"],
                "precision": "float32", "device": "cpu"}:
        raise ValueError("The server does not identify as the pinned FP32 CPU model")
    return info


def run(profile, endpoint, diagnosis, arithmetic):
    info = model_info(endpoint)
    config = {"endpoint": endpoint, "model": info["model"], "protocol": "chat_tools"}
    environment = info | {"model_server": "scripts/serve_cpu_model.py", "temperature": 0,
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
            checked_cases(report, diagnosis)
            write_json(DIAGNOSIS, report)
            print(f"Diagnosis {report['baseline']['successes']} → {report['candidate']['successes']}", flush=True)
            return

        write_jsonl(tasks, arithmetic)
        matrix = {"verification_environment": environment, "comparisons": {}}
        for name, answer in ARITHMETIC_ANSWERS.items():
            write_json(baseline, config | answer | {"omit_tools": ["calculate_integer"]})
            write_json(candidate, config | answer)
            report = compare(str(baseline), str(candidate), task_path=tasks)
            report["suite"] = "cpu-arithmetic-v1"
            cases = checked_cases(report, arithmetic)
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
            run(phase, args.endpoint, diagnosis, arithmetic)


if __name__ == "__main__":
    main()
