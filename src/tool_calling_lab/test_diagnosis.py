"""Build read-only diagnosis tasks from pytest JUnit XML and embedded tracebacks."""
from copy import deepcopy
import hashlib
import re
from pathlib import Path
from xml.etree import ElementTree

from .sandbox import schema

TOOLS = {
    "inspect_test": schema("inspect_test", "根据 case_id 读取失败用例的名称和日志编号", "case_id"),
    "read_failure_log": schema("read_failure_log", "根据 log_id 读取该用例的原始 pytest 失败日志", "log_id"),
}
SYSTEM = ("你是测试失败诊断助手。通过提供的工具读取报告和日志，再回答用户。"
          '最终只输出 {"type":"answer","value":{"test":"用例名","location":"路径:行号","evidence":"断言证据"}}。')


def junit_tasks(path):
    raw = Path(path).expanduser().read_bytes()
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError as exc:
        raise ValueError(f"Invalid JUnit XML: {exc}") from exc
    source_hash = hashlib.sha256(raw).hexdigest()
    tasks = []
    for index, case in enumerate(root.findall(".//{*}testcase"), 1):
        failure = case.find("{*}failure")
        if failure is None:
            failure = case.find("{*}error")
        if failure is None:
            continue
        case_id, log_id = f"T{index:03}", f"L{index:03}"
        log = failure.text or ""
        frames = re.findall(r"^([^\n]+?\.py:\d+):(?:\s|$)", log, re.MULTILINE)
        evidence = re.search(r"^E[ \t]+(\S[^\n]*)$", log, re.MULTILINE)
        if not frames or evidence is None or not case.get("name"):
            raise ValueError(f"{case_id} needs a named pytest failure with a traceback location and E line; use --tb=short")
        test_name = case.attrib["name"]
        terminal = {"type": "answer", "value": {
            "test": test_name, "location": frames[-1].strip(), "evidence": evidence[1].strip()}}
        calls = [{"tool": "inspect_test", "arguments": {"case_id": case_id}},
                 {"tool": "read_failure_log", "arguments": {"log_id": log_id}}]
        for condition in ("clean", "fault"):
            state = {"read_only_tables": {
                "inspect_test": {case_id: {"test": test_name, "log_id": log_id}},
                "read_failure_log": {log_id: {"log": log}}}}
            trace = [{"type": "call", **call} for call in calls]
            if condition == "fault":
                state["fault_plan"] = [deepcopy(calls[-1])]
                trace.append(deepcopy(trace[-1]))
            tasks.append({
                "id": f"{case_id}-{condition}", "group": case_id, "family": "pytest_diagnosis",
                "system_prompt": SYSTEM, "source_sha256": source_hash, "tools": TOOLS, "state": state,
                "user": (f"诊断测试报告中的 {case_id}。先查询用例，再根据返回的日志编号读取日志。"
                         "给出 test（报告中的用例名）、location（日志中最后一个 Python 文件路径:行号）、"
                         "evidence（第一条 E 行去掉开头 E 和两端空白，保留其余原文）。"),
                "max_actions": 4, "goal": {"terminal": terminal, "required_calls": calls,
                                            "enforce_call_order": True, "require_observation_between_calls": True},
                "recovery": {"pair_id": case_id, "condition": condition}, "reference_trace": trace + [terminal]})
    if not tasks:
        raise ValueError("JUnit report contains no failed or errored test cases")
    return tasks
