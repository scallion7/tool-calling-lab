"""Matched clean/fault simulations with one observed, retryable read failure.

Each pair has the same user request, tools and business state. Only its private
fault assignment differs. Faults are not advertised in the prompt: the first
otherwise successful matching call receives a transient-error observation.
This narrow benchmark tests a single hinted retry, not general error recovery.
"""
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta
import random

from .data import reference_actions
from .evaluation import evaluate, summarize
from .sandbox import SEEN_TOOLS, TASK_CLOCK

DATA_VERSION = "remediation-suite-v1"
GROUPS = ("recovery:stock_safety_margin", "recovery:shipping_days_and_carrier",
          "recovery:product_public_summary")


def generate_recovery_tasks():
    identities = random.Random(940187)
    tasks = []
    for group in GROUPS:
        family = group.split(":", 1)[1]
        for index in range(4):
            entity_id = "X" + format(identities.getrandbits(48), "012X")
            request_id = "R" + format(identities.getrandbits(48), "012X")
            state = {"clock": TASK_CLOCK}
            if family == "stock_safety_margin":
                quantity, reserved, safety = [(36, 4, 40), (48, 6, 35), (24, 3, 25), (60, 7, 45)][index]
                state["stock"] = {entity_id: {"quantity": quantity, "reserved": reserved,
                                              "warehouse": ["北仓", "南仓", "东仓", "西仓"][index]}}
                call = {"tool": "get_stock", "arguments": {"product_id": entity_id}}
                request = (f"查询商品 {entity_id} 的库存。安全库存为 {safety} 件，"
                           "available=quantity-reserved，safety_margin=available-安全库存。"
                           "value只含整数available和safety_margin，允许负数。")
                value = {"available": quantity - reserved, "safety_margin": quantity - reserved - safety}
                varying_field = "safety_margin"
            elif family == "shipping_days_and_carrier":
                days = [1, 3, 7, 12][index]
                carrier = ["顺丰", "圆通", "中通", "申通"][index]
                eta = date.fromisoformat(TASK_CLOCK) + timedelta(days=days)
                state["shipping"] = {entity_id: {"status": "in_transit", "eta": eta.isoformat(), "carrier": carrier}}
                call = {"tool": "get_shipping", "arguments": {"order_id": entity_id}}
                request = (f"查询订单 {entity_id} 的物流。今天是 {TASK_CLOCK}，"
                           "transit_days为eta日期减去今天的日历天数。value只含整数transit_days和字符串carrier。")
                value = {"transit_days": days, "carrier": carrier}
                varying_field = "transit_days"
            else:
                name, price = "用品-" + entity_id[1:], [27, 45, 63, 89][index]
                state["products"] = {entity_id: {"name": name, "price": price, "category": "日用品"}}
                call = {"tool": "get_product", "arguments": {"product_id": entity_id}}
                request = f"查询商品 {entity_id} 的公开摘要，value只保留原始name和price字段。"
                value = {"name": name, "price": price}
                varying_field = "price"
            pair_id = f"recovery-{family}-{index:03}"
            common = {
                "group": group, "family": family, "category": "controlled_recovery",
                "split": "recovery_test", "version": DATA_VERSION,
                "tool_version": "commerce-v1+controlled-fault-v1",
                "review_status": "automatic_only_pending_human_review",
                "user": f"咨询标识 {request_id}。" + request
                        + " 最终输出answer动作，不添加其他value字段。",
                "request_id": request_id, "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
                "output_fields": list(value), "quality_checks": {"variable_answer_field": varying_field},
                "oracle_parameters": {"safety": safety} if family == "stock_safety_margin" else {},
                "goal": {"required_calls": [call], "terminal": {"type": "answer", "value": value}},
            }
            for condition in ("clean", "fault"):
                task = deepcopy(common)
                task["id"] = pair_id + "-" + condition
                task["state"] = deepcopy(state)
                task["recovery"] = {"pair_id": pair_id, "condition": condition}
                actions = [{"type": "call", **deepcopy(call)}]
                if condition == "fault":
                    task["state"]["fault_plan"] = [deepcopy(call)]
                    actions.append(deepcopy(actions[0]))
                task["reference_trace"] = actions + [deepcopy(task["goal"]["terminal"])]
                tasks.append(task)
    random.Random(32914).shuffle(tasks)
    return tasks


def validate_recovery_tasks(tasks):
    if not tasks:
        raise ValueError("Recovery benchmark is empty")
    ids, pairs, users, values = set(), defaultdict(dict), defaultdict(set), defaultdict(set)
    results = []
    for task in tasks:
        assert task["split"] == "recovery_test"
        assert task["id"] not in ids, "duplicate recovery task id"
        ids.add(task["id"])
        metadata = task["recovery"]
        assert set(metadata) == {"pair_id", "condition"}
        assert metadata["pair_id"] and metadata["condition"] in {"clean", "fault"}
        assert metadata["condition"] not in pairs[metadata["pair_id"]], "duplicate pair condition"
        pairs[metadata["pair_id"]][metadata["condition"]] = task
        users[task["user"]].add(metadata["pair_id"])
        assert task["output_fields"] == list(task["goal"]["terminal"]["value"])
        assert set(task["tools"]) == set(SEEN_TOOLS)
        call = task["goal"]["required_calls"][0]
        entity_id = next(iter(call["arguments"].values()))
        if task["family"] == "stock_safety_margin":
            stock = task["state"]["stock"][entity_id]
            available = stock["quantity"] - stock["reserved"]
            independent_value = {"available": available,
                                 "safety_margin": available - task["oracle_parameters"]["safety"]}
        elif task["family"] == "shipping_days_and_carrier":
            shipping = task["state"]["shipping"][entity_id]
            independent_value = {
                "transit_days": (date.fromisoformat(shipping["eta"]) - date.fromisoformat(TASK_CLOCK)).days,
                "carrier": shipping["carrier"],
            }
        elif task["family"] == "product_public_summary":
            product = task["state"]["products"][entity_id]
            independent_value = {key: product[key] for key in ("name", "price")}
        else:
            raise AssertionError("unknown recovery family")
        assert task["goal"]["terminal"]["value"] == independent_value, "recovery oracle mismatch"
        actions = reference_actions(task)
        assert len(actions) <= task["max_actions"] == 4
        result = evaluate(task, actions, task["max_actions"], action_turns=list(range(len(actions))))
        assert result["success"], (task["id"], result)
        evidence = result["controlled_recovery"]
        assert evidence["planned"] == evidence["injected"] == int(metadata["condition"] == "fault")
        assert evidence["recovered"] is (metadata["condition"] == "fault")
        values[task["group"]].add(task["goal"]["terminal"]["value"][task["quality_checks"]["variable_answer_field"]])
        results.append(result)
    assert all(len(pair_ids) == 1 for pair_ids in users.values()), "duplicate prompt outside matched pair"
    assert all(len(group_values) >= 2 for group_values in values.values()), "constant recovery answer"
    for pair in pairs.values():
        assert set(pair) == {"clean", "fault"}, "incomplete recovery pair"
        clean, fault = pair["clean"], pair["fault"]
        for key in ("user", "tools", "goal", "group", "family", "output_fields", "request_id", "oracle_parameters"):
            assert clean[key] == fault[key], "mismatched recovery pair"
        clean_state, fault_state = deepcopy(clean["state"]), deepcopy(fault["state"])
        assert "fault_plan" not in clean_state
        assert fault_state.pop("fault_plan") == fault["goal"]["required_calls"]
        assert clean_state == fault_state, "pair business state differs"
    return {"tasks": len(tasks), "pairs": len(pairs), "groups": len(values),
            "reference_validation": summarize(results),
            "scope": "One deterministic retryable read error per fault task, with a same-argument retry hint. "
                     "Prompt duplication is intentional only within a matched clean/fault pair. "
                     "Recovery requires a successful matching retry in a later generation turn and final task success."}
