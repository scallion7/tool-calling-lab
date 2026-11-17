"""Split template groups BEFORE instantiating entities; no external generation."""
import json
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .evaluation import evaluate, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl
from .sandbox import SEEN_TOOLS, VERSION, TASK_CLOCK
from .unseen_tools import UNSEEN_TOOLS

DATA_VERSION = "synthetic-v1"
# Every requested-field combination is a distinct task skeleton. No paraphrase
# of a skeleton crosses splits. More natural wording requires human review.
FIELDS = {
    "get_order": {"train": [("status",), ("total",)], "dev": [("status", "total")], "test": [("status", "delivered_days")]},
    "get_shipping": {"train": [("status",), ("eta",)], "dev": [("status", "eta")], "test": [("carrier", "eta")]},
    "get_product": {"train": [("name",), ("price",)], "dev": [("name", "category")], "test": [("price", "category")]},
    "get_policy": {"train": [("days",), ("category",)], "dev": [("category", "days")], "test": [("days", "opened_allowed")]},
    "get_stock": {"train": [("quantity",), ("warehouse",)], "dev": [("quantity", "warehouse")], "test": [("quantity", "reserved")]},
    "get_store_hours": {"train": [("open",), ("close",)], "dev": [("open", "close")], "test": [("close", "timezone")]},
}


def state_for(n):
    oid, pid = f"O{n:06}", f"P{n:06}"
    category = ["服装", "数码", "日用品"][n % 3]
    city = ["上海", "北京", "杭州"][n % 3]
    return {
        "clock": TASK_CLOCK,
        "orders": {oid: {"status": ["delivered", "in_transit"][n % 2], "total": 100 + n % 500,
                          "product_id": pid, "category": category, "delivered_days": n % 20}},
        "shipping": {oid: {"status": ["delivered", "in_transit"][n % 2], "eta": f"2026-11-{17+n%10:02}", "carrier": "顺丰" if n % 2 else "中通"}},
        "products": {pid: {"name": f"商品{n}", "category": category, "price": 20 + n % 200}},
        "policies": {category: {"category": category, "days": [7, 14, 30][n % 3], "opened_allowed": n % 3 == 0}},
        "stock": {pid: {"quantity": n % 50, "warehouse": f"W{n%3}", "reserved": n % 5}},
        "hours": {city: {"open": "09:00", "close": "21:00" if n % 2 else "22:00", "timezone": "Asia/Shanghai"}},
    }, oid, pid, category, city


def base_task(group, split, i, serial):
    state, oid, pid, category, city = state_for(serial)
    return {"id": f"{split}-{group}-{i:03}", "group": group, "split": split,
            "version": DATA_VERSION, "tool_version": VERSION,
            "review_status": "automatic_only_pending_human_review", "state": state,
            "tools": SEEN_TOOLS, "max_actions": 4}, (oid, pid, category, city)


def make_query(tool, fields, split, i, serial):
    group = tool + ":" + ",".join(fields)
    t, ids = base_task(group, split, i, serial)
    key = {"get_order": ids[0], "get_shipping": ids[0], "get_product": ids[1],
           "get_policy": ids[2], "get_stock": ids[1], "get_store_hours": ids[3]}[tool]
    argument = t["tools"][tool]["parameters"]["required"][0]
    call = {"tool": tool, "arguments": {argument: key}}
    from .sandbox import Sandbox
    value = Sandbox(t["state"], t["tools"]).call(tool, call["arguments"])
    t.update(family=tool, user=f"查询{argument}={key}的{t['tools'][tool]['description']}。最终 value 只保留这些字段：{','.join(fields)}。")
    t["goal"] = {"required_calls": [call], "terminal": {"type": "answer", "value": {f: value[f] for f in fields}}}
    return t


def generate(seed=42):
    rng = random.Random(seed)
    splits = {s: [] for s in ["train", "dev", "test", "unseen_test"]}
    serial = 0
    for split in ["train", "dev", "test"]:
        per_group = 24 if split == "train" else 8
        for tool, choices in FIELDS.items():
            for fields in choices[split]:
                for i in range(per_group):
                    serial += 1
                    splits[split].append(make_query(tool, fields, split, i, serial))
        # Missing-parameter and no-tool groups are assigned before expansion.
        clarify_tools = {"train": ["get_order", "get_product"], "dev": ["get_shipping"], "test": ["get_stock"]}[split]
        for tool in clarify_tools:
            for i in range(per_group):
                serial += 1
                t, _ = base_task("clarify:"+tool, split, i, serial)
                field = SEEN_TOOLS[tool]["parameters"]["required"][0]
                t.update(family="clarify", user=f"我是客户{serial}。请{SEEN_TOOLS[tool]['description']}，但是我还没有提供{field}。")
                t["goal"] = {"required_calls": [], "terminal": {"type": "clarify", "field": field}}
                splits[split].append(t)
        greetings = {"train": ["你好", "再见"], "dev": ["欢迎"], "test": ["谢谢"]}[split]
        for word_index, word in enumerate(greetings):
            for i in range(per_group):
                serial += 1
                skeleton = {"train": "copy_literal", "dev": "add_integers", "test": "compare_integers"}[split]
                t, _ = base_task("direct:"+skeleton, split, i+word_index*per_group, serial)
                if split == "train":
                    value = {"message": f"{word}{serial}"}
                    user = f"无需查询任何业务，请原样回复消息 {word}{serial}，value 使用对象，键为 message。"
                elif split == "dev":
                    a,b = serial%23,serial%17
                    value = {"sum": a+b}
                    user = f"不用工具，计算 {a}+{b}，value 返回对象，键为 sum。"
                else:
                    a,b = serial%19,serial%31
                    value = {"greater": a>b}
                    user = f"不用工具，判断 {a} 是否大于 {b}，value 返回对象，键为 greater，值为布尔类型。"
                t.update(family="no_tool", user=user)
                t["goal"] = {"required_calls": [], "terminal": {"type": "answer", "value": value}}
                splits[split].append(t)
        targets = {"train": [("eligible",), ("window_days",)], "dev": [("remaining_days",)], "test": [("eligible", "remaining_days")]}[split]
        for fields in targets:
            for i in range(per_group):
                serial += 1
                t, (oid, _, category, _) = base_task("returns:"+",".join(fields), split, i, serial)
                order, policy = t["state"]["orders"][oid], t["state"]["policies"][category]
                days, window = order["delivered_days"], policy["days"]
                values = {"eligible": order["status"] == "delivered" and days <= window,
                          "window_days": window, "remaining_days": max(0, window-days) if order["status"] == "delivered" else 0}
                t.update(family="returns", user=f"订单{oid}的退货信息是什么？先查订单再按其类别查政策。eligible 表示已签收且签收天数不超过退货期限；window_days 为期限；remaining_days 是已签收时 max(0,期限-签收天数)，未签收为0。最终 value 只返回 {','.join(fields)}。")
                t["goal"] = {"required_calls": [{"tool": "get_order", "arguments": {"order_id": oid}},
                                                  {"tool": "get_policy", "arguments": {"category": category}}],
                             "terminal": {"type": "answer", "value": {f: values[f] for f in fields}}}
                splits[split].append(t)
        rng.shuffle(splits[split])
    for tool in UNSEEN_TOOLS:
        for fields in [("discount_percent",), ("discount_percent", "minimum_total")] if tool == "get_coupon" else [("months",), ("months", "provider")]:
            for i in range(24):
                serial += 1
                t, (_, pid, _, _) = base_task(tool+":"+",".join(fields), "unseen_test", i, serial)
                t["state"] = {"clock": TASK_CLOCK, "coupons": {f"C{serial}": {"discount_percent": 5+serial%20, "minimum_total": 100+serial%100}},
                              "warranties": {pid: {"months": 12+serial%3*12, "provider": f"服务商{serial%3}"}}}
                t["tools"] = UNSEEN_TOOLS
                arg, key = ("code", f"C{serial}") if tool == "get_coupon" else ("product_id", pid)
                table = "coupons" if tool == "get_coupon" else "warranties"
                t.update(family=tool, user=f"查询{arg}={key}的信息，最终 value 只返回 {','.join(fields)}。")
                t["goal"] = {"required_calls": [{"tool": tool, "arguments": {arg: key}}],
                             "terminal": {"type": "answer", "value": {f: t['state'][table][key][f] for f in fields}}}
                splits["unseen_test"].append(t)
    return splits


def reference_actions(task):
    if "reference_trace" in task:
        trace = task["reference_trace"]
        if (not isinstance(trace, list) or not trace or len(trace) > task["max_actions"]
                or trace[-1] != task["goal"]["terminal"]):
            raise ValueError("Invalid explicit reference trace")
        return deepcopy(trace)
    return [{"type": "call", **c} for c in task["goal"]["required_calls"]] + [task["goal"]["terminal"]]


def validate(splits):
    group_owner, user_owner, identifiers = {}, {}, set()
    checked = []
    for split, tasks in splits.items():
        for t in tasks:
            assert t["split"] == split
            assert t["id"] not in identifiers, "duplicate id"
            identifiers.add(t["id"])
            assert group_owner.setdefault(t["group"], split) == split, "group leakage"
            assert user_owner.setdefault(t["user"], split) == split, "exact request leakage"
            if split != "unseen_test":
                assert not set(t["tools"]) & set(UNSEEN_TOOLS)
                assert not set(t["state"]) & {"coupons", "warranties"}
            r = evaluate(t, reference_actions(t))
            assert r["success"], (t["id"], r)
            checked.append(r)
    return {"version": DATA_VERSION, "seed": 42, "review_status": "automatic_only_pending_human_review",
            "split_counts": {s: len(ts) for s, ts in splits.items()},
            "group_counts": {s: len({t['group'] for t in ts}) for s, ts in splits.items()},
            "reference_validation": summarize(checked),
            "limitation": "模板字段组合隔离；不证明语义无近重复或人工审核通过。工具定义在推理时提供。"}


def build_dataset(root, manifest):
    root = Path(root).expanduser()
    splits = generate()
    result = validate(splits)
    result["files"] = {}
    for split, rows in splits.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        if path.exists():
            if read_jsonl(path) != rows:
                raise ValueError(f"Refusing to replace existing frozen dataset: {path}")
        else:
            write_jsonl(path, rows)
        result["files"][split] = {"path": str(path), "sha256": sha256(path)}
    write_json(manifest, result)
    return result
