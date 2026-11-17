"""New, frozen task groups for work informed by the exposed synthetic-v1 tests.

This is a second experiment dataset, not a replacement or copy of synthetic-v1.
It tests new task instances and requested-field combinations in the same domain;
it does not establish semantic independence or introduce unseen tool schemas.
"""
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
import json
import random

from .data import generate as generate_original, reference_actions, state_for
from .evaluation import evaluate, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl
from .sandbox import SEEN_TOOLS, TASK_CLOCK, VERSION

DATA_VERSION = "fresh-holdout-v1"
SEED = 73

QUERY_FIELDS = {
    "dev": {
        "get_order": ("product_id", "category"),
        "get_shipping": ("carrier",),
        "get_product": ("category",),
    },
    "test": {
        "get_order": ("total", "category"),
        "get_shipping": ("status", "carrier"),
        "get_product": ("name", "price", "category"),
        "get_policy": ("opened_allowed",),
        "get_stock": ("warehouse", "reserved"),
        "get_store_hours": ("open", "timezone"),
    },
}


def _task(split, group, i, serial, family, identity_rng):
    state, original_oid, original_pid, original_category, original_city = state_for(serial)
    # A separate PRNG supplies opaque entity labels. The visible identifiers
    # carry no sequential counter or modulo encoding of hidden business state.
    oid = "O" + format(identity_rng.getrandbits(40), "010X")
    pid = "P" + format(identity_rng.getrandbits(40), "010X")
    category = ["服装", "数码", "日用品", "图书", "家居", "玩具"][serial % 6]
    city = ["上海", "北京", "杭州", "南京", "成都", "武汉"][serial % 6]
    state["orders"] = {oid: state["orders"][original_oid]}
    state["shipping"] = {oid: state["shipping"][original_oid]}
    state["products"] = {pid: state["products"][original_pid]}
    state["stock"] = {pid: state["stock"][original_pid]}
    state["policies"] = {category: state["policies"][original_category]}
    state["hours"] = {city: state["hours"][original_city]}
    state["orders"][oid].update(product_id=pid, category=category)
    state["products"][pid].update(category=category, name="商品-" + pid[1:])
    state["policies"][category]["category"] = category
    order = state["orders"][oid]
    days = serial % 31 if order["status"] == "delivered" else 0
    order["delivered_days"] = days
    offset = -days if order["status"] == "delivered" else 1 + serial % 5
    state["shipping"][oid]["eta"] = (date.fromisoformat(TASK_CLOCK) + timedelta(days=offset)).isoformat()
    # Reserved inventory never exceeds physical inventory in this dataset.
    state["stock"][pid].update(quantity=20 + serial % 23, reserved=serial % 8)
    task = {
        "id": f"holdout-{split}-{group}-{i:03}", "group": group,
        "split": split, "family": family, "version": DATA_VERSION,
        "tool_version": VERSION, "review_status": "automatic_only_pending_human_review",
        "state": state, "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
    }
    return task, (oid, pid, category, city)


def _call(tool, key):
    argument = SEEN_TOOLS[tool]["parameters"]["required"][0]
    return {"tool": tool, "arguments": {argument: key}}


def _goal(task, calls, value, ordered=False):
    task["goal"] = {"required_calls": calls, "terminal": {"type": "answer", "value": value}}
    if ordered:
        task["goal"]["enforce_call_order"] = True
    return task


def generate_holdout():
    """Produce 24 development tasks and 72 frozen tests without model outputs."""
    splits = {"dev": [], "test": []}
    identity_rng = random.Random(901)
    serial = 10000
    tables = {"get_order": "orders", "get_shipping": "shipping", "get_product": "products",
              "get_policy": "policies", "get_stock": "stock", "get_store_hours": "hours"}
    for split, per_group in [("dev", 4), ("test", 6)]:
        for tool, fields in QUERY_FIELDS[split].items():
            group = tool + ":" + ",".join(fields)
            for i in range(per_group):
                serial += 1
                task, (oid, pid, category, city) = _task(split, group, i, serial, tool, identity_rng)
                key = {"get_order": oid, "get_shipping": oid, "get_product": pid,
                       "get_policy": category, "get_stock": pid, "get_store_hours": city}[tool]
                call = _call(tool, key)
                value = task["state"][tables[tool]][key]
                task["user"] = (f"请从工具中核实 {next(iter(call['arguments']))} 为 {key} 的资料。"
                                f"最终答案 value 是一个对象，字段严格为 {','.join(fields)}，不增加其他字段。")
                splits[split].append(_goal(task, [call], {f: value[f] for f in fields}))

        tool = "get_policy" if split == "dev" else "get_store_hours"
        field = SEEN_TOOLS[tool]["parameters"]["required"][0]
        for i in range(per_group):
            serial += 1
            task, _ = _task(split, "clarify:" + tool, i, serial, "clarify", identity_rng)
            request = "退货期限" if split == "dev" else "门店的营业时间"
            task["user"] = (f"咨询单 H{serial}：请帮我查询{request}。我尚未提供 {field}；"
                            "请先询问缺失的必需参数，不要猜测，也不要调用工具。")
            task["goal"] = {"required_calls": [], "terminal": {"type": "clarify", "field": field}}
            splits[split].append(task)

        group = "direct:multiply_integers" if split == "dev" else "direct:count_even"
        for i in range(per_group):
            serial += 1
            task, _ = _task(split, group, i, serial, "no_tool", identity_rng)
            if split == "dev":
                a, b = i + 3, i + 7
                value = {"product": a * b}
                task["user"] = f"这不是业务查询，无需工具。计算 {a} 乘以 {b}，最终 value 仅包含整数 product。"
            else:
                numbers = [i, i + 1, 2 * i + 4, 2 * i + 7, -2 * i - 2]
                value = {"even_count": sum(n % 2 == 0 for n in numbers)}
                task["user"] = (f"无需工具，统计列表 {numbers} 中偶数的个数，每个位置单独计数。"
                                "最终 value 仅包含整数 even_count。")
            splits[split].append(_goal(task, [], value))

        fields = ("window_days", "remaining_days") if split == "dev" else ("eligible", "window_days", "remaining_days")
        for i in range(per_group):
            serial += 1
            task, (oid, _, category, _) = _task(split, "returns:" + ",".join(fields), i, serial, "returns", identity_rng)
            order = task["state"]["orders"][oid]
            window = task["state"]["policies"][category]["days"]
            cases = [("delivered", window - 2), ("delivered", window + 2),
                     ("in_transit", 0), ("delivered", 1)] if split == "dev" else [
                     ("delivered", window - 1), ("delivered", window), ("delivered", window + 1),
                     ("in_transit", 0), ("delivered", 0), ("delivered", 2 * window)]
            status, days = cases[i]
            order.update(status=status, delivered_days=days)
            task["state"]["shipping"][oid].update(status=status, eta=(date.fromisoformat(TASK_CLOCK)
                + timedelta(days=-days if status == "delivered" else 3)).isoformat())
            values = {"eligible": status == "delivered" and days <= window, "window_days": window,
                      "remaining_days": max(0, window - days) if status == "delivered" else 0}
            task["user"] = (f"请核验订单 {oid} 的退货情况。必须先查询订单，再用返回的 category 查询政策。"
                            "eligible 仅在 status=delivered 且 delivered_days<=政策 days 时为 true；"
                            "window_days 为政策 days；remaining_days 对 delivered 为 max(0,政策 days-delivered_days)，"
                            f"其他状态为0。最终 value 严格包含 {','.join(fields)}。")
            splits[split].append(_goal(task, [_call("get_order", oid), _call("get_policy", category)],
                                      {f: values[f] for f in fields}, ordered=True))

        if split == "test":
            for family in ["product_stock", "order_shipping", "order_product"]:
                for i in range(per_group):
                    serial += 1
                    task, (oid, pid, _, _) = _task(split, "compose:" + family, i, serial, family, identity_rng)
                    state = task["state"]
                    if family == "product_stock":
                        calls = [_call("get_product", pid), _call("get_stock", pid)]
                        available = state["stock"][pid]["quantity"] - state["stock"][pid]["reserved"]
                        value = {"name": state["products"][pid]["name"], "available": available}
                        task["user"] = (f"核实商品 {pid} 的名称和可用库存，需要查询商品信息与库存。"
                                        "可用库存 available=quantity-reserved，最终 value 只包含 name 和 available。")
                    elif family == "order_shipping":
                        calls = [_call("get_order", oid), _call("get_shipping", oid)]
                        value = {"order_status": state["orders"][oid]["status"],
                                 "shipping_status": state["shipping"][oid]["status"]}
                        task["user"] = (f"核对订单 {oid} 的两个状态，需要分别查询订单和物流。最终 value 只包含 "
                                        "order_status（订单工具的 status）和 shipping_status（物流工具的 status）。")
                    else:
                        calls = [_call("get_order", oid), _call("get_product", pid)]
                        value = {"total": state["orders"][oid]["total"], "name": state["products"][pid]["name"]}
                        task["user"] = (f"请先查询订单 {oid}，再按其返回的 product_id 查询商品。"
                                        "最终 value 只包含订单的 total 和商品的 name。")
                    splits[split].append(_goal(task, calls, value, ordered=family == "order_product"))
        random.Random(SEED).shuffle(splits[split])
    return splits


def validate_holdout(splits):
    """Check exact overlap and complete reference execution, not human validity."""
    original = [t for rows in generate_original().values() for t in rows]
    old_ids, old_groups, old_users = ({t[key] for t in original} for key in ["id", "group", "user"])
    ids, groups, users, checked = set(), {}, set(), []
    for split, tasks in splits.items():
        for task in tasks:
            assert task["split"] == split
            assert task["id"] not in ids | old_ids, "duplicate or exposed task id"
            assert task["group"] not in old_groups, "exposed task group"
            assert groups.setdefault(task["group"], split) == split, "group leakage"
            assert task["user"] not in users | old_users, "duplicate or exposed request"
            ids.add(task["id"]); users.add(task["user"])
            result = evaluate(task, reference_actions(task), task["max_actions"])
            assert result["success"], (task["id"], result)
            checked.append(result)
    return {
        "version": DATA_VERSION, "seed": SEED, "review_status": "automatic_only_pending_human_review",
        "split_counts": {s: len(rows) for s, rows in splits.items()},
        "group_counts": {s: len({t['group'] for t in rows}) for s, rows in splits.items()},
        "reference_validation": summarize(checked),
        "prior_dataset": "synthetic-v1", "prior_test_status": "exposed_for_development",
        "separation_checks": ["unique task ids", "no exact requests shared with synthetic-v1",
                              "no task groups shared with synthetic-v1 or across new splits"],
        "usage": {"dev": "protocol development and smoke checks", "test": "freeze before predeclared protocol comparison"},
        "limitations": ["Same deterministic commerce domain and existing tool schemas; not unseen-tool evaluation.",
                        "Group separation and exact non-overlap do not establish broad semantic independence.",
                        "Synthetic reference validation is automated and does not replace pending human review.",
                        "If these tests inform later changes, create new independent tasks for those changes."],
    }


def build_holdout(root, manifest_path):
    root = Path(root).expanduser()
    splits = generate_holdout()
    result = validate_holdout(splits)
    result["generator_sha256"] = sha256(__file__)
    result["files"] = {}
    # Check all existing data before writing any files to avoid partial replacement.
    for split, rows in splits.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"Refusing to replace existing frozen dataset: {path}")
    for split, rows in splits.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        if not path.exists():
            write_jsonl(path, rows)
        result["files"][split] = {"path": str(path), "sha256": sha256(path)}
    manifest_path = Path(manifest_path)
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != result:
        raise ValueError(f"Refusing to replace existing frozen manifest: {manifest_path}")
    write_json(manifest_path, result)
    return result
