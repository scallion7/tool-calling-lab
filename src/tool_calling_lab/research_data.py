"""Fresh decision/composition tasks and truly held-out analytic tool schemas.

Reference answers are built from independent state arithmetic, never by calling
the tools under test. Automatic checks and review queues are not human review.
"""
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random

from .data import generate as generate_original, reference_actions
from .evaluation import evaluate, summarize
from .expanded_tools import EXPANDED_TOOLS
from .holdout import generate_holdout
from .io import read_jsonl, sha256, write_json
from .sandbox import SEEN_TOOLS, TASK_CLOCK

DATA_VERSION = "research-suite-v1"
SEED = 611
SEEN_GROUPS = {
    "dev": ["derive:order_net_total", "derive:product_quantity_cost", "decision:stock_below_threshold",
            "decision:store_opens_before", "direct:integer_remainder", "compose:order_product_price_difference"],
    "test": ["decision:stock_fulfills_request", "decision:shipping_arrives_by", "decision:product_within_budget",
             "decision:opened_return_policy", "compare:two_products_cheaper", "compose:order_stock_fulfills_request",
             "derive:store_open_minutes", "direct:median_three"],
}
UNSEEN_GROUPS = ["filter:inventory_ids", "filter:inventory_count", "aggregate:delivered_count",
                 "aggregate:all_total", "convert:length_cm_to_m", "convert:mass_kg_to_g"]


def _fingerprint(task):
    return hashlib.sha256(json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _base(split, group, i, rng, identities):
    oid = "O" + format(identities.getrandbits(48), "012X")
    pid = "P" + format(identities.getrandbits(48), "012X")
    other_pid = "P" + format(identities.getrandbits(48), "012X")
    category = rng.choice(["服装", "数码", "日用品", "图书", "家居", "玩具"])
    city = rng.choice(["上海", "北京", "杭州", "南京", "成都", "武汉"])
    delivered = rng.choice([True, False])
    days = rng.randrange(0, 45) if delivered else 0
    status = "delivered" if delivered else "in_transit"
    eta = date.fromisoformat(TASK_CLOCK) + timedelta(days=-days if delivered else rng.randrange(1, 8))
    quantity = rng.randrange(10, 55)
    reserved = rng.randrange(0, quantity)
    opening = rng.choice([7, 8, 9, 10])
    closing = rng.choice([17, 18, 19, 20, 21, 22])
    state = {
        "clock": TASK_CLOCK,
        "orders": {oid: {"status": status, "total": rng.randrange(80, 401), "product_id": pid,
                         "category": category, "delivered_days": days}},
        "shipping": {oid: {"status": status, "eta": eta.isoformat(), "carrier": rng.choice(["顺丰", "中通", "圆通"])}},
        "products": {pid: {"name": "商品-" + pid[1:], "category": category, "price": rng.randrange(10, 81)},
                     other_pid: {"name": "商品-" + other_pid[1:], "category": rng.choice(["图书", "玩具"]),
                                 "price": rng.randrange(10, 81)}},
        "policies": {category: {"category": category, "days": rng.choice([7, 10, 14, 21, 30]),
                                "opened_allowed": bool(i % 2)}},
        "stock": {pid: {"quantity": quantity, "reserved": reserved, "warehouse": rng.choice(["东仓", "西仓", "南仓"])}},
        "hours": {city: {"open": f"{opening:02}:00", "close": f"{closing:02}:00", "timezone": "Asia/Shanghai"}},
    }
    return {"id": f"research-{split}-{group}-{i:03}", "group": group, "family": group.split(":", 1)[1],
            "request_id": "R" + format(identities.getrandbits(48), "012X"),
            "split": split, "version": DATA_VERSION, "tool_version": "commerce-v1+analytics-v1",
            "review_status": "automatic_only_pending_human_review", "state": state,
            "tools": deepcopy(SEEN_TOOLS), "max_actions": 4}, (oid, pid, other_pid, category, city)


def _call(name, **arguments):
    return {"tool": name, "arguments": arguments}


def _finish(task, request, calls, value, *, dependent=False, diversity_field=None):
    task["user"] = f"咨询标识 {task['request_id']}。" + request + " 最终只输出answer动作，value为所要求的JSON对象，不添加其他字段。"
    task["goal"] = {"required_calls": calls, "terminal": {"type": "answer", "value": value}}
    if dependent:
        task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    task["quality_checks"] = {"variable_answer_field": diversity_field}
    return task


def _seen_task(split, group, i, rng, identities):
    task, (oid, pid, other_pid, category, city) = _base(split, group, i, rng, identities)
    state = task["state"]
    order, product, stock, hours = (state["orders"][oid], state["products"][pid],
                                   state["stock"][pid], state["hours"][city])
    order_call = _call("get_order", order_id=oid)
    product_call = _call("get_product", product_id=pid)
    stock_call = _call("get_stock", product_id=pid)
    hours_call = _call("get_store_hours", city=city)
    name = group.split(":", 1)[1]
    if name == "order_net_total":
        coupon = [3, 7, 11, 19][i]
        return _finish(task, f"查询订单 {oid} 的total，减去固定优惠 {coupon}，value只含 net_total=total-{coupon}。",
                       [order_call], {"net_total": order["total"] - coupon}, diversity_field="net_total")
    if name == "product_quantity_cost":
        units = i + 2
        return _finish(task, f"查询商品 {pid} 的price，计算购买 {units} 件的费用，value只含 cost=price*{units}。",
                       [product_call], {"cost": product["price"] * units}, diversity_field="cost")
    if name == "stock_below_threshold":
        threshold = stock["quantity"] + (1 if i % 2 else -1)
        return _finish(task, f"查询商品 {pid} 库存的quantity，判断是否严格小于 {threshold}。value只含布尔 low。",
                       [stock_call], {"low": stock["quantity"] < threshold}, diversity_field="low")
    if name == "store_opens_before":
        hour = int(hours["open"][:2]) + (1 if i % 2 else -1)
        return _finish(task, f"查询{city}门店open，判断是否严格早于 {hour:02}:00。value只含布尔 early。",
                       [hours_call], {"early": int(hours["open"][:2]) < hour}, diversity_field="early")
    if name == "integer_remainder":
        a, b = [17, 23, 31, 45][i], [5, 6, 7, 8][i]
        return _finish(task, f"无需工具。计算整数 {a} 除以 {b} 的非负余数，value只含 remainder。",
                       [], {"remainder": a % b}, diversity_field="remainder")
    if name == "order_product_price_difference":
        return _finish(task, f"先查询订单 {oid}，收到结果后用其中product_id查询商品。value只含 difference=订单total-商品price。",
                       [order_call, product_call], {"difference": order["total"] - product["price"]},
                       dependent=True, diversity_field="difference")
    if name == "stock_fulfills_request":
        available = stock["quantity"] - stock["reserved"]
        requested = available + [-2, -1, 0, 1, 2, 3][i]
        requested = max(1, requested)
        return _finish(task, f"查询商品 {pid} 的库存，需求为 {requested} 件。available=quantity-reserved；"
                       "value只含整数available和布尔can_fulfill（available>=需求）。", [stock_call],
                       {"available": available, "can_fulfill": available >= requested}, diversity_field="can_fulfill")
    if name == "shipping_arrives_by":
        # Arrival dates are internally coherent. The cutoff is explicit in the request.
        eta = date.fromisoformat(state["shipping"][oid]["eta"])
        cutoff = eta + timedelta(days=[-3, -1, 0, 1, 2, -2][i])
        return _finish(task, f"查询订单 {oid} 的物流eta日期，判断eta是否不晚于 {cutoff.isoformat()}（相等算是）。"
                       "value只含布尔 by_deadline。", [_call("get_shipping", order_id=oid)],
                       {"by_deadline": eta <= cutoff}, diversity_field="by_deadline")
    if name == "product_within_budget":
        units = [1, 2, 4, 3, 5, 2][i]
        cost = product["price"] * units
        budget = cost + [-2, 0, 3, -1, 2, -3][i]
        return _finish(task, f"查询商品 {pid} 的price，购买 {units} 件，预算 {budget}。value只含整数total_cost=price*件数"
                       "及布尔affordable（total_cost<=预算）。", [product_call],
                       {"total_cost": cost, "affordable": cost <= budget}, diversity_field="affordable")
    if name == "opened_return_policy":
        # Combine two genuine conditions rather than renaming previously exposed fields.
        window = state["policies"][category]["days"]
        opened = [False, True, True, False, False, True][i]
        held_days = window + [-1, 0, -1, 1, 0, 2][i]
        eligible = held_days <= window and (not opened or state["policies"][category]["opened_allowed"])
        return _finish(task, f"查询类别 {category} 的退货政策。商品已持有 {held_days} 天，"
                       + ("已拆封。" if opened else "未拆封。")
                       + "本题eligible要求持有天数<=政策days，且未拆封或opened_allowed为true。"
                       "value只含布尔eligible及整数window_days=days。",
                       [_call("get_policy", category=category)],
                       {"eligible": eligible, "window_days": window}, diversity_field="eligible")
    if name == "two_products_cheaper":
        state["products"][other_pid]["price"] = product["price"] + [-3, 0, 7, -2, 0, 4][i]
        other_price = state["products"][other_pid]["price"]
        answer = pid if product["price"] < other_price else other_pid if product["price"] > other_price else "equal"
        return _finish(task, f"分别查询商品 {pid} 与 {other_pid} 的price，可同轮查询。value只含 cheaper：价格较低者的商品ID，"
                       "价格相同则为字符串equal。", [product_call, _call("get_product", product_id=other_pid)],
                       {"cheaper": answer}, diversity_field="cheaper")
    if name == "order_stock_fulfills_request":
        available = stock["quantity"] - stock["reserved"]
        requested = max(1, available + [-1, 1, -2, 2, 0, 3][i])
        return _finish(task, f"先查询订单 {oid}，收到结果后按其中product_id查询库存。需求 {requested} 件；"
                       "value只含布尔enough（quantity-reserved>=需求）和整数reserved。", [order_call, stock_call],
                       {"enough": available >= requested, "reserved": stock["reserved"]},
                       dependent=True, diversity_field="enough")
    if name == "store_open_minutes":
        # Make the duration distribution explicit instead of relying on accidental RNG diversity.
        opening = int(hours["open"][:2])
        duration = [6, 8, 9, 10, 11, 12][i]
        hours["close"] = f"{opening + duration:02}:00"
        return _finish(task, f"查询{city}门店open和close，两者同一天且不跨午夜。value只含整数minutes，等于营业时长的分钟数。",
                       [hours_call], {"minutes": duration * 60}, diversity_field="minutes")
    if name == "median_three":
        middle = [-7, -2, 1, 6, 11, 20][i]
        values = [middle - rng.randrange(1, 6), middle, middle + rng.randrange(1, 6)]
        rng.shuffle(values)
        return _finish(task, f"无需工具，求这三个整数 {values} 的中位数，value只含整数median。",
                       [], {"median": middle}, diversity_field="median")
    raise ValueError(group)


def _unseen_task(group, i, rng, identities):
    task, _ = _base("unseen_test", group, i, rng, identities)
    task["tools"] = deepcopy(EXPANDED_TOOLS)
    task["state"] = {"clock": TASK_CLOCK}
    if group.startswith("filter:"):
        category, minimum, maximum = "图书", 5 + i, 40 + i * 10
        rows = []
        chosen_ids = []
        # Precisely i matching records plus separate counterexamples for each predicate.
        for j in range(i):
            pid = "A" + format(identities.getrandbits(48), "012X")
            chosen_ids.append(pid)
            rows.append({"product_id": pid, "category": category, "quantity": minimum + j, "price": maximum - j})
        for j, (cat, qty, price) in enumerate([(category, minimum - 1, maximum),
                                             (category, minimum, maximum + 1), ("玩具", minimum, maximum)]):
            rows.append({"product_id": "A" + format(identities.getrandbits(48), "012X"),
                         "category": cat, "quantity": qty, "price": price})
        rng.shuffle(rows)
        task["state"]["analytics_inventory"] = rows
        fields = "product_ids和count" if group.endswith("ids") else "count"
        value = {"product_ids": sorted(chosen_ids), "count": i} if group.endswith("ids") else {"count": i}
        return _finish(task, f"用筛选工具寻找 category={category}、quantity>={minimum} 且 price<={maximum} 的商品，"
                       f"value只保留{fields}；product_ids必须按字符串升序。",
                       [_call("filter_inventory", category=category, min_quantity=minimum, max_price=maximum)],
                       value, diversity_field="count")
    if group.startswith("aggregate:"):
        minimum = 20 + i * 7
        status = "delivered" if group.endswith("count") else "all"
        totals = [minimum + 3 * j for j in range(i + 1)]
        rows = [{"order_id": "A" + format(identities.getrandbits(48), "012X"), "status": "delivered", "total": amount}
                for amount in totals]
        rows.append({"order_id": "A" + format(identities.getrandbits(48), "012X"), "status": "delivered", "total": minimum - 1})
        if status == "delivered":
            rows.append({"order_id": "A" + format(identities.getrandbits(48), "012X"), "status": "in_transit", "total": minimum + 50})
        else:
            rows[0]["status"] = "in_transit"
        rng.shuffle(rows)
        task["state"]["analytics_orders"] = rows
        # Independent oracle from construction: exactly the listed totals qualify.
        value = {"count": len(totals)} if group.endswith("count") else {"count": len(totals), "total": sum(totals)}
        return _finish(task, f"用聚合工具汇总 status={status} 且 total>={minimum} 的订单。value只返回"
                       + ("count。" if group.endswith("count") else "count和total。"),
                       [_call("aggregate_orders", status=status, minimum_total=minimum)], value, diversity_field="count")
    if group == "convert:length_cm_to_m":
        given, answer = [(100, 1), (250, 2.5), (375, 3.75), (1200, 12)][i]
        source, destination = "cm", "m"
    else:
        given, answer = [(0.5, 500), (1.25, 1250), (2, 2000), (3.75, 3750)][i]
        source, destination = "kg", "g"
    return _finish(task, f"必须调用单位换算工具，将 {given} {source} 换为 {destination}。value只含换算结果的value和unit。",
                   [_call("convert_measurement", value=given, from_unit=source, to_unit=destination)],
                   {"value": answer, "unit": destination}, diversity_field="value")


def generate_research_dataset():
    rng, identities = random.Random(SEED), random.Random(87019)
    splits = {"dev": [], "test": [], "unseen_test": []}
    for split, groups in SEEN_GROUPS.items():
        for group in groups:
            splits[split].extend(_seen_task(split, group, i, rng, identities)
                                 for i in range(4 if split == "dev" else 6))
    for group in UNSEEN_GROUPS:
        splits["unseen_test"].extend(_unseen_task(group, i, rng, identities) for i in range(4))
    for split, tasks in splits.items():
        random.Random(SEED + len(split)).shuffle(tasks)
    return splits


def validate_research_dataset(splits):
    previous = [task for source in (generate_original(), generate_holdout())
                for tasks in source.values() for task in tasks]
    old = {key: {task[key] for task in previous} for key in ("id", "group", "user")}
    ids, users, group_owner = set(), set(), {}
    outcomes, variable_values, results = defaultdict(set), defaultdict(set), []
    for split, tasks in splits.items():
        for task in tasks:
            assert task["split"] == split
            assert task["id"] not in ids | old["id"], "task id overlap"
            assert task["user"] not in users | old["user"], "exact request overlap"
            assert task["group"] not in old["group"], "exposed task group"
            assert group_owner.setdefault(task["group"], split) == split, "group leakage"
            ids.add(task["id"]); users.add(task["user"])
            if split == "unseen_test":
                assert set(task["tools"]) == set(EXPANDED_TOOLS)
                assert not set(task["state"]) & {"orders", "shipping", "products", "policies", "stock", "hours"}
            else:
                assert set(task["tools"]) == set(SEEN_TOOLS)
                assert not set(task["state"]) & {"analytics_inventory", "analytics_orders"}
            actions = reference_actions(task)
            assert len(actions) <= task["max_actions"]
            required = task["goal"]["required_calls"]
            assert len({json.dumps(c, sort_keys=True) for c in required}) == len(required), "duplicate required call"
            result = evaluate(task, actions, task["max_actions"], action_turns=list(range(len(actions))))
            assert result["success"], (task["id"], result)
            results.append(result)
            value = task["goal"]["terminal"]["value"]
            outcomes[task["group"]].add(json.dumps(value, ensure_ascii=False, sort_keys=True))
            field = task["quality_checks"]["variable_answer_field"]
            variable_values[task["group"]].add(json.dumps(value[field], ensure_ascii=False, sort_keys=True))
            for oid, order in task["state"].get("orders", {}).items():
                shipping = task["state"]["shipping"][oid]
                assert shipping["status"] == order["status"]
                if order["status"] != "delivered":
                    assert order["delivered_days"] == 0
                    assert shipping["eta"] > TASK_CLOCK
                else:
                    assert shipping["eta"] == (date.fromisoformat(TASK_CLOCK) - timedelta(days=order["delivered_days"])).isoformat()
            for stock in task["state"].get("stock", {}).values():
                assert 0 <= stock["reserved"] <= stock["quantity"]
    assert all(len(values) >= 2 for values in variable_values.values()), "constant target field in task group"
    return {"version": DATA_VERSION, "seed": SEED, "review_status": "automatic_only_pending_human_review",
            "split_counts": {split: len(tasks) for split, tasks in splits.items()},
            "group_counts": {split: len({t['group'] for t in tasks}) for split, tasks in splits.items()},
            "reference_validation": summarize(results),
            "answer_diversity": {group: {"distinct_answers": len(outcomes[group]), "distinct_target_field_values": len(values)}
                                 for group, values in sorted(variable_values.items())},
            "prior_datasets": ["synthetic-v1", "fresh-holdout-v1"],
            "prior_tests_status": "exposed_for_development",
            "separation_checks": ["task ids", "exact user requests", "task groups", "new tool schema and state tables"],
            "limitations": ["Automatic synthetic tasks pending independent human review.",
                            "Group and exact-request isolation do not prove broad semantic independence.",
                            "Small, deterministic read-only tool families; no real-world or official benchmark claim.",
                            "The original training pool is unchanged and does not contain the new analytic tools."]}


def build_research_dataset(root, manifest_path):
    root, manifest_path = Path(root).expanduser(), Path(manifest_path)
    splits = generate_research_dataset()
    result = validate_research_dataset(splits)
    result["generator_sha256"] = sha256(__file__)
    if manifest_path.exists():
        # Keep the provenance of the originally frozen bytes. All other
        # metadata and regenerated data still have to match byte for byte.
        result["generator_sha256"] = json.loads(manifest_path.read_text())["generator_sha256"]
    result["tool_implementation_sha256"] = sha256(Path(__file__).with_name("expanded_tools.py"))
    result["files"] = {}
    encoded = {}
    for split, rows in splits.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        # Compute the future exact bytes before writing any canonical artifact.
        encoded[split] = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.exists() and path.read_bytes() != encoded[split].encode():
            raise ValueError(f"Refusing to replace frozen dataset: {path}")
        result["files"][split] = {"path": str(path), "sha256": hashlib.sha256(encoded[split].encode()).hexdigest()}
    manifest_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_text.encode():
        raise ValueError(f"Refusing to replace frozen manifest: {manifest_path}")
    queue_path = manifest_path.parent.parent / "review_queue.json"
    queue = {"dataset_manifest": str(manifest_path.resolve()), "dataset_manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest(),
             "review_status": "pending_human_review", "sampling": "first two task ids per group, sorted deterministically",
             "checklist": ["User request is unambiguous", "State is coherent", "Reference answer follows the stated rule",
                           "Tool schema and execution match the intended operation", "Answer diversity is meaningful"], "tasks": []}
    for split, rows in splits.items():
        groups = sorted({t["group"] for t in rows})
        for group in groups:
            for task in sorted((t for t in rows if t["group"] == group), key=lambda t: t["id"])[:2]:
                queue["tasks"].append({"task_id": task["id"], "split": split, "group": group,
                                       "task_sha256": _fingerprint(task), "review_status": "pending",
                                       "reviewer": None, "notes": ""})
    if queue_path.exists():
        existing = json.loads(queue_path.read_text())
        def immutable(q):
            rows = [t for t in q["tasks"]
                    if Path(t.get("dataset_manifest", q["dataset_manifest"])).resolve() == manifest_path.resolve()]
            return (q["dataset_manifest"], q["dataset_manifest_sha256"],
                    [(t["task_id"], t["split"], t["group"], t["task_sha256"]) for t in rows])
        if immutable(existing) != immutable(queue):
            raise ValueError(f"Review queue belongs to different frozen tasks: {queue_path}")
    for split, item in result["files"].items():
        path = Path(item["path"])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(encoded[split])
    if not manifest_path.exists():
        write_json(manifest_path, result)
    if not queue_path.exists():
        write_json(queue_path, queue)
    return result


def review_task(manifest, task_id):
    """Resolve a review-queue reference; never mark automatic inspection human."""
    manifest = json.loads(Path(manifest).read_text()) if not isinstance(manifest, dict) else manifest
    found = []
    for split, item in manifest["files"].items():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("Frozen dataset checksum mismatch")
        found.extend(t for t in read_jsonl(item["path"]) if t["id"] == task_id)
    if len(found) != 1:
        raise ValueError(f"Expected one task, found {len(found)} for {task_id}")
    return found[0]
