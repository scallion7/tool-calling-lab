"""Frozen R4 paired retry supervision and new composition holdouts.

All references are computed from constructed business state and explicit request
parameters. Test composition and fault location are held out; arithmetic atoms,
commerce schemas and the explicitly hinted transient-error contract are known.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random
import re

from .data import generate as generate_original, reference_actions
from .evaluation import equal, evaluate, summarize
from .holdout import generate_holdout
from .io import read_jsonl, sha256, write_json
from .remediation_data import generate_remediation_dataset
from .research_data import generate_research_dataset
from .sandbox import SEEN_TOOLS, TASK_CLOCK

DATA_VERSION = "retry-suite-v1"
SEED = 441709
TRAIN_FAULT_TOOLS = {"get_product", "get_stock", "get_order", "get_store_hours"}
TEST_FAULT_TOOLS = {"get_shipping", "get_policy"}
GROUPS = {
    "train": ("product_fee_total", "stock_fill_boxes", "order_total_rebate", "hours_duration_slots",
              "product_budget_multiple", "stock_reserved_ratio", "order_product_price_record", "hours_window_record"),
    "dev": ("product_net_pair", "stock_fill_threshold", "order_total_and_status", "hours_remaining_from_start"),
    "test": ("product_bundle_net", "stock_after_batch_reservations", "order_ratio_remainder", "hours_paid_blocks",
             "product_afford_two_conditions", "stock_at_least_half_free", "order_product_payload", "hours_ordered_interval"),
    "recovery_test": ("shipping_eta_buffer", "shipping_holding_charge", "shipping_route_record",
                      "policy_remaining_days", "policy_full_weeks", "policy_opened_minimum"),
}
COUNTS = {"train": 384, "dev": 32, "test": 32, "recovery_test": 48}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalized_request(task):
    """Finite lexical screening, not proof of broad semantic independence."""
    text = re.sub(r"[A-Z][0-9A-F]{10,}", "<ID>", task["user"])
    text = re.sub(r"\d+(?:\.\d+)?", "<N>", text)
    for term in ("上海", "北京", "杭州", "南京", "成都", "武汉", "苏州", "天津", "长沙", "西安", "厦门", "青岛"):
        text = text.replace(term, "<CITY>")
    for term in ("服装", "数码", "日用品", "图书", "家居", "玩具"):
        text = text.replace(term, "<CATEGORY>")
    return text


def _time(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _minutes(value):
    hours, minutes = map(int, value.split(":"))
    return hours * 60 + minutes


def _base(split, group, index, rng, identity):
    oid, pid, request = [prefix + f"{identity.getrandbits(48):012X}" for prefix in ("O", "P", "R")]
    category = ("服装", "数码", "日用品", "图书", "家居", "玩具")[index % 6]
    city = ("苏州", "天津", "长沙", "西安", "厦门", "青岛")[index % 6]
    delivered = index % 2 == 0
    days = 1 + index % 9 if delivered else 0
    status = "delivered" if delivered else "in_transit"
    eta_offset = -days if delivered else 2 + index % 8
    opening = 420 + 15 * (index % 8)
    duration = 315 + 15 * (index % 11)
    quantity = 35 + 3 * (index % 17)
    state = {
        "clock": TASK_CLOCK,
        "orders": {oid: {"status": status, "total": 80 + 7 * index + rng.randrange(5),
                          "product_id": pid, "category": category, "delivered_days": days}},
        "shipping": {oid: {"status": status,
                            "eta": (date.fromisoformat(TASK_CLOCK) + timedelta(days=eta_offset)).isoformat(),
                            "carrier": ("顺丰", "中通", "圆通", "申通")[index % 4]}},
        "products": {pid: {"name": "日常用品-" + pid[1:], "price": 12 + 3 * index,
                            "category": category}},
        "stock": {pid: {"quantity": quantity, "reserved": 3 + index % 9,
                         "warehouse": ("东仓", "西仓", "南仓", "北仓")[index % 4]}},
        "policies": {category: {"category": category, "days": (8, 12, 20, 29)[index % 4],
                                 "opened_allowed": index % 4 in (0, 1)}},
        "hours": {city: {"open": _time(opening), "close": _time(opening + duration),
                          "timezone": "Asia/Shanghai"}},
    }
    task = {"id": f"retry-{split}-{group}-{index:03}", "group": "retry:" + group,
            "family": group, "split": split, "version": DATA_VERSION,
            "tool_version": "commerce-v1+controlled-fault-v1", "request_id": request,
            "review_status": "automatic_only_pending_human_review", "state": state,
            "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
            "oracle_parameters": {"order_id": oid, "product_id": pid, "category": category, "city": city}}
    return task


def _call(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


def oracle_value(task):
    """Recompute references without the sandbox, reference trace or goal value."""
    p, state, name = task["oracle_parameters"], task["state"], task["family"]
    order = state["orders"][p["order_id"]]
    product = state["products"][p["product_id"]]
    stock = state["stock"][p["product_id"]]
    hours = state["hours"][p["city"]]
    shipping = state["shipping"][p["order_id"]]
    policy = state["policies"][p["category"]]
    price, total = product["price"], order["total"]
    available = stock["quantity"] - stock["reserved"]
    duration = _minutes(hours["close"]) - _minutes(hours["open"])
    if name == "product_fee_total":
        return {"charge": sum(price for _ in range(p["units"])) + p["fee"]}
    if name == "stock_fill_boxes":
        boxes, loose = divmod(available, p["box_size"])
        return {"boxes": boxes, "loose": loose}
    if name == "order_total_rebate":
        return {"payable": max(total - p["rebate"], 0)}
    if name == "hours_duration_slots":
        return {"slots": duration // p["slot_minutes"]}
    if name == "product_budget_multiple":
        return {"eligible": price <= p["cap"] and price % p["unit"] == 0}
    if name == "stock_reserved_ratio":
        return {"within_limit": stock["reserved"] * 100 <= stock["quantity"] * p["percent"]}
    if name == "order_product_price_record":
        item = state["products"][order["product_id"]]
        return {"order_total": total, "item": {"name": item["name"], "unit_price": item["price"]}}
    if name == "hours_window_record":
        return {"window": {"start": hours["open"], "finish": hours["close"]}, "timezone": hours["timezone"]}
    if name == "product_net_pair":
        return {"net_pair": price + price - p["credit"]}
    if name == "stock_fill_threshold":
        return {"enough_boxes": available // p["box_size"] >= p["minimum_boxes"]}
    if name == "order_total_and_status":
        return {"amount": total, "delivery": {"status": order["status"], "days": order["delivered_days"]}}
    if name == "hours_remaining_from_start":
        return {"remaining_minutes": _minutes(hours["close"]) - _minutes(p["start"])}
    if name == "product_bundle_net":
        return {"bundle_net": sum(price for _ in range(p["units"])) - p["rebate"] + p["handling"]}
    if name == "stock_after_batch_reservations":
        return {"remaining": max(available - sum(p["batch_size"] for _ in range(p["batches"])), 0)}
    if name == "order_ratio_remainder":
        base, remainder = divmod(total, p["parts"])
        return {"base_amount": base, "remainder": remainder}
    if name == "hours_paid_blocks":
        payable = max(duration - p["grace"], 0)
        return {"paid_blocks": len(range(0, payable, p["block"]))}
    if name == "product_afford_two_conditions":
        return {"allowed": price * p["units"] <= p["cap"] and product["category"] == p["requested_category"]}
    if name == "stock_at_least_half_free":
        return {"half_free": available * 2 >= stock["quantity"]}
    if name == "order_product_payload":
        item = state["products"][order["product_id"]]
        return {"records": [{"order_id": p["order_id"], "total": total},
                             {"product_id": order["product_id"], "price": item["price"]}]}
    if name == "hours_ordered_interval":
        return {"bounds": [hours["open"], hours["close"]], "zone": hours["timezone"]}
    if name == "shipping_eta_buffer":
        return {"promised_date": (date.fromisoformat(shipping["eta"]) + timedelta(days=p["buffer"])).isoformat()}
    if name == "shipping_holding_charge":
        days = max((date.fromisoformat(shipping["eta"]) - date.fromisoformat(TASK_CLOCK)).days, 0)
        return {"holding_charge": sum(p["daily_fee"] for _ in range(days))}
    if name == "shipping_route_record":
        return {"route": {"carrier": shipping["carrier"], "arrival": shipping["eta"]}, "status": shipping["status"]}
    if name == "policy_remaining_days":
        return {"remaining_days": max(policy["days"] - p["elapsed"], 0)}
    if name == "policy_full_weeks":
        weeks, days = divmod(policy["days"], 7)
        return {"weeks": weeks, "extra_days": days}
    if name == "policy_opened_minimum":
        return {"eligible_opened": policy["opened_allowed"] and policy["days"] >= p["minimum"]}
    raise ValueError("Unknown retry task family")


def _task(split, name, index, rng, identity):
    task = _base(split, name, index, rng, identity)
    p, state = task["oracle_parameters"], task["state"]
    oid, pid, city, category = p["order_id"], p["product_id"], p["city"], p["category"]
    price, total = state["products"][pid]["price"], state["orders"][oid]["total"]
    stock, hours = state["stock"][pid], state["hours"][city]
    pc, sc = _call("get_product", product_id=pid), _call("get_stock", product_id=pid)
    oc, hc = _call("get_order", order_id=oid), _call("get_store_hours", city=city)
    sh, pl = _call("get_shipping", order_id=oid), _call("get_policy", category=category)
    dependent = False
    if name == "product_fee_total":
        p.update(units=2 + index % 4, fee=3 + index % 7)
        category, signature, calls, varying = "arithmetic", "get_product->price*units+fee", [pc], "charge"
        request = f"核实商品{pid}，购买{p['units']}件再加固定费用{p['fee']}，charge=price×件数+费用。"
    elif name == "stock_fill_boxes":
        p.update(box_size=4 + index % 5)
        category, signature, calls, varying = "arithmetic", "get_stock->divmod(quantity-reserved,box_size)", [sc], "boxes"
        request = f"读取商品{pid}库存，按每箱{p['box_size']}件装箱。可用量=quantity-reserved，boxes为完整箱数，loose为剩余零件数。"
    elif name == "order_total_rebate":
        p.update(rebate=12 + index % 9)
        category, signature, calls, varying = "arithmetic", "get_order->max(total-rebate,0)", [oc], "payable"
        request = f"读取订单{oid}的total，减去返款{p['rebate']}，结果若低于0按0算，返回payable。"
    elif name == "hours_duration_slots":
        p.update(slot_minutes=20 + 10 * (index % 3))
        category, signature, calls, varying = "arithmetic", "get_store_hours->floor(same_day_duration/slot_minutes)", [hc], "slots"
        request = f"查询{city}营业起止时间，均在同一天，连续每{p['slot_minutes']}分钟构成一个完整时段，返回slots，末尾不足一段舍去。"
    elif name == "product_budget_multiple":
        # TT, FT, TF, TT: either conjunct can independently reject.
        p.update(cap=price - 1 if index % 4 == 1 else price + 3, unit=price + 1 if index % 4 == 2 else 3)
        category, signature, calls, varying = "decision", "get_product->price<=cap AND price%unit==0", [pc], "eligible"
        request = f"读取商品{pid}。eligible须同时满足price不超过{p['cap']}且price能被{p['unit']}整除，返回布尔。"
    elif name == "stock_reserved_ratio":
        threshold = stock["reserved"] * 100 // stock["quantity"]
        p.update(percent=threshold if index % 2 else threshold + 1)
        category, signature, calls, varying = "decision", "get_stock->reserved*100<=quantity*percent", [sc], "within_limit"
        request = f"读取商品{pid}库存。within_limit表示reserved占quantity比例不高于百分之{p['percent']}，按reserved×100<=quantity×百分比判断。"
    elif name == "order_product_price_record":
        category, signature, calls, varying = "dependency", "get_order->get_product(product_id)->record(total,item(name,price))", [oc, pc], "order_total"
        request = f"先查订单{oid}，根据返回的product_id再查商品。返回order_total=订单total，item对象只含name和unit_price=商品price。"
        dependent = True
    elif name == "hours_window_record":
        category, signature, calls, varying = "fields", "get_store_hours->record(window(start,finish),timezone)", [hc], "window"
        request = f"核实{city}门店，window对象只含start=open和finish=close，timezone保留原值。"
    elif name == "product_net_pair":
        p.update(credit=3 + 2 * index)
        category, signature, calls, varying = "arithmetic", "get_product->price+price-credit", [pc], "net_pair"
        request = f"核实商品{pid}的价格，两件价格相加再扣去抵用金{p['credit']}，返回net_pair。"
    elif name == "stock_fill_threshold":
        p.update(box_size=5 + index, minimum_boxes=(stock['quantity'] - stock['reserved']) // (5 + index) + (1 if index % 2 else 0))
        category, signature, calls, varying = "decision", "get_stock->floor((quantity-reserved)/box_size)>=minimum_boxes", [sc], "enough_boxes"
        request = f"核实商品{pid}库存，quantity-reserved按每箱{p['box_size']}件只装满箱，判断能否至少装{p['minimum_boxes']}箱，返回enough_boxes。"
    elif name == "order_total_and_status":
        category, signature, calls, varying = "fields", "get_order->record(amount,delivery(status,days))", [oc], "amount"
        request = f"核实订单{oid}，amount复制total，delivery对象只含status与days，days复制delivered_days。"
    elif name == "hours_remaining_from_start":
        p.update(start=_time(_minutes(hours["open"]) + 40 + 5 * index))
        category, signature, calls, varying = "arithmetic", "get_store_hours->minutes(close)-minutes(requested_start)", [hc], "remaining_minutes"
        request = f"核实{city}当天营业时间，从当天{p['start']}到close还有多少分钟，返回remaining_minutes。"
    elif name == "product_bundle_net":
        p.update(units=3 + index, rebate=5 + index, handling=2 + 2 * index)
        category, signature, calls, varying = "arithmetic", "get_product->price*units-rebate+handling", [pc], "bundle_net"
        request = f"查商品{pid}价格，整包共{p['units']}件，整包返款{p['rebate']}，另收处理费{p['handling']}，bundle_net=price×件数-返款+处理费。"
    elif name == "stock_after_batch_reservations":
        p.update(batch_size=5 + index, batches=2 + index)
        category, signature, calls, varying = "arithmetic", "get_stock->max(quantity-reserved-batches*batch_size,0)", [sc], "remaining"
        request = f"查商品{pid}库存，另扣{p['batches']}批预订，每批{p['batch_size']}件，remaining=max(quantity-reserved-批数×每批件数,0)。"
    elif name == "order_ratio_remainder":
        p.update(parts=3 + index)
        category, signature, calls, varying = "arithmetic", "get_order->divmod(total,parts)", [oc], "base_amount"
        request = f"查订单{oid}总金额，按整数分成{p['parts']}份，base_amount为每份整数商，remainder为尚未分配的余数，不向上取整。"
    elif name == "hours_paid_blocks":
        p.update(grace=25 + 5 * index, block=20 + 10 * index)
        category, signature, calls, varying = "arithmetic", "get_store_hours->ceil(max(same_day_duration-grace,0)/block)", [hc], "paid_blocks"
        request = f"查{city}当天营业区间，前{p['grace']}分钟免费，其余按每{p['block']}分钟一块收费，不足一块也收一块；返回paid_blocks。"
    elif name == "product_afford_two_conditions":
        p.update(units=2 + index, cap=price * (2 + index) + (-1 if index == 1 else 1),
                 requested_category="玩具" if index == 2 else p["category"])
        category, signature, calls, varying = "decision", "get_product->price*units<=cap AND category==requested_category", [pc], "allowed"
        request = f"查商品{pid}，allowed同时要求购买{p['units']}件的总价不超{p['cap']}且category为{p['requested_category']}，返回布尔。"
    elif name == "stock_at_least_half_free":
        stock["reserved"] = stock["quantity"] // 2 + (-1 if index % 2 == 0 else 1)
        category, signature, calls, varying = "decision", "get_stock->2*(quantity-reserved)>=quantity", [sc], "half_free"
        request = f"读取商品{pid}库存，half_free判断未预留库存quantity-reserved是否至少占quantity一半，等于一半也为true。"
    elif name == "order_product_payload":
        category, signature, calls, varying = "dependency", "get_order->get_product(product_id)->array(order_record,product_record)", [oc, pc], "records"
        request = f"先核实订单{oid}再按返回product_id核实商品。records是按此顺序的两个对象：第一个仅含order_id和total，第二个仅含product_id和price。"
        dependent = True
    elif name == "hours_ordered_interval":
        category, signature, calls, varying = "fields", "get_store_hours->record(bounds=[open,close],zone)", [hc], "bounds"
        request = f"读取{city}营业时间，bounds必须是[open,close]两项字符串数组，zone复制timezone。"
    elif name == "shipping_eta_buffer":
        p.update(buffer=2 + index)
        category, signature, calls, varying = "arithmetic", "get_shipping->date(eta)+buffer_days", [sh], "promised_date"
        request = f"核实订单{oid}物流，把eta日期往后推{p['buffer']}个日历日，返回promised_date，采用YYYY-MM-DD。"
    elif name == "shipping_holding_charge":
        p.update(daily_fee=3 + index)
        category, signature, calls, varying = "arithmetic", "get_shipping->max(days(eta-clock),0)*daily_fee", [sh], "holding_charge"
        request = f"查询订单{oid}，今天为{TASK_CLOCK}，距eta剩余天数若为负按0，按每天{p['daily_fee']}计费，返回holding_charge。"
    elif name == "shipping_route_record":
        category, signature, calls, varying = "fields", "get_shipping->record(route(carrier,arrival),status)", [sh], "route"
        request = f"读取订单{oid}物流，route对象只含carrier原值与arrival=eta，status保留物流原值。"
    elif name == "policy_remaining_days":
        p.update(elapsed=4 + 3 * index)
        category, signature, calls, varying = "arithmetic", "get_policy->max(days-elapsed,0)", [pl], "remaining_days"
        request = f"读取{p['category']}退货政策，已消耗{p['elapsed']}天，remaining_days=max(政策days-已消耗天数,0)。"
    elif name == "policy_full_weeks":
        category, signature, calls, varying = "arithmetic", "get_policy->divmod(days,7)", [pl], "weeks"
        request = f"查询{p['category']}政策期限days，换成完整周数weeks及不足一周的extra_days，按7天一周，不四舍五入。"
    elif name == "policy_opened_minimum":
        p.update(minimum=state["policies"][p["category"]]["days"] + (1 if index in (1, 3) else -1))
        category, signature, calls, varying = "decision", "get_policy->opened_allowed AND days>=minimum", [pl], "eligible_opened"
        request = f"读取{p['category']}政策，eligible_opened须opened_allowed为true且days至少{p['minimum']}，两者缺一不可。"
    else:
        raise ValueError("Unknown task group")
    value = oracle_value(task)
    fields = list(value)
    task.update(category=category, skeleton=signature, output_fields=fields,
                user=f"业务核验 {task['request_id']}。{request} 最终仅输出answer动作，value顶层只含{','.join(fields)}，不得添加字段。",
                quality_checks={"variable_answer_field": varying},
                task_contract={"terminal": "answer", "output_fields": fields,
                               "dependency": "observed_order" if dependent else "independent_calls"},
                goal={"required_calls": calls, "terminal": {"type": "answer", "value": value}})
    if dependent:
        task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    return task


def _pair(task):
    pair_id = task["id"]
    for condition in ("clean", "fault"):
        member = deepcopy(task)
        member["id"] += "-" + condition
        member["recovery"] = {"pair_id": pair_id, "condition": condition}
        calls = member["goal"]["required_calls"]
        actions = [{"type": "call", **deepcopy(call)} for call in calls]
        if condition == "fault":
            # Retry the final required read, after observing any earlier dependency.
            member["state"]["fault_plan"] = [deepcopy(calls[-1])]
            actions.append(deepcopy(actions[-1]))
        member["reference_trace"] = actions + [deepcopy(member["goal"]["terminal"])]
        yield member


def generate_retry_dataset():
    rng, identity = random.Random(SEED), random.Random(481923)
    splits = {split: [] for split in GROUPS}
    for split, groups in GROUPS.items():
        for group in groups:
            for index in range(24 if split == "train" else 4):
                task = _task(split, group, index, rng, identity)
                if split == "test":
                    task["reference_trace"] = [{"type": "call", **deepcopy(call)} for call in task["goal"]["required_calls"]] + [deepcopy(task["goal"]["terminal"])]
                    splits[split].append(task)
                else:
                    splits[split].extend(_pair(task))
        random.Random(SEED + len(split)).shuffle(splits[split])
    return splits


def _historical_tasks(manifest_root=None):
    # Verify regenerated history against frozen hashes even when another machine
    # cannot access this server's original artifact paths. If a raw file exists,
    # verify that independently too; never substitute a changed old generator.
    sources = {"synthetic.json": generate_original(), "holdout.json": generate_holdout(),
               "research.json": generate_research_dataset(), "remediation.json": generate_remediation_dataset()}
    tasks = []
    manifest_root = (Path(manifest_root) if manifest_root is not None else
                     Path(__file__).resolve().parents[2] / "data" / "manifests")
    for name, dataset in sources.items():
        path = manifest_root / name
        if not path.exists():
            tasks.extend(task for rows in dataset.values() for task in rows)
            continue
        manifest = json.loads(path.read_text())
        if set(manifest["files"]) != set(dataset):
            raise ValueError("Historical frozen split coverage differs")
        for split, item in manifest["files"].items():
            encoded = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in dataset[split])
            if hashlib.sha256(encoded.encode()).hexdigest() != item["sha256"]:
                raise ValueError("Historical generator differs from frozen dataset")
            if Path(item["path"]).exists():
                if sha256(item["path"]) != item["sha256"]:
                    raise ValueError("Historical frozen dataset checksum mismatch")
                tasks.extend(read_jsonl(item["path"]))
            else:
                tasks.extend(dataset[split])
    return tasks


def validate_retry_dataset(splits):
    if set(splits) != set(GROUPS) or {s: len(ts) for s, ts in splits.items()} != COUNTS:
        raise ValueError("Unexpected retry split coverage")
    historical = _historical_tasks()
    old_ids = {t["id"] for t in historical}
    old_users = {t["user"] for t in historical}
    old_groups = {t["group"] for t in historical}
    old_skeletons = {t["skeleton"] for t in historical if "skeleton" in t}
    old_normalized = {normalized_request(t) for t in historical}
    ids, groups, skeletons, normalized, pairs, requests = set(), {}, {}, {}, defaultdict(dict), defaultdict(list)
    outcomes, results = defaultdict(set), []
    fault_tools = defaultdict(set)
    for split, tasks in splits.items():
        if {t["family"] for t in tasks} != set(GROUPS[split]):
            raise ValueError("Unexpected retry group coverage")
        for task in tasks:
            if task["id"] in ids or task["id"] in old_ids or task["user"] in old_users:
                raise ValueError("Task identifier or historical exact request collision")
            ids.add(task["id"])
            if task["split"] != split or task["version"] != DATA_VERSION:
                raise ValueError("Task split/version differs")
            if task["group"] in old_groups or groups.setdefault(task["group"], split) != split:
                raise ValueError("Task group crosses split/history")
            if task["skeleton"] in old_skeletons or skeletons.setdefault(task["skeleton"], split) != split:
                raise ValueError("Declared operation skeleton crosses split/history")
            norm = normalized_request(task)
            if norm in old_normalized or normalized.setdefault(norm, split) != split:
                raise ValueError("Normalized request crosses split/history")
            requests[task["user"]].append(task)
            if task["tools"] != SEEN_TOOLS or task["max_actions"] != 4:
                raise ValueError("Retry tool schema or action budget differs")
            state, p = task["state"], task["oracle_parameters"]
            if set(state) - {"clock", "orders", "shipping", "products", "stock", "policies", "hours", "fault_plan"} or state["clock"] != TASK_CLOCK:
                raise ValueError("Undeclared retry state or clock")
            for oid, order in state["orders"].items():
                shipping = state["shipping"][oid]
                product = state["products"][order["product_id"]]
                if order["category"] != product["category"] or order["category"] not in state["policies"]:
                    raise ValueError("Inconsistent order/product/policy state")
                if shipping["status"] != order["status"]:
                    raise ValueError("Inconsistent order/shipping state")
                if order["status"] == "delivered":
                    expected = date.fromisoformat(TASK_CLOCK) - timedelta(days=order["delivered_days"])
                    if order["delivered_days"] < 0 or shipping["eta"] != expected.isoformat():
                        raise ValueError("Inconsistent delivered clock")
                elif order["delivered_days"] != 0 or shipping["eta"] <= TASK_CLOCK:
                    raise ValueError("Inconsistent in-transit clock")
            if any(not 0 <= stock["reserved"] <= stock["quantity"] for stock in state["stock"].values()):
                raise ValueError("Inconsistent inventory")
            if any(_minutes(hours["close"]) <= _minutes(hours["open"]) for hours in state["hours"].values()):
                raise ValueError("Invalid same-day operating interval")
            terminal = task["goal"]["terminal"]
            if terminal["type"] != "answer" or not equal(terminal["value"], oracle_value(task)):
                raise ValueError("Independent state/arithmetic oracle mismatch")
            if task["output_fields"] != list(terminal["value"]) or task["task_contract"]["output_fields"] != task["output_fields"]:
                raise ValueError("Output contract differs from oracle")
            if task["request_id"] not in task["user"] or p["order_id"] not in state["orders"]:
                raise ValueError("Missing request/state identity")
            condition = task.get("recovery", {}).get("condition")
            if split == "test":
                if condition is not None or "fault_plan" in state:
                    raise ValueError("Clean test contains recovery assignment")
            else:
                mark = task.get("recovery", {})
                if set(mark) != {"pair_id", "condition"} or condition not in {"clean", "fault"} or not mark["pair_id"]:
                    raise ValueError("Invalid recovery pair metadata")
                key = split, mark["pair_id"]
                if condition in pairs[key]:
                    raise ValueError("Duplicate recovery pair condition")
                pairs[key][condition] = task
                if condition == "fault":
                    plan = state.get("fault_plan")
                    if plan != [task["goal"]["required_calls"][-1]]:
                        raise ValueError("Fault must target the last required read")
                    tool = plan[0]["tool"]
                    allowed = TEST_FAULT_TOOLS if split == "recovery_test" else TRAIN_FAULT_TOOLS
                    if tool not in allowed:
                        raise ValueError("Fault tool crosses training/test location boundary")
                    fault_tools[split].add(tool)
                elif "fault_plan" in state:
                    raise ValueError("Clean member contains fault plan")
            actions = reference_actions(task)
            required = [{"type": "call", **deepcopy(call)} for call in task["goal"]["required_calls"]]
            expected_actions = required + ([deepcopy(required[-1])] if condition == "fault" else []) + [deepcopy(terminal)]
            if actions != expected_actions or len(actions) > 4:
                raise ValueError("Reference trace differs from required observed retry workflow")
            result = evaluate(task, actions, 4, action_turns=list(range(len(actions))))
            if not result["success"]:
                raise ValueError("Reference execution fails")
            if condition is not None:
                recovery = result["controlled_recovery"]
                expected = int(condition == "fault")
                if (recovery["planned"], recovery["injected"], recovery["observed_retries"], recovery["recovered"]) != (expected, expected, expected, bool(expected)):
                    raise ValueError("Reference recovery evidence differs")
            results.append(result)
            field = task["quality_checks"]["variable_answer_field"]
            outcomes[task["group"]].add(_json(terminal["value"][field]))
    for pair in pairs.values():
        if set(pair) != {"clean", "fault"}:
            raise ValueError("Incomplete recovery pair")
        clean, fault = deepcopy(pair["clean"]), deepcopy(pair["fault"])
        for member in (clean, fault):
            for key in ("id", "recovery", "reference_trace"):
                member.pop(key)
            member["state"].pop("fault_plan", None)
        if clean != fault:
            raise ValueError("Paired business requests, goals or states differ")
    for rows in requests.values():
        if len(rows) == 1:
            continue
        marks = [t.get("recovery", {}) for t in rows]
        if (len(rows) != 2 or len({t["split"] for t in rows}) != 1
                or len({mark.get("pair_id") for mark in marks}) != 1
                or {mark.get("condition") for mark in marks} != {"clean", "fault"}):
            raise ValueError("Duplicate exact request outside matched pair")
    if any(len(values) < 2 for values in outcomes.values()):
        raise ValueError("Constant answer target in retry group")
    if fault_tools["train"] != TRAIN_FAULT_TOOLS or fault_tools["recovery_test"] != TEST_FAULT_TOOLS:
        raise ValueError("Fault location coverage differs")
    return {"version": DATA_VERSION, "seed": SEED, "review_status": "automatic_only_pending_human_review",
            "split_counts": {s: len(ts) for s, ts in splits.items()},
            "group_counts": {s: len({t["group"] for t in ts}) for s, ts in splits.items()},
            "category_counts": {s: dict(sorted(Counter(t["category"] for t in ts).items())) for s, ts in splits.items()},
            "pair_counts": {s: sum(key[0] == s for key in pairs) for s in splits},
            "fault_tools": {s: sorted(tools) for s, tools in sorted(fault_tools.items())},
            "answer_diversity": {g: len(v) for g, v in sorted(outcomes.items())},
            "reference_validation": summarize(results),
            "prior_datasets": ["synthetic-v1", "fresh-holdout-v1", "research-suite-v1", "remediation-suite-v1"],
            "separation_checks": ["globally unique task identifiers", "historical exact and entity/number-normalized request exclusion",
                                  "declared operation skeleton and group exclusion across splits/history",
                                  "exact duplication only inside a clean/fault pair", "training and test fault tools disjoint"],
            "limitations": ["All tasks are constructed simulations awaiting actual human review.",
                            "Finite lexical and declared-skeleton checks do not prove broad semantic independence.",
                            "New compositions reuse previously exposed arithmetic and output-contract atoms.",
                            "All commerce tools are known; only shipping/policy fault locations are withheld from retry training.",
                            "Every fault is a single transient read error with an explicit same-arguments retry hint.",
                            "Matched-input selection may retain different semantic pairs or unique coverage because retry trajectories are longer."]}


def build_retry_dataset(root, manifest_path):
    root, manifest_path = Path(root).expanduser(), Path(manifest_path)
    splits = generate_retry_dataset()
    report = validate_retry_dataset(splits)
    report["generator_sha256"] = sha256(__file__)
    encoded = {s: "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in rows) for s, rows in splits.items()}
    report["files"] = {}
    for split, text in encoded.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        if path.exists() and path.read_bytes() != text.encode():
            raise ValueError(f"Refusing to replace frozen dataset: {path}")
        report["files"][split] = {"path": str(path), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    manifest_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_text.encode():
        raise ValueError(f"Refusing to replace frozen manifest: {manifest_path}")
    for split, item in report["files"].items():
        path = Path(item["path"])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(encoded[split])
    if not manifest_path.exists():
        write_json(manifest_path, report)
    return report
