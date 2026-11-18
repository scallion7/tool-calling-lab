"""R6 evaluation-only tasks for calculations and typed outputs after a tool read."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random

from .data import reference_actions
from .evaluation import equal, evaluate
from .frozen_data import encode_split, freeze_dataset
from .io import sha256
from .post_tool_diagnostics import post_tool_diagnostics
from .prompt_data import _historical_tasks, generate_prompt_dataset
from .retry_data import _base, _pair, normalized_request
from .sandbox import SEEN_TOOLS

VERSION = "reliability-suite-v1"
SEED = 610261
GROUPS = {
    "test": ("priority_pick", "third_item_discount", "overnight_overlap", "policy_packaging",
             "shipment_manifest", "order_pick_ticket"),
    "recovery_test": ("stock_repack", "order_reward_steps", "night_departures", "policy_extension"),
}
SKELETONS = {
    "priority_pick": "stock->min(demand,max(available-protected,0)),unfilled",
    "third_item_discount": "product->every-third-unit-floor-half-price",
    "overnight_overlap": "hours->overnight-window-intersection-maintenance",
    "policy_packaging": "policy->nested[period,requires_seal=not opened_allowed]",
    "shipment_manifest": "shipping->list(record(carrier,eta)),delivered-flag",
    "order_pick_ticket": "order->stock(product_id)->nested(warehouse,split_shipment)",
    "stock_repack": "stock->ceil((quantity-reserved+returned)/capacity)",
    "order_reward_steps": "order->floor((total-exempt)/threshold)*points",
    "night_departures": "hours->count-departures-after-midnight-before-exclusive-close",
    "policy_extension": "policy->record(allowed,days+conditional-opened-extension)",
}
PER_GROUP = 8


def _minutes(clock):
    stamp = datetime.strptime(clock, "%H:%M")
    return stamp.hour * 60 + stamp.minute


def _case(task):
    """Render the request, required reads and answer from business state only."""
    family, state, p = task["family"], task["state"], task["oracle_parameters"]
    pid, oid, city, category = (p[key] for key in ("product_id", "order_id", "city", "category"))
    def call(tool, **arguments):
        return {"tool": tool, "arguments": arguments}

    if family in ("priority_pick", "stock_repack", "order_pick_ticket"):
        stock = state["stock"][pid]
        free = stock["quantity"] - stock["reserved"]
        read = call("get_stock", product_id=pid)
        if family == "priority_pick":
            demand, protect = p["demand"], p["protect"]
            issued = min(demand, max(free - protect, 0))
            return (f"查商品{pid}的库存。扣除已预订后，至少保留{protect}件，其余优先供应本次{demand}件需求。"
                    "issued为实际可发数，unfilled为本次未满足数。", [read],
                    {"issued": issued, "unfilled": demand-issued})
        if family == "stock_repack":
            capacity, returned = p["capacity"], p["returned"]
            boxes = (free + returned + capacity - 1) // capacity
            return (f"查商品{pid}的库存，把所有未预订库存连同另外退回的{returned}件装入容量为{capacity}的箱子。"
                    "boxes取能全部装完的最小整数。", [read], {"boxes": boxes})
        if state["orders"][oid]["product_id"] != pid:
            raise ValueError("Order and stock identifiers disagree")
        return (f"先读取订单{oid}，再用返回的product_id读取库存。本次需求为{p['demand']}件。"
                "ticket对象仅含仓库原值warehouse，以及布尔值partial（未预订库存小于本次需求）。",
                [call("get_order", order_id=oid), read],
                {"ticket": {"warehouse": stock["warehouse"], "partial": free < p["demand"]}})
    if family == "third_item_discount":
        price, units = state["products"][pid]["price"], p["units"]
        discounted = units // 3
        payable = (units-discounted)*price + discounted*(price//2)
        return (f"查商品{pid}单价，买{units}件，每满三件只有其中一件按半价向下取整，其余原价。"
                "payable为总价，discounted为半价件数。", [call("get_product", product_id=pid)],
                {"payable": payable, "discounted": discounted})
    if family in ("overnight_overlap", "night_departures"):
        hours = state["hours"][city]
        opening, closing = _minutes(hours["open"]), _minutes(hours["close"])
        if closing >= opening:
            raise ValueError("Expected a shift crossing midnight")
        if family == "overnight_overlap":
            start, end = p["start"], p["end"]
            overlap = max(0, min(closing, end) - max(0, start))
            return (f"查{city}门店，open是当晚，close是次日。次日零点后第{start}至第{end}分钟维护。"
                    "营业总时长只扣除与维护重叠的分钟，返回整数active_minutes。",
                    [call("get_store_hours", city=city)], {"active_minutes": 1440-opening+closing-overlap})
        first, interval = p["first"], p["interval"]
        return (f"查{city}夜班门店，开门当晚不发车。次日零点后第{first}分钟发第一班，每{interval}分钟一班。"
                "只统计严格早于次日close的班次，返回整数departures。",
                [call("get_store_hours", city=city)], {"departures": len(range(first, closing, interval))})
    if family == "shipment_manifest":
        row = state["shipping"][oid]
        return (f"查询订单{oid}的物流。legs是只含一个对象的数组，对象仅含carrier和eta原值；"
                "arrived是status等于delivered的布尔值。", [call("get_shipping", order_id=oid)],
                {"legs": [{"carrier": row["carrier"], "eta": row["eta"]}], "arrived": row["status"]=="delivered"})
    if family == "order_reward_steps":
        amount = state["orders"][oid]["total"]
        exempt, step, points = p["exempt"], p["step"], p["points"]
        return (f"查询订单{oid}金额。先扣除不计奖的{exempt}元，余额最低为零。"
                f"每满{step}元得{points}分，余款不计，返回整数reward。",
                [call("get_order", order_id=oid)], {"reward": max(amount-exempt, 0)//step*points})
    policy = state["policies"][category]
    read = call("get_policy", category=category)
    if family == "policy_packaging":
        return (f"读取{category}退货政策。packaging对象只含整数period（政策days）及布尔值"
                "requires_seal（政策不允许拆封时为true）。", [read],
                {"packaging": {"period": policy["days"], "requires_seal": not policy["opened_allowed"]}})
    if family == "policy_extension":
        return (f"读取{category}政策。若允许拆封则在政策期限上加{p['extra']}天，否则保持原期限。"
                "输出整数extended_days及布尔值eligible（是否享受延长）。", [read],
                {"extended_days": policy["days"] + (p["extra"] if policy["opened_allowed"] else 0),
                 "eligible": policy["opened_allowed"]})
    raise ValueError(f"Unknown R6 family: {family}")


def _request(task, instruction, value):
    return (f"工单{task['request_id']}。{instruction} 最终answer的value顶层只含"
            + "、".join(value) + "，遵守上述字段类型与嵌套结构。")


def generate_reliability_dataset():
    rng, ids = random.Random(SEED), random.Random(SEED + 1)
    splits = {}
    for split, families in GROUPS.items():
        rows = []
        for family in families:
            for i in range(PER_GROUP):
                task = _base(split, family, i, rng, ids)
                task.update(id=f"r6-{family}-{i:03}", group="r6:"+family, version=VERSION, skeleton=SKELETONS[family])
                p, state = task["oracle_parameters"], task["state"]
                stock = state["stock"][p["product_id"]]
                stock.update(quantity=rng.randrange(12, 76), reserved=rng.randrange(0, 12))
                state["products"][p["product_id"]]["price"] = rng.randrange(9, 54)
                free = stock["quantity"]-stock["reserved"]
                if family in ("priority_pick", "order_pick_ticket"):
                    p["demand"] = max(1, free + (-12, 4, -2, 0)[i%4])
                    if family == "priority_pick":
                        p["protect"] = (0, 5, free+2, 3)[i%4]
                elif family in ("overnight_overlap", "night_departures"):
                    shift = state["hours"][p["city"]]
                    close = (30, 60, 85, 100, 125, 145, 160, 180)[i]
                    shift.update(open=f"{21+i%3:02}:{5*i:02}", close=f"{close//60:02}:{close%60:02}")
                    if family == "overnight_overlap":
                        p.update(start=(close+2, close-10, 0, close)[i%4], end=close+15 if i%4!=2 else close//2)
                    else:
                        p.update(first=(close, 5, 15, 25)[i%4], interval=(10, 15, 20)[i%3])
                elif family == "third_item_discount":
                    p["units"] = (2,3,4,5,6,7,8,10)[i]
                elif family == "stock_repack":
                    p.update(capacity=4+i%4, returned=2+i)
                elif family == "order_reward_steps":
                    p.update(exempt=(3, 15, 25, 175)[i%4], step=10+2*i, points=2+i%3)
                elif family == "policy_extension":
                    p["extra"] = 2+i
                instruction, calls, value = _case(task)
                task.update(user=_request(task, instruction, value), output_fields=list(value),
                            goal={"required_calls": calls, "terminal": {"type":"answer", "value":value}})
                if len(calls) > 1:
                    task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
                if split == "test":
                    rows.append(task)
                else:
                    rows.extend(_pair(task))
        rng.shuffle(rows)
        splits[split] = rows
    return splits


def _history():
    root = Path(__file__).resolve().parents[2]/"data"/"manifests"
    names = ("synthetic", "holdout", "research", "remediation", "retry", "prompt")
    sources = {name: sha256(root/(name+".json")) for name in names}
    tasks = _historical_tasks(root)
    prompt = json.loads((root/"prompt.json").read_text())
    generated = generate_prompt_dataset()
    if generated.keys() != prompt["files"].keys():
        raise ValueError("R5 historical split coverage differs")
    for split, rows in generated.items():
        item = prompt["files"][split]
        if hashlib.sha256(encode_split(rows, prompt)).hexdigest() != item["sha256"]:
            raise ValueError("Historical R5 generation differs")
        if Path(item["path"]).exists() and sha256(item["path"]) != item["sha256"]:
            raise ValueError("Historical R5 raw data differ")
        tasks.extend(rows)
    return tasks, sources


def _score_checks(task, value, calls, condition):
    actions = reference_actions(task)
    def run(trace):
        turns = list(range(len(trace)))
        result = evaluate(task, trace, task["max_actions"], action_turns=turns)
        return result, post_tool_diagnostics(task, dict(result, actions=trace, action_turns=turns))
    expected = [{"type":"call", **c} for c in calls]
    if condition == "fault":
        expected.append(expected[-1])
    expected.append({"type":"answer","value":value})
    if not equal(actions, expected):
        raise ValueError("Invalid reference trace")
    result, diagnosis = run(actions)
    if not result["success"] or diagnosis["status"] != "ready":
        raise ValueError("Reference failed execution or observation")
    if condition == "fault":
        recovery = result["controlled_recovery"]
        if not recovery["recovered"] or recovery["observed_retries"] != 1 or run(actions[:-2]+actions[-1:])[0]["success"]:
            raise ValueError("Recovery reference or omitted retry control failed")
    if run(actions[-1:])[0]["success"]:
        raise ValueError("Answer-only control succeeded")
    first = next(iter(value))
    wrong = deepcopy(value)
    target = wrong
    key = first
    while isinstance(target[key], (dict, list)):
        target = target[key]
        key = next(iter(target)) if isinstance(target, dict) else 0
    leaf = target[key]
    target[key] = not leaf if type(leaf) is bool else leaf+1 if type(leaf) is int else leaf+"!"
    for label, changed in (("incorrect_values", wrong), ("missing_fields", {k:v for k,v in value.items() if k!=first}),
                           ("extra_fields", dict(value, unexpected=True)), ("incorrect_types", {**value, first:None})):
        trial, diag = run(actions[:-1]+[{"type":"answer", "value":changed}])
        if trial["success"] or label not in diag["wrong_output_subtypes"]:
            raise ValueError("Negative output control failed: "+label)
    return 5 + int(condition == "fault")


def validate_reliability_dataset(splits):
    history, sources = _history()
    keys = ("id","group","user","skeleton")
    old = {key:{t[key] for t in history if key in t} for key in keys}
    old_normal = {normalized_request(t) for t in history}
    ids, families, pairs, requests, norms = set(), defaultdict(set), defaultdict(dict), defaultdict(list), {}
    negative = 0
    if set(splits) != set(GROUPS):
        raise ValueError("Invalid R6 splits")
    for split, rows in splits.items():
        multiplier = 2 if split == "recovery_test" else 1
        if Counter(t["family"] for t in rows) != {f:PER_GROUP*multiplier for f in GROUPS[split]}:
            raise ValueError("R6 family coverage differs")
        for task in rows:
            family, ident = task["family"], task["id"]
            if any(task[key] in old[key] for key in keys) or normalized_request(task) in old_normal:
                raise ValueError("Historical task overlap")
            if (ident in ids or task["split"] != split or task["version"] != VERSION
                    or task["tools"] != SEEN_TOOLS or task["max_actions"] != 4 or task["group"] != "r6:"+family
                    or task["skeleton"] != SKELETONS[family] or norms.setdefault(normalized_request(task),family) != family):
                raise ValueError("Invalid R6 identity, split, protocol or isolation")
            ids.add(ident)
            instruction, calls, value = _case(task)
            goal = {"required_calls":calls, "terminal":{"type":"answer","value":value}}
            if len(calls)>1:
                goal.update(enforce_call_order=True, require_observation_between_calls=True)
            if not equal(goal, task["goal"]) or task["user"] != _request(task,instruction,value) or task["output_fields"] != list(value):
                raise ValueError("Request, contract or oracle differs")
            mark = task.get("recovery", {})
            condition = mark.get("condition")
            if split == "test" and ("recovery" in task or "fault_plan" in task["state"]):
                raise ValueError("Fault on normal split")
            if split == "recovery_test":
                if condition not in ("clean","fault") or ident != mark["pair_id"]+"-"+condition:
                    raise ValueError("Invalid recovery member")
                if task["state"].get("fault_plan") != ([calls[-1]] if condition=="fault" else None):
                    raise ValueError("Fault assignment differs")
                pairs[mark["pair_id"]][condition] = task
            negative += _score_checks(task,value,calls,condition)
            families[family].add(json.dumps(value, sort_keys=True))
            requests[task["user"]].append((split,mark.get("pair_id")))
    for members in pairs.values():
        if set(members) != {"clean","fault"}:
            raise ValueError("Incomplete recovery pair")
        expected = list(_pair({**members["clean"],"id":members["clean"]["recovery"]["pair_id"]}))
        if not equal(expected,[members["clean"],members["fault"]]):
            raise ValueError("Paired business data differ")
    if any(len(v)>1 and (len(v)!=2 or v[0]!=v[1] or v[0][1] is None) for v in requests.values()):
        raise ValueError("Duplicate request outside recovery pair")
    if any(len(answers)<2 for answers in families.values()):
        raise ValueError("Constant answer in family")
    return {"version":VERSION, "seed":SEED, "validation_method":"automated", "split_counts":{s:len(ts) for s,ts in splits.items()},
            "groups":GROUPS, "reference_successes":len(ids), "negative_controls_rejected":negative,
            "fault_pairs":len(pairs), "historical_tasks_checked":len(history), "historical_manifests_sha256":sources,
            "scope":"Held-out compositions on known read-only tools. Within-split clean/fault pairs share business content."}


def build_reliability_data(root, manifest):
    splits = generate_reliability_dataset()
    report = validate_reliability_dataset(splits)
    report["generator_sha256"] = sha256(__file__)
    return freeze_dataset(root, manifest, splits, report)
