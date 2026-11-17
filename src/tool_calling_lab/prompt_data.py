"""Evaluation-only compositions for the R5 explicit-retry prompt comparison.

Known schemas and arithmetic atoms are reused. Requests, task identities and
declared group/skeleton strings are separated from earlier frozen datasets,
but dev order_policy_remaining reuses the historical remaining-days formula.
Finite construction/screening does not establish broad semantic independence.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random

from .data import reference_actions
from .evaluation import equal, evaluate, summarize
from .io import read_jsonl, sha256, write_json
from .retry_data import _historical_tasks as _pre_retry_history, generate_retry_dataset, normalized_request
from .sandbox import SEEN_TOOLS, TASK_CLOCK

DATA_VERSION = "prompt-suite-v1"
SEED = 572381
GROUPS = {
    "dev": ("order_tax_ceiling", "stock_replenishment", "hours_midpoint", "order_policy_remaining"),
    "test": ("product_budget_change", "stock_two_item_kits", "hours_last_entry", "order_even_delivered",
             "policy_opened_label", "product_label_pairs", "order_stock_snapshot", "product_policy_late_fee"),
    "recovery_test": ("product_budget_shortfall", "stock_transfer_balance", "order_capped_refund",
                      "hours_appointment_fit", "shipping_eta_weekday", "policy_window_end"),
}
COUNTS = {"dev": 32, "test": 48, "recovery_test": 48}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _minutes(value):
    hours, minutes = map(int, value.split(":"))
    return hours * 60 + minutes


def _time(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _call(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


def _base(split, family, index, identity):
    oid, pid, other, request = [prefix + f"{identity.getrandbits(48):012X}" for prefix in ("O", "P", "P", "R")]
    category = ("服装", "数码", "日用品", "图书", "家居", "玩具")[index % 6]
    city = ("苏州", "天津", "长沙", "西安", "厦门", "青岛")[index % 6]
    delivered = index % 2 == 0
    days = index + 2 if delivered else 0
    status = "delivered" if delivered else "in_transit"
    opening, duration = 450 + 10 * index, 330 + 20 * index
    state = {
        "clock": TASK_CLOCK,
        "orders": {oid: {"status": status, "total": 91 + 13 * index, "product_id": pid,
                          "category": category, "delivered_days": days}},
        "shipping": {oid: {"status": status,
                            "eta": (date.fromisoformat(TASK_CLOCK) + timedelta(days=-days if delivered else index + 2)).isoformat(),
                            "carrier": ("顺丰", "中通", "圆通", "申通")[index % 4]}},
        "products": {pid: {"name": "随身用品-" + pid[1:], "price": 17 + 4 * index, "category": category},
                     other: {"name": "组合用品-" + other[1:], "price": 11 + 3 * index, "category": category}},
        "stock": {pid: {"quantity": 43 + 7 * index, "reserved": 5 + 2 * index,
                         "warehouse": ("东仓", "西仓", "南仓", "北仓")[index % 4]},
                  other: {"quantity": 31 + 5 * index, "reserved": 4 + index,
                          "warehouse": ("西仓", "东仓", "北仓", "南仓")[index % 4]}},
        "policies": {category: {"category": category, "days": 9 + 5 * index, "opened_allowed": bool(index % 2)}},
        "hours": {city: {"open": _time(opening), "close": _time(opening + duration), "timezone": "Asia/Shanghai"}},
    }
    return {"id": f"prompt-{split}-{family}-{index:03}", "group": "prompt:" + family,
            "family": family, "split": split, "version": DATA_VERSION,
            "tool_version": "commerce-v1+controlled-fault-v1", "request_id": request,
            "review_status": "automatic_only_pending_human_review", "state": state,
            "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
            "oracle_parameters": {"order_id": oid, "product_id": pid, "other_product_id": other,
                                  "category": category, "city": city}}


def oracle_value(task):
    """Recompute solely from business state and declared request parameters."""
    p, state, family = task["oracle_parameters"], task["state"], task["family"]
    order = state["orders"][p["order_id"]]
    product = state["products"][p["product_id"]]
    stock = state["stock"][p["product_id"]]
    policy = state["policies"][p["category"]]
    hours = state["hours"][p["city"]]
    opening, closing = _minutes(hours["open"]), _minutes(hours["close"])
    available = stock["quantity"] - stock["reserved"]
    if family == "order_tax_ceiling":
        tax, remainder = divmod(order["total"] * p["tax_percent"], 100)
        return {"tax": tax + int(remainder > 0)}
    if family == "stock_replenishment":
        return {"to_replenish": max(p["target"] - available, 0)}
    if family == "hours_midpoint":
        return {"midpoint": _time(opening + (closing - opening) // 2)}
    if family == "order_policy_remaining":
        observed = state["policies"][order["category"]]
        return {"remaining": max(observed["days"] - order["delivered_days"], 0)}
    if family == "product_budget_change":
        count, change = divmod(p["budget"], product["price"])
        return {"units": count, "change": change}
    if family == "stock_two_item_kits":
        other = state["stock"][p["other_product_id"]]
        a = available // p["units_a"]
        b = (other["quantity"] - other["reserved"]) // p["units_b"]
        return {"kits": min(a, b)}
    if family == "hours_last_entry":
        return {"last_entry": _time(closing - p["lead_minutes"])}
    if family == "order_even_delivered":
        return {"eligible": order["total"] % 2 == 0 and order["status"] == "delivered"}
    if family == "policy_opened_label":
        return {"category": policy["category"], "handling": "opened_ok" if policy["opened_allowed"] else "sealed_only"}
    if family == "product_label_pairs":
        return {"labels": [["name", product["name"]], ["category", product["category"]]]}
    if family == "order_stock_snapshot":
        observed = state["stock"][order["product_id"]]
        return {"inventory": {"warehouse": observed["warehouse"],
                              "counts": [observed["reserved"], observed["quantity"] - observed["reserved"]]}}
    if family == "product_policy_late_fee":
        observed = state["policies"][product["category"]]
        return {"late_fee": sum(p["daily_fee"] for _ in range(max(p["elapsed_days"] - observed["days"], 0)))}
    if family == "product_budget_shortfall":
        return {"shortfall": max(product["price"] * p["units"] - p["budget"], 0)}
    if family == "stock_transfer_balance":
        reserved_after = stock["reserved"] - p["cancel"] + p["book"]
        return {"reserved_after": reserved_after, "available_after": stock["quantity"] - reserved_after}
    if family == "order_capped_refund":
        return {"refund": min(order["total"] * p["percent"] // 100, p["cap"])}
    if family == "hours_appointment_fit":
        start = _minutes(p["start"])
        return {"fits": opening <= start and start + p["duration"] <= closing}
    if family == "shipping_eta_weekday":
        eta = date.fromisoformat(state["shipping"][p["order_id"]]["eta"])
        return {"weekday": eta.isoweekday()}
    if family == "policy_window_end":
        return {"last_date": (date.fromisoformat(p["start_date"]) + timedelta(days=policy["days"] - 1)).isoformat()}
    raise ValueError("Unknown prompt task family")


def _task(split, family, index, identity):
    task = _base(split, family, index, identity)
    p, state = task["oracle_parameters"], task["state"]
    oid, pid, other, city, category = (p[k] for k in ("order_id", "product_id", "other_product_id", "city", "category"))
    order, stock, hours = state["orders"][oid], state["stock"][pid], state["hours"][city]
    oc, pc = _call("get_order", order_id=oid), _call("get_product", product_id=pid)
    sc, qc = _call("get_stock", product_id=pid), _call("get_stock", product_id=other)
    hc, pl, sh = _call("get_store_hours", city=city), _call("get_policy", category=category), _call("get_shipping", order_id=oid)
    dependent = False
    if family == "order_tax_ceiling":
        p.update(tax_percent=5 + 3 * index)
        kind, skeleton, calls, varying = "arithmetic", "get_order->ceil(total*tax_percent/100)", [oc], "tax"
        request = f"查询订单{oid}的total，另计税款tax=total×{p['tax_percent']}÷100，非整数时向上取整，只返回整数税款。"
    elif family == "stock_replenishment":
        p.update(target=stock["quantity"] - stock["reserved"] + (-2 if index % 2 else 3 + index))
        kind, skeleton, calls, varying = "arithmetic", "get_stock->max(target-(quantity-reserved),0)", [sc], "to_replenish"
        request = f"读取商品{pid}库存，补货后的可用量至少需{p['target']}。to_replenish=max(目标-quantity+reserved,0)。"
    elif family == "hours_midpoint":
        kind, skeleton, calls, varying = "arithmetic", "get_store_hours->clock(open+floor((close-open)/2))", [hc], "midpoint"
        request = f"查询{city}当天营业起止时间。midpoint为open加营业总分钟数的一半，半分钟向下舍去，输出HH:MM字符串。"
    elif family == "order_policy_remaining":
        order.update(status="delivered", delivered_days=2 + index)
        state["shipping"][oid].update(status="delivered", eta=(date.fromisoformat(TASK_CLOCK)-timedelta(days=2+index)).isoformat())
        kind, skeleton, calls, varying = "dependency", "get_order->get_policy(category)->max(days-delivered_days,0)", [oc, pl], "remaining"
        request = f"先查询订单{oid}，收到返回后用category查政策，remaining=max(政策days-订单delivered_days,0)。"
        dependent = True
    elif family == "product_budget_change":
        p.update(budget=75 + 31 * index)
        kind, skeleton, calls, varying = "arithmetic", "get_product->divmod(budget,price)", [pc], "change"
        request = f"查询商品{pid}的price，预算{p['budget']}用于尽量多买整件。units为预算除以price的整数商，change为余款。"
    elif family == "stock_two_item_kits":
        p.update(units_a=2 + index % 3, units_b=4 - index % 3)
        kind, skeleton, calls, varying = "arithmetic", "get_stock(A),get_stock(B)->min(floor(freeA/unitsA),floor(freeB/unitsB))", [sc, qc], "kits"
        request = f"分别读取商品{pid}和{other}库存，每套需前者{p['units_a']}件、后者{p['units_b']}件。各自可用量为quantity-reserved，kits为最多能组成的整套数。"
    elif family == "hours_last_entry":
        p.update(lead_minutes=40 + 7 * index)
        kind, skeleton, calls, varying = "arithmetic", "get_store_hours->clock(close-lead_minutes)", [hc], "last_entry"
        request = f"查询{city}当天营业时间，最晚入店时刻是close前{p['lead_minutes']}分钟，last_entry输出HH:MM字符串。"
    elif family == "order_even_delivered":
        # Include TT, FT, TF, FF, TT, FT rather than a correlated constant conjunction.
        even, delivered = ((True, True), (False, True), (True, False), (False, False), (True, True), (False, True))[index]
        order["total"] = 90 + 12 * index + int(not even)
        order.update(status="delivered" if delivered else "in_transit", delivered_days=2+index if delivered else 0)
        state["shipping"][oid].update(status=order["status"], eta=(date.fromisoformat(TASK_CLOCK)+timedelta(days=-(2+index) if delivered else 2+index)).isoformat())
        kind, skeleton, calls, varying = "decision", "get_order->total%2==0 AND status==delivered", [oc], "eligible"
        request = f"读取订单{oid}。eligible仅当total是偶数且status为delivered时为true，其余情况false。"
    elif family == "policy_opened_label":
        kind, skeleton, calls, varying = "fields", "get_policy->record(category,handling=opened_allowed?opened_ok:sealed_only)", [pl], "handling"
        request = f"查询{category}退货政策，category复制原字段。若opened_allowed为true，handling为字符串opened_ok，否则为sealed_only。"
    elif family == "product_label_pairs":
        kind, skeleton, calls, varying = "fields", "get_product->array([name_key,name],[category_key,category])", [pc], "labels"
        request = f"查询商品{pid}。labels按顺序包含两个二项数组，第一个是[\"name\",商品name]，第二个是[\"category\",商品category]。"
    elif family == "order_stock_snapshot":
        kind, skeleton, calls, varying = "dependency", "get_order->get_stock(product_id)->record(inventory(warehouse,counts=[reserved,quantity-reserved]))", [oc, sc], "inventory"
        request = f"先读取订单{oid}，收到后按product_id查询库存。inventory对象只含warehouse原值和counts数组，counts依次为reserved与quantity-reserved。"
        dependent = True
    elif family == "product_policy_late_fee":
        p.update(elapsed_days=state["policies"][category]["days"] + (-1 if index % 2 else 2+index), daily_fee=2 + index)
        kind, skeleton, calls, varying = "dependency", "get_product->get_policy(category)->max(elapsed_days-days,0)*daily_fee", [pc, pl], "late_fee"
        request = f"先查商品{pid}，收到后按category查询政策。已持有{p['elapsed_days']}天，超出政策days的天数按每天{p['daily_fee']}计算，未超期为0，返回late_fee。"
        dependent = True
    elif family == "product_budget_shortfall":
        p.update(units=2+index, budget=(17+4*index)*(2+index)+(-3-index if index % 2 else 2))
        kind, skeleton, calls, varying = "arithmetic", "get_product->max(price*units-budget,0)", [pc], "shortfall"
        request = f"查询商品{pid}价格，需购买{p['units']}件，已有预算{p['budget']}。shortfall=max(price×件数-预算,0)。"
    elif family == "stock_transfer_balance":
        p.update(cancel=1+index, book=2+3*index)
        kind, skeleton, calls, varying = "arithmetic", "get_stock->record(reserved_after=reserved-cancel+book,available_after=quantity-reserved_after)", [sc], "reserved_after"
        request = f"读取商品{pid}库存，仅计算不改库存。原预留取消{p['cancel']}件再新增预留{p['book']}件，reserved_after=reserved-取消+新增，available_after=quantity-reserved_after。"
    elif family == "order_capped_refund":
        p.update(percent=10+5*index, cap=5+12*index)
        kind, skeleton, calls, varying = "arithmetic", "get_order->min(floor(total*percent/100),refund_cap)", [oc], "refund"
        request = f"读取订单{oid}，退款refund先按total的百分之{p['percent']}向下取整，再限制最高{p['cap']}，只做计算。"
    elif family == "hours_appointment_fit":
        opening, closing = _minutes(hours["open"]), _minutes(hours["close"])
        starts = [opening+15, opening-15, closing-15, opening-15]
        p.update(start=_time(starts[index]), duration=(30, 30, 30, closing-opening+60)[index])
        kind, skeleton, calls, varying = "decision", "get_store_hours->open<=start AND start+duration<=close", [hc], "fits"
        request = f"查询{city}营业时间，预约从当天{p['start']}开始持续{p['duration']}分钟。fits仅当开始不早于open且结束不晚于close时为true，允许相等。"
    elif family == "shipping_eta_weekday":
        kind, skeleton, calls, varying = "arithmetic", "get_shipping->ISO_weekday(eta)", [sh], "weekday"
        request = f"查询订单{oid}物流，weekday为eta日期的星期几，周一到周日分别用整数1到7表示。"
    elif family == "policy_window_end":
        p.update(start_date=(date(2026,12,20)+timedelta(days=5*index)).isoformat())
        kind, skeleton, calls, varying = "arithmetic", "get_policy->date(start_date)+days-1_inclusive", [pl], "last_date"
        request = f"查询{category}政策，窗口从{p['start_date']}开始，开始当天计第1天，总长为政策days天。last_date为最后一天，格式YYYY-MM-DD。"
    else:
        raise ValueError("Unknown prompt task family")
    value = oracle_value(task)
    fields = list(value)
    task.update(category=kind, skeleton=skeleton, output_fields=fields,
                user=f"业务核对 {task['request_id']}。{request} 最终仅输出answer动作，value顶层只含{','.join(fields)}，不得增加字段。",
                quality_checks={"variable_answer_field": varying},
                task_contract={"terminal": "answer", "output_fields": fields,
                               "dependency": "observed_order" if dependent else "independent_calls"},
                goal={"required_calls": calls, "terminal": {"type": "answer", "value": value}})
    if dependent:
        task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    return task


def generate_prompt_dataset():
    identity = random.Random(SEED)
    splits = {split: [] for split in GROUPS}
    for split, families in GROUPS.items():
        for family in families:
            for index in range(6 if split == "test" else 4):
                task = _task(split, family, index, identity)
                for condition in ((None,) if split == "test" else ("clean", "fault")):
                    member = deepcopy(task)
                    calls = member["goal"]["required_calls"]
                    actions = [{"type": "call", **deepcopy(call)} for call in calls]
                    if condition is not None:
                        member["id"] += "-" + condition
                        member["recovery"] = {"pair_id": task["id"], "condition": condition}
                    if condition == "fault":
                        member["state"]["fault_plan"] = [deepcopy(calls[-1])]
                        actions.append(deepcopy(actions[-1]))
                    member["reference_trace"] = actions + [deepcopy(member["goal"]["terminal"])]
                    splits[split].append(member)
        random.Random(SEED + len(split)).shuffle(splits[split])
    return splits


def _historical_tasks(manifest_root=None):
    """Validate frozen bytes, also when source paths belong to another host."""
    tasks = _pre_retry_history(manifest_root)
    dataset = generate_retry_dataset()
    root = Path(manifest_root) if manifest_root is not None else Path(__file__).resolve().parents[2]/"data"/"manifests"
    path = root / "retry.json"
    if not path.exists():
        return tasks + [task for rows in dataset.values() for task in rows]
    manifest = json.loads(path.read_text())
    if set(manifest["files"]) != set(dataset):
        raise ValueError("Historical retry split coverage differs")
    for split, item in manifest["files"].items():
        encoded = "".join(json.dumps(task, ensure_ascii=False)+"\n" for task in dataset[split])
        if hashlib.sha256(encoded.encode()).hexdigest() != item["sha256"]:
            raise ValueError("Historical retry generator differs from frozen dataset")
        if Path(item["path"]).exists():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("Historical retry frozen dataset checksum mismatch")
            tasks.extend(read_jsonl(item["path"]))
        else:
            tasks.extend(dataset[split])
    return tasks


def validate_prompt_dataset(splits):
    if set(splits) != set(GROUPS) or {s: len(ts) for s, ts in splits.items()} != COUNTS:
        raise ValueError("Unexpected prompt split coverage")
    history = _historical_tasks()
    old_ids, old_users, old_groups = ({t[key] for t in history} for key in ("id", "user", "group"))
    old_skeletons = {t["skeleton"] for t in history if "skeleton" in t}
    old_normalized = {normalized_request(t) for t in history}
    ids, groups, skeletons, normalized = set(), {}, {}, {}
    pairs, requests, outcomes, fault_tools = defaultdict(dict), defaultdict(list), defaultdict(set), defaultdict(set)
    results = []
    for split, tasks in splits.items():
        if Counter(t["family"] for t in tasks) != Counter({g: 6 if split == "test" else 8 for g in GROUPS[split]}):
            raise ValueError("Unexpected prompt group coverage")
        for task in tasks:
            if task["id"] in ids or task["id"] in old_ids or task["user"] in old_users:
                raise ValueError("Task identity or historical exact request collision")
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
                raise ValueError("Prompt tools/action budget differs")
            state, p = task["state"], task["oracle_parameters"]
            if set(state)-{"clock","orders","shipping","products","stock","policies","hours","fault_plan"} or state["clock"] != TASK_CLOCK:
                raise ValueError("Unexpected prompt state/clock")
            for oid, order in state["orders"].items():
                ship, product = state["shipping"][oid], state["products"][order["product_id"]]
                if order["category"] != product["category"] or order["category"] not in state["policies"] or ship["status"] != order["status"]:
                    raise ValueError("Inconsistent order/product/shipping state")
                if order["status"] == "delivered":
                    if order["delivered_days"] < 0 or ship["eta"] != (date.fromisoformat(TASK_CLOCK)-timedelta(days=order["delivered_days"])).isoformat():
                        raise ValueError("Inconsistent delivered clock")
                elif order["status"] != "in_transit" or order["delivered_days"] != 0 or ship["eta"] <= TASK_CLOCK:
                    raise ValueError("Inconsistent transit clock")
            if any(not 0 <= row["reserved"] <= row["quantity"] for row in state["stock"].values()):
                raise ValueError("Inconsistent inventory")
            if any(not 0 <= _minutes(row["open"]) < _minutes(row["close"]) < 24*60 for row in state["hours"].values()):
                raise ValueError("Invalid same-day business interval")
            terminal = task["goal"]["terminal"]
            if terminal["type"] != "answer" or not equal(terminal["value"], oracle_value(task)):
                raise ValueError("Independent state/arithmetic oracle mismatch")
            if task["output_fields"] != list(terminal["value"]) or task["task_contract"]["output_fields"] != task["output_fields"]:
                raise ValueError("Output contract differs from oracle")
            if task["request_id"] not in task["user"] or p["order_id"] not in state["orders"]:
                raise ValueError("Missing request/state identity")
            condition = task.get("recovery", {}).get("condition")
            if split == "test":
                if "recovery" in task or "fault_plan" in state:
                    raise ValueError("Normal test contains recovery metadata")
            else:
                mark = task.get("recovery", {})
                if set(mark) != {"pair_id","condition"} or condition not in {"clean","fault"} or not mark["pair_id"]:
                    raise ValueError("Invalid recovery metadata")
                key = split, mark["pair_id"]
                if condition in pairs[key]:
                    raise ValueError("Duplicate recovery condition")
                pairs[key][condition] = task
                if condition == "fault":
                    if state.get("fault_plan") != [task["goal"]["required_calls"][-1]]:
                        raise ValueError("Fault must target the last required read")
                    fault_tools[split].add(state["fault_plan"][0]["tool"])
                elif "fault_plan" in state:
                    raise ValueError("Clean pair contains fault plan")
            actions = reference_actions(task)
            required = [{"type":"call", **deepcopy(call)} for call in task["goal"]["required_calls"]]
            expected = required + ([deepcopy(required[-1])] if condition == "fault" else []) + [deepcopy(terminal)]
            if actions != expected or len(actions) > 4:
                raise ValueError("Reference trace differs from required observed workflow")
            result = evaluate(task, actions, 4, action_turns=list(range(len(actions))))
            if not result["success"]:
                raise ValueError("Reference execution fails")
            if condition is not None:
                recovery, expected_fault = result["controlled_recovery"], int(condition == "fault")
                if (recovery["planned"],recovery["injected"],recovery["observed_retries"],recovery["recovered"]) != (expected_fault,expected_fault,expected_fault,bool(expected_fault)):
                    raise ValueError("Reference recovery evidence differs")
            results.append(result)
            field = task["quality_checks"]["variable_answer_field"]
            outcomes[task["group"]].add(_json(terminal["value"][field]))
    pair_splits = {}
    for (split, pair_id), pair in pairs.items():
        if pair_splits.setdefault(pair_id, split) != split or set(pair) != {"clean","fault"}:
            raise ValueError("Incomplete or cross-split recovery pair")
        clean, fault = deepcopy(pair["clean"]), deepcopy(pair["fault"])
        for member in (clean, fault):
            for key in ("id","recovery","reference_trace"):
                member.pop(key)
            member["state"].pop("fault_plan", None)
        if clean != fault:
            raise ValueError("Paired request/state/goal differs")
    for tasks in requests.values():
        if len(tasks) == 1:
            continue
        marks = [task.get("recovery",{}) for task in tasks]
        if len(tasks) != 2 or len({t["split"] for t in tasks}) != 1 or len({m.get("pair_id") for m in marks}) != 1 or {m.get("condition") for m in marks} != {"clean","fault"}:
            raise ValueError("Exact duplicate request outside a clean/fault pair")
    if any(len(values) < 2 for values in outcomes.values()):
        raise ValueError("Constant answer target")
    if fault_tools["recovery_test"] != set(SEEN_TOOLS):
        raise ValueError("Recovery fault tools do not cover all known schemas")
    return {"version": DATA_VERSION, "seed": SEED, "review_status": "automatic_only_pending_human_review",
            "split_counts": {s:len(ts) for s,ts in splits.items()},
            "group_counts": {s:len(GROUPS[s]) for s in splits},
            "category_counts": {s:dict(sorted(Counter(t["category"] for t in ts).items())) for s,ts in splits.items()},
            "pair_counts": {s:sum(key[0] == s for key in pairs) for s in splits},
            "fault_tools": {s:sorted(ts) for s,ts in fault_tools.items()},
            "answer_diversity": {g:len(v) for g,v in sorted(outcomes.items())},
            "reference_validation": summarize(results), "historical_tasks_screened": len(history),
            "prior_datasets": ["synthetic-v1","fresh-holdout-v1","research-suite-v1","remediation-suite-v1","retry-suite-v1"],
            "separation_checks": ["unique task identifiers", "historical exact and entity/number-normalized request exclusion",
                                  "declared operation skeleton and group exclusion across splits/history",
                                  "exact duplication only inside one same-split clean/fault pair"],
            "limitations": ["Synthetic evaluation-only tasks; no human approval is implied.",
                            "Finite lexical and declared-skeleton screening is not proof of broad semantic independence.",
                            "Known schemas and arithmetic/output atoms recur; dev order_policy_remaining reuses the historical delivered-order remaining-days formula.",
                            "Every fault is one transient read error with an explicit same-arguments retry hint.",
                            "Recovery test covers all six known tools; no unseen-tool or novel-fault-location claim."]}


def build_prompt_data(root, manifest_path="data/manifests/prompt.json"):
    root, manifest_path = Path(root).expanduser(), Path(manifest_path)
    splits = generate_prompt_dataset()
    report = validate_prompt_dataset(splits)
    report["generator_sha256"] = sha256(__file__)
    encoded = {s:"".join(json.dumps(t,ensure_ascii=False)+"\n" for t in rows) for s,rows in splits.items()}
    report["files"] = {}
    for split, text in encoded.items():
        path = root / "data" / DATA_VERSION / (split+".jsonl")
        if path.exists() and path.read_bytes() != text.encode():
            raise ValueError(f"Refusing to replace frozen dataset: {path}")
        report["files"][split] = {"path":str(path),"sha256":hashlib.sha256(text.encode()).hexdigest()}
    manifest_text = json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_text.encode():
        raise ValueError(f"Refusing to replace frozen manifest: {manifest_path}")
    for split, item in report["files"].items():
        path = Path(item["path"])
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(encoded[split])
    if not manifest_path.exists():
        write_json(manifest_path,report)
    return report
