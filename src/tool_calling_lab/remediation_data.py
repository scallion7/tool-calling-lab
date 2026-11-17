"""R3 remediation pool and frozen task-composition holdouts.

Oracles use construction arithmetic and state fields, never tool/model outputs.
The analytic schemas were exposed in R2; held-out here means absent from the R3
training/development pool, not absent from the model's pretraining or all history.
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
from .evaluation import evaluate, summarize
from .expanded_tools import EXPANDED_TOOLS
from .holdout import generate_holdout
from .io import read_jsonl, sha256, write_json
from .research_data import generate_research_dataset
from .sandbox import SEEN_TOOLS, TASK_CLOCK

DATA_VERSION = "remediation-suite-v1"
SEED = 9327
TRAIN_GROUPS = {
    "arithmetic": ("price_pair_sum", "elapsed_minus_break"),
    "decision": ("stock_reorder", "price_inside_band"),
    "fields": ("order_identifiers", "stock_complete"),
    "dependency": ("order_product_surcharge", "product_policy_nested"),
    "lookup": ("policy_complete", "hours_complete"),
    "clarification": ("order_net_missing_id", "policy_opened_missing_category"),
}
DEV_GROUPS = ("price_square", "stock_none", "shipping_nested", "order_category_match",
              "two_product_category_match", "direct_interval_count")
TEST_GROUPS = ("crossnight_net_minutes", "discounted_quantity", "ceil_installments",
               "reserve_with_buffer", "shipping_in_window", "product_nested_identity",
               "policy_wrapped_record", "order_product_stock_value", "order_vs_two_products",
               "two_product_price_gap", "two_stores_longer", "product_policy_condition")
UNSEEN_GROUPS = ("inventory_count_enough", "inventory_contains_id", "orders_mean_total",
                 "orders_mean_exceeds", "converted_length_batch", "converted_mass_net")


def _call(name, **arguments):
    return {"tool": name, "arguments": arguments}


def _minutes(text):
    hours, minutes = map(int, text.split(":"))
    return hours * 60 + minutes


def _time(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _base(split, group, i, rng, identity):
    oid, pid, other = [prefix + f"{identity.getrandbits(48):012X}" for prefix in ("O", "P", "P")]
    city, other_city = rng.sample(["苏州", "天津", "长沙", "西安", "厦门", "青岛"], 2)
    category, other_category = rng.sample(["服装", "数码", "日用品", "图书", "家居", "玩具"], 2)
    delivered = bool(i % 2)
    days = rng.randrange(0, 31) if delivered else 0
    status = "delivered" if delivered else "in_transit"
    eta = date.fromisoformat(TASK_CLOCK) + timedelta(days=-days if delivered else rng.randrange(1, 8))
    price = 4 * rng.randrange(4, 31)
    quantity = rng.randrange(20, 71)
    reserved = rng.randrange(1, quantity)
    opening = rng.randrange(7, 11) * 60 + rng.choice([0, 15, 30, 45])
    duration = rng.choice([360, 390, 420, 450, 480, 510, 540])
    state = {
        "clock": TASK_CLOCK,
        "orders": {oid: {"status": status, "total": rng.randrange(90, 501), "product_id": pid,
                          "category": category, "delivered_days": days}},
        "shipping": {oid: {"status": status, "eta": eta.isoformat(), "carrier": rng.choice(["顺丰", "中通", "圆通"])}},
        "products": {pid: {"name": "商品-" + pid[1:], "category": category, "price": price},
                     other: {"name": "商品-" + other[1:], "category": other_category, "price": rng.randrange(10, 101)}},
        "policies": {category: {"category": category, "days": rng.choice([7, 14, 21, 30]), "opened_allowed": bool(i % 2)}},
        "stock": {pid: {"quantity": quantity, "reserved": reserved, "warehouse": rng.choice(["北仓", "南仓", "东仓"])}},
        "hours": {city: {"open": _time(opening), "close": _time(opening + duration), "timezone": "Asia/Shanghai"},
                  other_city: {"open": "08:30", "close": _time(510 + rng.choice([330, 390, 450, 510])), "timezone": "Asia/Shanghai"}},
    }
    return {
        "id": f"remediation-{split}-{group}-{i:03}", "group": "remediation:" + group,
        "family": group, "split": split, "version": DATA_VERSION,
        "tool_version": "commerce-v1+analytics-v1", "review_status": "automatic_only_pending_human_review",
        "request_id": "R" + f"{identity.getrandbits(48):012X}", "state": state,
        "tools": deepcopy(SEEN_TOOLS), "max_actions": 4,
    }, (oid, pid, other, category, city, other_city)


def _finish(task, category, skeleton, request, calls, value, variable_field, *, dependent=False):
    fields = list(value)
    task.update(category=category, output_fields=fields, skeleton=skeleton)
    task["user"] = (f"业务咨询 {task['request_id']}。" + request
                    + f" 最终只输出answer动作，value顶层字段严格为{','.join(fields)}；不要增加字段。")
    task["goal"] = {"required_calls": calls, "terminal": {"type": "answer", "value": value}}
    if dependent:
        task["goal"].update(enforce_call_order=True, require_observation_between_calls=True)
    task["task_contract"] = {"terminal": "answer", "output_fields": fields,
                             "dependency": "observed_order" if dependent else "independent_calls"}
    task["quality_checks"] = {"variable_answer_field": variable_field}
    return task


def _clarify(task, request, field, skeleton):
    task.update(category="clarification", output_fields=[], skeleton=skeleton)
    task["user"] = f"业务咨询 {task['request_id']}。{request} 先用clarify动作询问缺失的必需标识，不得调用工具或猜测。"
    task["goal"] = {"required_calls": [], "terminal": {"type": "clarify", "field": field}}
    task["task_contract"] = {"terminal": "clarify", "output_fields": [], "missing_field": field}
    task["quality_checks"] = {"variable_answer_field": None, "constant_terminal_reason": "Fixed missing parameter per clarification skeleton"}
    return task


def _seen(split, name, i, rng, identity):
    t, (oid, pid, other, category, city, other_city) = _base(split, name, i, rng, identity)
    state = t["state"]
    order, product, second = state["orders"][oid], state["products"][pid], state["products"][other]
    stock, policy, hours = state["stock"][pid], state["policies"][category], state["hours"][city]
    oc, pc, qc = _call("get_order", order_id=oid), _call("get_product", product_id=pid), _call("get_product", product_id=other)
    sc, hc = _call("get_stock", product_id=pid), _call("get_store_hours", city=city)
    plc, shc = _call("get_policy", category=category), _call("get_shipping", order_id=oid)
    available = stock["quantity"] - stock["reserved"]
    elapsed = _minutes(hours["close"]) - _minutes(hours["open"])
    finish = lambda cat, sig, request, calls, value, field, **kw: _finish(t, cat, sig, request, calls, value, field, **kw)
    if name == "price_pair_sum":
        return finish("arithmetic", "get_product(A),get_product(B)->sum(priceA,priceB)",
                      f"分别核实商品{pid}和{other}的price，求两者价格之和，返回sum_price。", [pc, qc],
                      {"sum_price": product["price"] + second["price"]}, "sum_price")
    if name == "elapsed_minus_break":
        pause = [15, 30, 45, 60][i % 4]
        return finish("arithmetic", "get_store_hours->same_day_minutes(close-open)-pause",
                      f"查询{city}门店open、close，两者同一天。扣除中途暂停营业{pause}分钟，net_minutes=(close减open的分钟数)减暂停分钟数。",
                      [hc], {"net_minutes": elapsed - pause}, "net_minutes")
    if name == "stock_reorder":
        threshold = available + (-1 if i % 2 else 1)
        return finish("decision", "get_stock->(quantity-reserved)<=threshold",
                      f"查询商品{pid}库存，available=quantity-reserved；当available<={threshold}时needs_reorder为true，否则false。",
                      [sc], {"needs_reorder": available <= threshold}, "needs_reorder")
    if name == "price_inside_band":
        low, high = (product["price"] - 2, product["price"] + 2) if i % 2 else (product["price"] + 1, product["price"] + 5)
        return finish("decision", "get_product->low<=price<=high",
                      f"核实商品{pid}的price，判断它是否在闭区间[{low},{high}]，返回布尔in_band。", [pc],
                      {"in_band": low <= product["price"] <= high}, "in_band")
    if name == "order_identifiers":
        value = {key: order[key] for key in ("status", "product_id", "category")}
        return finish("fields", "get_order->project(status,product_id,category)",
                      f"查询订单{oid}，只保留status、product_id、category三个原字段。", [oc], value, "product_id")
    if name == "stock_complete":
        return finish("fields", "get_stock->project(quantity,reserved,warehouse)",
                      f"查询商品{pid}库存，返回quantity、reserved、warehouse三个原字段，勿计算可用量。", [sc],
                      {key: stock[key] for key in ("quantity", "reserved", "warehouse")}, "quantity")
    if name == "order_product_surcharge":
        fee = [3, 7, 9, 13][i % 4]
        return finish("dependency", "get_order->observed get_product(product_id)->total+price+fee",
                      f"先查询订单{oid}，收到结果后用其product_id查询商品。charge=订单total+商品price+固定费用{fee}。",
                      [oc, pc], {"charge": order["total"] + product["price"] + fee}, "charge", dependent=True)
    if name == "product_policy_nested":
        return finish("dependency", "get_product->observed get_policy(category)->name,nested_policy(days,opened_allowed)",
                      f"先查询商品{pid}，收到结果后用其category查询退货政策。返回name，以及policy对象（只含days和opened_allowed）。",
                      [pc, plc], {"name": product["name"], "policy": {key: policy[key] for key in ("days", "opened_allowed")}},
                      "name", dependent=True)
    if name == "policy_complete":
        return finish("lookup", "get_policy->project(category,days,opened_allowed)",
                      f"查询类别{category}的政策，原样返回category、days和opened_allowed三个字段。", [plc], deepcopy(policy), "days")
    if name == "hours_complete":
        return finish("lookup", "get_store_hours->project(open,close,timezone)",
                      f"查询{city}门店，原样返回open、close、timezone三个字段。", [hc], deepcopy(hours), "open")
    if name == "order_net_missing_id":
        return _clarify(t, f"想查询订单total并减去{3+i%7}元优惠，但未提供order_id。", "order_id",
                        "clarify_order_id_before_order_net_arithmetic")
    if name == "policy_opened_missing_category":
        return _clarify(t, "想知道已拆封商品能否退货，但未提供商品category。", "category",
                        "clarify_category_before_policy_opened_decision")
    if name == "price_square":
        return finish("arithmetic", "get_product->square(price)", f"查询商品{pid}的price，返回squared=price乘price。",
                      [pc], {"squared": product["price"] ** 2}, "squared")
    if name == "stock_none":
        stock["reserved"] = stock["quantity"] if i % 2 else stock["quantity"] - i - 1
        return finish("decision", "get_stock->quantity==reserved", f"查询商品{pid}库存，返回布尔no_available=(quantity等于reserved)。",
                      [sc], {"no_available": stock["quantity"] == stock["reserved"]}, "no_available")
    if name == "shipping_nested":
        ship = state["shipping"][oid]
        return finish("fields", "get_shipping->nested_shipment(status,eta),carrier",
                      f"查询订单{oid}物流；shipment对象只含status和eta，carrier单独放在value顶层。", [shc],
                      {"shipment": {"status": ship["status"], "eta": ship["eta"]}, "carrier": ship["carrier"]}, "shipment")
    if name == "order_category_match":
        # Keep business state coherent; vary the user's requested category to
        # exercise each conjunct with a separate counterexample.
        cap = product["price"] + (-1 if i == 1 else 1)
        requested_category = second["category"] if i == 2 else category
        same = product["category"] == requested_category
        within = product["price"] <= cap
        task = finish("dependency", "get_order->observed get_product(product_id)->category==requested_category and price<=cap",
                      f"先查询订单{oid}，收到结果后用product_id查询商品。"
                      f"match表示商品category为{requested_category}且商品price<={cap}，只返回布尔match。",
                      [oc, pc], {"match": same and within}, "match", dependent=True)
        task["quality_checks"]["condition_truth"] = {"category_matches_request": same, "within_cap": within}
        task["oracle_parameters"] = {"requested_category": requested_category, "price_cap": cap}
        return task
    if name == "two_product_category_match":
        second["category"] = category if i % 2 else second["category"]
        return finish("decision", "get_product(A),get_product(B)->categoryA==categoryB",
                      f"分别查询商品{pid}和{other}，返回布尔same_category，判断两者category是否相同。", [pc, qc],
                      {"same_category": product["category"] == second["category"]}, "same_category")
    if name == "direct_interval_count":
        values = [-3, i, i + 1, 7, 9]
        threshold = i + 2
        return finish("arithmetic", "no_tool->count(0<x<upper)",
                      f"无需工具。列表{values}中有多少个位置的整数严格大于0且严格小于{threshold}？返回count。",
                      [], {"count": sum(0 < x < threshold for x in values)}, "count")
    if name == "crossnight_net_minutes":
        opening, closing, pause = [1305, 1335, 1395, 1365][i], [90, 135, 195, 105][i], [15, 30, 45, 0][i]
        hours.update(open=_time(opening), close=_time(closing))
        return finish("arithmetic", "get_store_hours->next_day_minutes(close-open+24h)-pause",
                      f"查询{city}门店。open是当天，close是次日；中途暂停{pause}分钟。net_minutes为跨午夜的营业分钟数扣除暂停。",
                      [hc], {"net_minutes": 1440 - opening + closing - pause}, "net_minutes")
    if name == "discounted_quantity":
        units, percent = [2, 3, 4, 5][i], [25, 50, 75, 25][i]
        return finish("arithmetic", "get_product->price*units*(100-discount_percent)/100",
                      f"查询商品{pid}的price；购买{units}件，减免原总价的{percent}%。payable=price*{units}*(100-{percent})/100。",
                      [pc], {"payable": product["price"] * units * (100-percent) // 100}, "payable")
    if name == "ceil_installments":
        per = [17, 23, 31, 37][i]
        return finish("arithmetic", "get_order->ceil(total/payment)",
                      f"查询订单{oid}的total，每次最多支付{per}，最后一次可少付。返回付清所需最少次数payments（向上取整）。",
                      [oc], {"payments": (order["total"] + per - 1) // per}, "payments")
    if name == "reserve_with_buffer":
        request = max(1, available - 5)
        remaining = available - request
        buffer = remaining + (-1 if i % 2 else 1)
        return finish("decision", "get_stock->remaining=quantity-reserved-request;remaining>=buffer",
                      f"查询商品{pid}库存，拟新增预留{request}件，但不实际修改库存。remaining=quantity-reserved-{request}；"
                      f"只有remaining>={buffer}才ok。返回remaining和布尔ok。", [sc],
                      {"remaining": remaining, "ok": remaining >= buffer}, "ok")
    if name == "shipping_in_window":
        eta = date.fromisoformat(state["shipping"][oid]["eta"])
        left, right = [(-2, 1), (1, 3), (-3, -1), (0, 2)][i]
        start, end = eta + timedelta(days=left), eta + timedelta(days=right)
        return finish("decision", "get_shipping->start<=eta<=end",
                      f"查询订单{oid}的eta；返回in_window，表示预计到达日期是否落在{start.isoformat()}至{end.isoformat()}闭区间内。",
                      [shc], {"in_window": start <= eta <= end}, "in_window")
    if name == "product_nested_identity":
        return finish("fields", "get_product->nested_item(name,category),price",
                      f"查询商品{pid}；item对象只包含name和category，price单独放在value顶层。", [pc],
                      {"item": {"name": product["name"], "category": product["category"]}, "price": product["price"]}, "price")
    if name == "policy_wrapped_record":
        return finish("fields", "get_policy->singleton_list_rules(category,opened_allowed)",
                      f"查询类别{category}的政策；value只含rules数组，数组恰有一个对象，该对象只含category与opened_allowed。",
                      [plc], {"rules": [{"category": policy["category"], "opened_allowed": policy["opened_allowed"]}]}, "rules")
    if name == "order_product_stock_value":
        return finish("dependency", "get_order->observed get_product(product_id)->observed get_stock(product_id)->price*(quantity-reserved)",
                      f"先查询订单{oid}取得product_id，再查询该商品；收到商品结果后再查询该商品库存。"
                      "stock_value=商品price*(库存quantity-reserved)，只返回stock_value。",
                      [oc, pc, sc], {"stock_value": product["price"] * available}, "stock_value", dependent=True)
    if name == "order_vs_two_products":
        order["total"] = 2 * product["price"] + [-1, 0, 1, 5][i]
        return finish("dependency", "get_order->observed get_product(product_id)->total>=2*price",
                      f"先查询订单{oid}，收到结果后按product_id查询商品；enough表示订单total是否至少等于2*商品price。",
                      [oc, pc], {"enough": order["total"] >= 2 * product["price"]}, "enough", dependent=True)
    if name == "two_product_price_gap":
        second["price"] = product["price"] + [-9, 0, 5, 13][i]
        return finish("arithmetic", "get_product(A),get_product(B)->abs(priceA-priceB)",
                      f"分别查询商品{pid}与{other}；返回gap=两者price差值的绝对值。", [pc, qc],
                      {"gap": abs(product["price"] - second["price"])}, "gap")
    if name == "two_stores_longer":
        delta = [-60, 0, 30, 90][i]
        other_hours = state["hours"][other_city]
        other_hours["close"] = _time(_minutes(other_hours["open"]) + elapsed + delta)
        winner = city if delta < 0 else other_city if delta > 0 else "equal"
        return finish("arithmetic", "get_store_hours(A),get_store_hours(B)->argmax_same_day_duration",
                      f"分别查询{city}和{other_city}门店，两者均同一天营业。比较close-open的分钟数；longer返回营业更久的城市，相同则字符串equal。",
                      [hc, _call("get_store_hours", city=other_city)], {"longer": winner}, "longer")
    if name == "product_policy_condition":
        held, opened = policy["days"] + [-1, 0, 1, -2][i], [True, True, False, False][i]
        return finish("dependency", "get_product->observed get_policy(category)->held<=days and(not_opened or opened_allowed)",
                      f"先查询商品{pid}取得category，收到结果后查该类别政策。已持有{held}天，opened为{str(opened).lower()}。"
                      "eligible要求持有天数<=days，且未拆封或opened_allowed为true。",
                      [pc, plc], {"eligible": held <= policy["days"] and (not opened or policy["opened_allowed"])}, "eligible", dependent=True)
    raise ValueError(name)


def _unseen(name, i, rng, identity):
    t, _ = _base("unseen_test", name, i, rng, identity)
    t["tools"], t["state"] = deepcopy(EXPANDED_TOOLS), {"clock": TASK_CLOCK}
    finish = lambda sig, req, calls, value, field: _finish(t, "heldout_analytic", sig, req, calls, value, field)
    if name.startswith("inventory"):
        count = i
        threshold, maximum, category = 6 + i, 60 + i * 9, "数码"
        ids = ["A" + f"{identity.getrandbits(48):012X}" for _ in range(count)]
        t["state"]["analytics_inventory"] = [
            {"product_id": pid, "category": category, "quantity": threshold + j, "price": maximum - j}
            for j, pid in enumerate(ids)] + [
            {"product_id": "A" + f"{identity.getrandbits(48):012X}", "category": category, "quantity": threshold-1, "price": maximum},
            {"product_id": "A" + f"{identity.getrandbits(48):012X}", "category": category, "quantity": threshold, "price": maximum+1},
            {"product_id": "A" + f"{identity.getrandbits(48):012X}", "category": "家居", "quantity": threshold, "price": maximum}]
        rng.shuffle(t["state"]["analytics_inventory"])
        call = _call("filter_inventory", category=category, min_quantity=threshold, max_price=maximum)
        request = f"调用筛选工具，条件category={category}、quantity>={threshold}且price<={maximum}。"
        if name == "inventory_count_enough":
            desired = [1, 1, 3, 2][i]
            return finish("filter_inventory->count>=desired", request + f"只返回enough，表示返回的count是否至少为{desired}。",
                          [call], {"enough": count >= desired}, "enough")
        target = ids[-1] if i % 2 else "A" + f"{identity.getrandbits(48):012X}"
        return finish("filter_inventory->target in product_ids", request + f"只返回contains，判断商品标识{target}是否属于筛选结果。",
                      [call], {"contains": target in ids}, "contains")
    if name.startswith("orders"):
        minimum = 15 + i * 4
        totals = [minimum + 4 * j for j in range(i+1)]
        t["state"]["analytics_orders"] = [
            {"order_id": "A" + f"{identity.getrandbits(48):012X}", "status": "in_transit", "total": total} for total in totals]
        t["state"]["analytics_orders"] += [
            {"order_id": "A" + f"{identity.getrandbits(48):012X}", "status": "delivered", "total": minimum+30},
            {"order_id": "A" + f"{identity.getrandbits(48):012X}", "status": "in_transit", "total": minimum-1}]
        rng.shuffle(t["state"]["analytics_orders"])
        avg = sum(totals) / len(totals)
        call = _call("aggregate_orders", status="in_transit", minimum_total=minimum)
        req = f"调用聚合工具，status=in_transit且minimum_total={minimum}。本题至少一单符合条件。"
        if name == "orders_mean_total":
            return finish("aggregate_orders->total/count", req + "mean=工具返回total/count，只返回mean。", [call], {"mean": avg}, "mean")
        cutoff = avg + [-1, 1, -2, 2][i]
        return finish("aggregate_orders->total/count>cutoff", req + f"返回high，表示total/count是否严格大于{cutoff}。",
                      [call], {"high": avg > cutoff}, "high")
    if name == "converted_length_batch":
        meters, pieces = [0.75, 1.25, 2, 2.5][i], [2, 3, 4, 5][i]
        return finish("convert_measurement(m->cm)->value*pieces",
                      f"必须调用工具将单件长度{meters} m转为cm；共{pieces}件。total_cm=换算结果value*{pieces}。",
                      [_call("convert_measurement", value=meters, from_unit="m", to_unit="cm")],
                      {"total_cm": int(meters * 100) * pieces}, "total_cm")
    grams, tare = [1500, 2250, 3750, 5000][i], [0.25, 0.5, 0.75, 1][i]
    return finish("convert_measurement(g->kg)->value-tare",
                  f"必须调用工具将毛重{grams} g转为kg；包装重{tare} kg，net_kg=换算结果value-{tare}。",
                  [_call("convert_measurement", value=grams, from_unit="g", to_unit="kg")],
                  {"net_kg": grams / 1000 - tare}, "net_kg")


def generate_remediation_dataset(include_recovery=True):
    rng, identity = random.Random(SEED), random.Random(287193)
    splits = {"train": [], "dev": [], "test": [], "unseen_test": []}
    for category, groups in TRAIN_GROUPS.items():
        for group in groups:
            splits["train"].extend(_seen("train", group, i, rng, identity) for i in range(32))
            assert all(t["category"] == category for t in splits["train"][-32:])
    for split, groups in (("dev", DEV_GROUPS), ("test", TEST_GROUPS)):
        for group in groups:
            splits[split].extend(_seen(split, group, i, rng, identity) for i in range(4))
    for group in UNSEEN_GROUPS:
        splits["unseen_test"].extend(_unseen(group, i, rng, identity) for i in range(4))
    if include_recovery:
        from .recovery import generate_recovery_tasks
        splits["recovery_test"] = generate_recovery_tasks()
    for split, rows in splits.items():
        random.Random(SEED + len(split)).shuffle(rows)
    return splits


def normalized_request(task):
    """Lexical duplicate screen; not a claim of semantic equivalence detection."""
    text = task["user"]
    text = re.sub(r"[OPRA][0-9A-F]{10,}", "<ID>", text)
    text = re.sub(r"\d+(?:\.\d+)?", "<N>", text)
    for city in ("上海", "北京", "杭州", "南京", "成都", "武汉", "苏州", "天津", "长沙", "西安", "厦门", "青岛"):
        text = text.replace(city, "<CITY>")
    for category in ("服装", "数码", "日用品", "图书", "家居", "玩具"):
        text = text.replace(category, "<CATEGORY>")
    return text


def validate_remediation_dataset(splits):
    historical = [t for ds in (generate_original(), generate_holdout(), generate_research_dataset()) for rows in ds.values() for t in rows]
    old_ids, old_users = ({t[k] for t in historical} for k in ("id", "user"))
    old_normalized = {normalized_request(t) for t in historical}
    ids, owners, skeletons, normalized = set(), {}, {}, {}
    outcomes, checked = defaultdict(set), []
    for split, tasks in splits.items():
        for t in tasks:
            if t["id"] in ids or t["id"] in old_ids or t["user"] in old_users:
                raise ValueError("Task identifier or exact historical request collision")
            ids.add(t["id"])
            if t["split"] != split or owners.setdefault(t["group"], split) != split:
                raise ValueError("Task group crosses splits")
            sig = t.get("skeleton", t["group"])
            if skeletons.setdefault(sig, split) != split:
                raise ValueError("Declared operation skeleton crosses splits")
            norm = normalized_request(t)
            if norm in old_normalized or normalized.setdefault(norm, split) != split:
                raise ValueError("Normalized request crosses split/history")
            terminal = t["goal"]["terminal"]
            if t.get("output_fields", []) != (list(terminal["value"]) if terminal["type"] == "answer" else []):
                raise ValueError("Declared output fields disagree with oracle")
            if split not in ("unseen_test", "recovery_test"):
                if set(t["tools"]) != set(SEEN_TOOLS) or set(t["state"]) & {"analytics_inventory", "analytics_orders"}:
                    raise ValueError("Analytic tool or state leaked into training/development")
            if split == "unseen_test":
                if set(t["tools"]) != set(EXPANDED_TOOLS):
                    raise ValueError("Held-out analytic tool set must match EXPANDED_TOOLS exactly")
                if set(t["state"]) - {"clock", "analytics_inventory", "analytics_orders"}:
                    raise ValueError("Seen or undeclared state leaked into held-out analytic tasks")
            for oid, order in t["state"].get("orders", {}).items():
                shipping = t["state"]["shipping"][oid]
                expected = date.fromisoformat(TASK_CLOCK) + timedelta(days=-order["delivered_days"])
                if shipping["status"] != order["status"]:
                    raise ValueError("Inconsistent order/shipping status")
                if order["status"] == "delivered" and shipping["eta"] != expected.isoformat():
                    raise ValueError("Inconsistent delivery clock")
                if order["status"] != "delivered" and (order["delivered_days"] != 0 or shipping["eta"] <= TASK_CLOCK):
                    raise ValueError("Inconsistent in-transit clock")
            if any(not 0 <= stock["reserved"] <= stock["quantity"] for stock in t["state"].get("stock", {}).values()):
                raise ValueError("Inconsistent inventory")
            actions = reference_actions(t)
            if len(actions) > t["max_actions"]:
                raise ValueError("Reference exceeds action budget")
            result = evaluate(t, actions, t["max_actions"], action_turns=list(range(len(actions))))
            if not result["success"]:
                raise ValueError((t["id"], result))
            checked.append(result)
            field = t.get("quality_checks", {}).get("variable_answer_field")
            if field is not None:
                outcomes[t["group"]].add(json.dumps(terminal["value"][field], sort_keys=True))
    if any(len(values) < 2 for values in outcomes.values()):
        raise ValueError("Constant declared target field in task group")
    recovery_result = None
    if "recovery_test" in splits:
        from .recovery import validate_recovery_tasks
        recovery_result = validate_recovery_tasks(splits["recovery_test"])
    return {
        "version": DATA_VERSION, "seed": SEED, "review_status": "automatic_only_pending_human_review",
        "split_counts": {s: len(ts) for s, ts in splits.items()},
        "group_counts": {s: len({t['group'] for t in ts}) for s, ts in splits.items()},
        "category_counts": {s: dict(sorted(Counter(t.get('category', 'recovery') for t in ts).items())) for s, ts in splits.items()},
        "reference_validation": summarize(checked), "recovery_validation": recovery_result,
        "answer_diversity": {g: len(v) for g, v in sorted(outcomes.items())},
        "prior_datasets": ["synthetic-v1", "fresh-holdout-v1", "research-suite-v1"],
        "separation_checks": ["globally unique task IDs", "exact and entity/number-normalized historical request exclusion",
                              "declared group and operation-skeleton isolation across current splits"],
        "heldout_tool_scope": "Analytic schemas absent from R3 training/development; exposed in prior R2 evaluation and not claimed unseen to pretraining.",
        "limitations": ["Generated simulation and references await actual human review.",
                        "Declared skeleton and lexical screens are finite checks, not proof of broad semantic independence.",
                        "Nested/wrapped records assess output-contract transfer over known fields, not new business semantics.",
                        "The three-call workflow uses order-derived product_id for both later calls; it enforces an observed sequence, not three successive parameter dependencies.",
                        "product_policy_condition composes a previously exposed eligibility predicate with category lookup, not a new atomic decision rule.",
                        "Clarification training intentionally retains previously exposed basic behavior.",
                        "Recovery clean/fault pairs intentionally share the same user request and business state within one split.",
                        "Historical R2 inventory_count prompts remain unchanged; new analytic tasks use explicit disjoint output contracts."],
    }


def build_remediation_dataset(root, manifest_path):
    root, manifest_path = Path(root).expanduser(), Path(manifest_path)
    splits = generate_remediation_dataset()
    result = validate_remediation_dataset(splits)
    result["generator_sha256"] = sha256(__file__)
    result["recovery_generator_sha256"] = sha256(Path(__file__).with_name("recovery.py"))
    result["files"] = {}
    encoded = {}
    for split, rows in splits.items():
        path = root / "data" / DATA_VERSION / (split + ".jsonl")
        encoded[split] = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.exists() and path.read_bytes() != encoded[split].encode():
            raise ValueError(f"Refusing to replace frozen dataset: {path}")
        result["files"][split] = {"path": str(path), "sha256": hashlib.sha256(encoded[split].encode()).hexdigest()}
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_bytes() != text.encode():
        raise ValueError(f"Refusing to replace frozen manifest: {manifest_path}")
    for split, item in result["files"].items():
        path = Path(item["path"])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(encoded[split])
    if not manifest_path.exists():
        write_json(manifest_path, result)
    return result
