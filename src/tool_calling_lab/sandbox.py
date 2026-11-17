"""Read-only deterministic commerce tools; every episode gets fresh state."""
from copy import deepcopy

VERSION = "commerce-v1"
TASK_CLOCK = "2026-11-16"


def schema(name, description, argument):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {argument: {"type": "string"}},
        "required": [argument], "additionalProperties": False,
    }}


SEEN_TOOLS = {
    "get_order": schema("get_order", "查询订单状态、金额、商品及签收天数", "order_id"),
    "get_shipping": schema("get_shipping", "查询订单物流状态和预计送达日期", "order_id"),
    "get_product": schema("get_product", "查询商品名称、类别和价格", "product_id"),
    "get_policy": schema("get_policy", "查询商品类别的退货期限（天）", "category"),
    "get_stock": schema("get_stock", "查询商品库存数量", "product_id"),
    "get_store_hours": schema("get_store_hours", "查询城市门店营业时间", "city"),
}


class Sandbox:
    def __init__(self, state, tools):
        self.state = deepcopy(state)
        self.tools = dict(tools)

    def call(self, name, arguments):
        if name not in self.tools:
            return {"error": "tool_not_allowed"}
        if name in {"filter_inventory", "aggregate_orders", "convert_measurement"}:
            # New analytic implementations are loaded only for their episodes;
            # the original lookup tools keep their historical argument rules.
            from .expanded_tools import execute
            return execute(self.state, name, arguments)
        spec = self.tools[name]["parameters"]
        if (not isinstance(arguments, dict) or set(arguments) != set(spec["required"])
                or any(type(v) is not str or not v for v in arguments.values())):
            return {"error": "invalid_arguments"}
        key = next(iter(arguments.values()))
        table = {"get_order": "orders", "get_shipping": "shipping", "get_product": "products",
                 "get_policy": "policies", "get_stock": "stock", "get_store_hours": "hours"}.get(name)
        if table is None:
            # Held-out implementations are imported only for held-out episodes.
            from .unseen_tools import execute
            return execute(self.state, name, key)
        if key not in self.state.get(table, {}):
            return {"error": "not_found"}
        return deepcopy(self.state[table][key])
