"""Read-only deterministic commerce tools; every episode gets fresh state."""
from copy import deepcopy
from operator import add, mul, sub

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

INTEGER_CALCULATOR = {
    "name": "calculate_integer",
    "description": "计算两个整数，从左到右执行加法、减法或乘法，返回 result",
    "parameters": {"type": "object", "properties": {
        "operation": {"type": "string", "enum": ["add", "subtract", "multiply"]},
        "left": {"type": "integer"}, "right": {"type": "integer"},
    }, "required": ["operation", "left", "right"], "additionalProperties": False},
}


def _calculate_integer(arguments):
    operations = {"add": add, "subtract": sub, "multiply": mul}
    if (not isinstance(arguments, dict) or arguments.keys() != {"operation", "left", "right"}
            or not isinstance(arguments["operation"], str) or arguments["operation"] not in operations
            or any(type(arguments[key]) is not int for key in ("left", "right"))):
        return {"error": "invalid_arguments"}
    return {"result": operations[arguments["operation"]](arguments["left"], arguments["right"])}


class Sandbox:
    def __init__(self, state, tools):
        self.state = deepcopy(state)
        self.tools = dict(tools)
        self.fault_plan = deepcopy(state.get("fault_plan", []))
        if not isinstance(self.fault_plan, list):
            raise ValueError("fault_plan must be a list")
        if len(self.fault_plan) > 1:
            raise ValueError("Only one controlled transient fault is supported per task")
        for index, fault in enumerate(self.fault_plan):
            if (not isinstance(fault, dict) or set(fault) != {"tool", "arguments"}
                    or not isinstance(fault["tool"], str) or fault["tool"] not in self.tools
                    or not isinstance(fault["arguments"], dict)):
                raise ValueError("Invalid controlled fault specification")
            if fault in self.fault_plan[:index]:
                raise ValueError("Duplicate controlled fault target")
        self.fault_events = []
        self._faults_consumed = set()
        self._call_count = 0

    def call(self, name, arguments):
        call_index = self._call_count
        self._call_count += 1
        result = self._execute(name, arguments)
        # Validate and execute the read-only operation before considering a
        # fault. Bad tools, arguments and nonexistent records never consume it.
        if "error" not in result:
            for index, fault in enumerate(self.fault_plan):
                if (index not in self._faults_consumed and name == fault["tool"]
                        and arguments == fault["arguments"]):
                    self._faults_consumed.add(index)
                    self.fault_events.append({"plan_index": index, "call_index": call_index,
                                              "tool": name, "arguments": deepcopy(arguments),
                                              "error": "transient_error"})
                    return {"error": "transient_error", "retryable": True,
                            "retry_same_arguments": True}
        return result

    def _execute(self, name, arguments):
        if name not in self.tools:
            return {"error": "tool_not_allowed"}
        if name == INTEGER_CALCULATOR["name"]:
            return _calculate_integer(arguments)
        tables = self.state.get("read_only_tables", {})
        if name in tables:
            spec = self.tools[name]["parameters"]
            required = spec["required"]
            if (len(required) != 1 or not isinstance(arguments, dict) or set(arguments) != set(required)
                    or not isinstance(arguments[required[0]], str)):
                return {"error": "invalid_arguments"}
            return deepcopy(tables[name].get(arguments[required[0]], {"error": "not_found"}))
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
