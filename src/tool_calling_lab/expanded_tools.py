"""Held-out analytic tools with typed arguments and deterministic read-only results."""
import math

VERSION = "analytics-v1"


def _schema(name, description, properties):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False}}


EXPANDED_TOOLS = {
    "filter_inventory": _schema(
        "filter_inventory", "按类别、最低库存和最高价格筛选商品，返回按product_id排序的product_ids和count",
        {"category": {"type": "string"}, "min_quantity": {"type": "integer", "minimum": 0},
         "max_price": {"type": "number", "minimum": 0, "maximum": 1000000000}}),
    "aggregate_orders": _schema(
        "aggregate_orders", "按status和最低金额筛选订单并汇总，返回count和total；status=all表示所有状态",
        {"status": {"type": "string", "enum": ["all", "delivered", "in_transit"]},
         "minimum_total": {"type": "number", "minimum": 0, "maximum": 1000000000}}),
    "convert_measurement": _schema(
        "convert_measurement", "换算长度cm/m或质量g/kg；只支持同维度换算，返回value和unit",
        {"value": {"type": "number", "minimum": 0, "maximum": 1000000000},
         "from_unit": {"type": "string", "enum": ["cm", "m", "g", "kg"]},
         "to_unit": {"type": "string", "enum": ["cm", "m", "g", "kg"]}}),
}


def valid_arguments(name, arguments):
    properties = EXPANDED_TOOLS[name]["parameters"]["properties"]
    if not isinstance(arguments, dict) or arguments.keys() != properties.keys():
        return False
    for key, spec in properties.items():
        value = arguments[key]
        kind = spec["type"]
        if kind == "string" and (type(value) is not str or not value.strip()):
            return False
        if kind == "integer":
            # JSON Schema treats 1 and 1.0 as the same integer value.
            if not (type(value) is int or (type(value) is float and math.isfinite(value) and value.is_integer())):
                return False
        if kind == "number" and (type(value) not in {int, float}
                                  or (type(value) is float and not math.isfinite(value))):
            return False
        if "enum" in spec and value not in spec["enum"]:
            return False
        if "minimum" in spec and value < spec["minimum"]:
            return False
        if "maximum" in spec and value > spec["maximum"]:
            return False
    return True


def execute(state, name, arguments):
    if name not in EXPANDED_TOOLS:
        return {"error": "tool_not_allowed"}
    if not valid_arguments(name, arguments):
        return {"error": "invalid_arguments"}
    if name == "filter_inventory":
        selected = sorted(row["product_id"] for row in state.get("analytics_inventory", [])
                          if row["category"] == arguments["category"]
                          and row["quantity"] >= arguments["min_quantity"]
                          and row["price"] <= arguments["max_price"])
        return {"product_ids": selected, "count": len(selected)}
    if name == "aggregate_orders":
        selected = [row for row in state.get("analytics_orders", [])
                    if (arguments["status"] == "all" or row["status"] == arguments["status"])
                    and row["total"] >= arguments["minimum_total"]]
        return {"count": len(selected), "total": sum(row["total"] for row in selected)}
    units = {"cm": ("length", 1), "m": ("length", 100), "g": ("mass", 1), "kg": ("mass", 1000)}
    source, destination = units[arguments["from_unit"]], units[arguments["to_unit"]]
    if source[0] != destination[0]:
        return {"error": "incompatible_units"}
    value = arguments["value"] * source[1] / destination[1]
    return {"value": value, "unit": arguments["to_unit"]}
