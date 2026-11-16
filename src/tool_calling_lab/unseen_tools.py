"""Tools and state tables excluded from train/dev tool definitions."""
from copy import deepcopy
from .sandbox import schema

UNSEEN_TOOLS = {
    "get_coupon": schema("get_coupon", "查询优惠码的折扣百分比和最低消费金额", "code"),
    "get_warranty": schema("get_warranty", "查询商品保修月数和保修服务商", "product_id"),
}


def execute(state, name, key):
    table = {"get_coupon": "coupons", "get_warranty": "warranties"}.get(name)
    if table is None or key not in state.get(table, {}):
        return {"error": "not_found"}
    return deepcopy(state[table][key])
