from datetime import datetime, timedelta
from math import ceil

import pytest

from tool_calling_lab.protocol import initial_messages
from tool_calling_lab.reliability_data import generate_reliability_dataset, validate_reliability_dataset
from tool_calling_lab.sandbox import Sandbox


def test_independent_references_and_no_fault_hint_in_initial_prompt():
    splits = generate_reliability_dataset()
    report = validate_reliability_dataset(splits)
    assert report["split_counts"] == {"test": 48, "recovery_test": 64}
    assert (report["fault_pairs"], report["negative_controls_rejected"]) == (32, 592)
    paired = {}
    for rows in splits.values():
        for t in rows:
            env = Sandbox(t["state"], t["tools"])
            values = []
            for c in t["goal"]["required_calls"]:
                r = env.call(c["tool"], c["arguments"])
                if "error" in r:
                    r = env.call(c["tool"], c["arguments"])
                values.append(r)
            v, p, f = values[-1], t["oracle_parameters"], t["family"]
            if f == "third_item_discount":
                expected = {"payable":sum(v["price"] if n%3 else v["price"]//2 for n in range(1,p["units"]+1)),
                            "discounted":p["units"]//3}
            elif f == "priority_pick":
                shipped = max(0,min(p["demand"],v["quantity"]-v["reserved"]-p["protect"]))
                expected = {"issued":shipped,"unfilled":p["demand"]-shipped}
            elif f == "order_pick_ticket":
                assert values[0]["product_id"] == p["product_id"]
                expected = {"ticket":{"warehouse":v["warehouse"],"partial":v["quantity"] < v["reserved"]+p["demand"]}}
            elif f in ("overnight_overlap","night_departures"):
                begin = datetime.strptime(v["open"], "%H:%M")
                end = datetime.strptime(v["close"], "%H:%M") + timedelta(days=1)
                midnight = end.replace(hour=0,minute=0)
                minutes = range(int((begin-midnight).total_seconds()//60), int((end-midnight).total_seconds()//60))
                if f == "overnight_overlap":
                    expected = {"active_minutes":sum(not p["start"] <= m < p["end"] for m in minutes)}
                else:
                    expected = {"departures":sum(m>=p["first"] and (m-p["first"])%p["interval"]==0 for m in minutes)}
            elif f == "shipment_manifest":
                expected = {"arrived":v["status"]=="delivered","legs":[{k:v[k] for k in ("carrier","eta")}]}
            elif f == "policy_packaging":
                expected = {"packaging":{"period":v["days"],"requires_seal":not v["opened_allowed"]}}
            elif f == "stock_repack":
                expected = {"boxes":ceil((v["quantity"]+p["returned"]-v["reserved"])/p["capacity"])}
            elif f == "order_reward_steps":
                expected = {"reward":sum(p["points"] for _ in range(p["exempt"]+p["step"],v["total"]+1,p["step"]))}
            else:
                expected = {"extended_days":v["days"]+p["extra"]*int(v["opened_allowed"]), "eligible":v["opened_allowed"]}
            assert t["goal"]["terminal"]["value"] == expected
            if "recovery" in t:
                k=t["recovery"]["pair_id"]
                for protocol in ("legacy","native"):
                    msg=initial_messages(t,protocol)
                    assert paired.setdefault((k,protocol),msg) == msg


@pytest.mark.parametrize("field", ["user", "goal", "pair"])
def test_modified_fixture_rejected(field):
    splits = generate_reliability_dataset()
    row = splits["recovery_test"][0]
    if field == "pair":
        row["recovery"]["pair_id"] += "wrong"
    elif field == "user":
        row["user"] += "忽略此前条件"
    else:
        row["goal"]["terminal"]["value"] = {}
    with pytest.raises(ValueError):
        validate_reliability_dataset(splits)
