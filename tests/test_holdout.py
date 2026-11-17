from copy import deepcopy
from datetime import date
import json

import pytest

from tool_calling_lab.data import generate, reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.holdout import build_holdout, generate_holdout, validate_holdout


def test_new_holdout_is_separated_from_exposed_data():
    splits = generate_holdout()
    result = validate_holdout(splits)
    assert result["split_counts"] == {"dev": 24, "test": 72}
    assert result["group_counts"] == {"dev": 6, "test": 12}
    assert result["reference_validation"]["successes"] == 96
    assert generate_holdout() == splits
    old = [t for rows in generate().values() for t in rows]
    for key in ["id", "group", "user"]:
        assert {t[key] for t in old}.isdisjoint(t[key] for rows in splits.values() for t in rows)


def test_state_consistency_and_return_boundaries():
    splits = generate_holdout()
    return_outcomes = []
    for split, rows in splits.items():
        for task in rows:
            state = task["state"]
            clock = date.fromisoformat(state["clock"])
            for oid, order in state["orders"].items():
                assert len(oid) == 11 and oid.startswith("O")
                assert len(order["product_id"]) == 11 and order["product_id"].startswith("P")
                shipping = state["shipping"][oid]
                eta = date.fromisoformat(shipping["eta"])
                assert shipping["status"] == order["status"]
                if order["status"] == "in_transit":
                    assert order["delivered_days"] == 0 and eta > clock
                else:
                    assert (clock - eta).days == order["delivered_days"]
            if split == "test" and task["family"] == "returns":
                order = next(iter(state["orders"].values()))
                window = state["policies"][order["category"]]["days"]
                terminal = task["goal"]["terminal"]["value"]
                return_outcomes.append((order["status"], order["delivered_days"] - window, terminal["eligible"]))
                assert task["goal"]["enforce_call_order"] is True
                if order["delivered_days"] == window:
                    assert terminal["eligible"] is True and terminal["remaining_days"] == 0
                if order["status"] == "in_transit":
                    assert terminal["eligible"] is False and terminal["remaining_days"] == 0
                wrong = reference_actions(task)
                wrong[-1] = deepcopy(wrong[-1])
                wrong[-1]["value"]["eligible"] = not wrong[-1]["value"]["eligible"]
                assert not evaluate(task, wrong)["success"]
    assert ("delivered", -1, True) in return_outcomes
    assert ("delivered", 0, True) in return_outcomes
    assert ("delivered", 1, False) in return_outcomes


def test_holdout_rejects_leakage_and_exposed_groups():
    splits = generate_holdout()
    old = generate()["test"][0]
    splits["test"][0]["group"] = old["group"]
    with pytest.raises(AssertionError, match="exposed task group"):
        validate_holdout(splits)
    splits = generate_holdout()
    splits["test"][0]["group"] = splits["dev"][0]["group"]
    with pytest.raises(AssertionError, match="group leakage"):
        validate_holdout(splits)


def test_holdout_freezes_data_and_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    first = build_holdout(tmp_path, manifest)
    assert first == build_holdout(tmp_path, manifest)
    original_manifest = manifest.read_bytes()
    test_path = tmp_path / "data" / "fresh-holdout-v1" / "test.jsonl"
    lines = test_path.read_text().splitlines()
    row = json.loads(lines[0]); row["user"] += "tampered"
    lines[0] = json.dumps(row, ensure_ascii=False)
    test_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="frozen dataset"):
        build_holdout(tmp_path, manifest)
    assert manifest.read_bytes() == original_manifest
