import copy

import pytest

from tool_calling_lab.remediation_selection import select_mixture


def pools():
    def bundle(name, category):
        return dict(id=name, group=category, family=category, stratum=category,
                    input_tokens=10, loss_tokens=2)
    return ([bundle(f"old-{i}", "original") for i in range(30)],
            [bundle(f"new-{category}-{i}", category)
             for category in ("arithmetic", "lookup") for i in range(30)])


SPEC = dict(original_input_tokens=100, added_input_tokens=100,
            token_budget_tolerance=0.01, category_weights={"arithmetic": 100, "lookup": 1})


def test_equal_budget_same_old_data_different_added_priority():
    old, added = pools()
    random, a = select_mixture(old, added, "random_added", SPEC, 42)
    targeted, b = select_mixture(old, added, "targeted_added", SPEC, 42)
    assert [x["id"] for x in random if x["id"].startswith("old-")] == [
        x["id"] for x in targeted if x["id"].startswith("old-")]
    assert a["actual_input_tokens"] == b["actual_input_tokens"] == 200
    assert a["loss_tokens"] == b["loss_tokens"] == 40
    assert b["strata"]["arithmetic"] > a["strata"].get("arithmetic", 0)
    assert len(set(a["task_ids"])) == len(a["task_ids"])


def test_mixture_rejects_overlap_missing_category_and_insufficient_data():
    old, added = pools()
    with pytest.raises(ValueError, match="overlap"):
        select_mixture(old, old, "random_added", SPEC, 42)
    invalid = copy.deepcopy(added)
    invalid[0]["stratum"] = "test_feedback"
    with pytest.raises(ValueError, match="category"):
        select_mixture(old, invalid, "targeted_added", SPEC, 42)
    with pytest.raises(ValueError, match="budget"):
        select_mixture(old[:1], added, "random_added", SPEC, 42)


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), True])
def test_invalid_weights_fail(weight):
    spec = copy.deepcopy(SPEC)
    spec["category_weights"]["arithmetic"] = weight
    with pytest.raises(ValueError, match="positive"):
        select_mixture(*pools(), "targeted_added", spec, 42)
