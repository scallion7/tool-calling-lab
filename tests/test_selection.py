import pytest
from tool_calling_lab.selection import choose, error_weights


def bundles():
    return [{"id": str(i), "group": str(i%3), "family": str(i%2), "stratum": str(i%2), "input_tokens": 100+i%2*10, "loss_tokens": 10} for i in range(100)]


def test_equal_budget_and_no_replacement():
    for strategy in ["random", "error", "diverse"]:
        picked, stats = choose(bundles(), strategy, 10000, 42, {"0": .2, "1": .8})
        assert 9900 <= stats["actual_input_tokens"] <= 10000
        assert len({b['id'] for b in picked}) == len(picked)
        assert choose(bundles(), strategy, 10000, 42, {"0": .2, "1": .8})[1] == stats


def test_budget_cannot_be_faked():
    with pytest.raises(ValueError, match="cannot be matched"):
        choose(bundles(), "random", 1, 42)
    with pytest.raises(ValueError, match="weights required"):
        choose(bundles(), "error", 2000, 42)


def test_weights_use_only_passed_development_errors():
    weights, types = error_weights([{"family": "a", "success": False, "failure": "bad_json"},
                                    {"family": "b", "success": True, "failure": None}])
    assert weights["bad_json"] == weights["correct"]
    assert weights["bad_json"] > weights["wrong_answer"]
    assert types == {"bad_json": 1, "correct": 1}
