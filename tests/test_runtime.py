import pytest
from tool_calling_lab.runtime import remaining_hours


def test_budget_counts_failures_and_running_reservations():
    budget = {"status": "confirmed_by_user", "total_gpu_hours": 12}
    entries = [{"status": "failed", "gpu_hours": 1, "reserved_hours": 2},
               {"status": "running", "reserved_hours": 2}]
    assert remaining_hours(budget, entries) == 9
    assert remaining_hours(budget, [{"gpu_hours": 15, "reserved_hours": 2}]) == 0
    budget["status"] = "pending"
    with pytest.raises(ValueError): remaining_hours(budget, [])
