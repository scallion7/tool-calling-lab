import pytest
from tool_calling_lab.runtime import remaining_hours, ledger_digest, campaign_remaining_hours, remaining_run_seconds


def test_budget_counts_failures_and_running_reservations():
    budget = {"status": "confirmed_by_user", "total_gpu_hours": 12}
    entries = [{"status": "failed", "gpu_hours": 1, "reserved_hours": 2},
               {"status": "running", "reserved_hours": 2}]
    assert remaining_hours(budget, entries) == 9
    assert remaining_hours(budget, [{"gpu_hours": 15, "reserved_hours": 2}]) == 0
    budget["status"] = "pending"
    with pytest.raises(ValueError): remaining_hours(budget, [])


def test_campaign_limit_counts_all_new_failures_and_reservations():
    prior = [{"run_id": "old", "status": "completed", "gpu_hours": 1.4, "reserved_hours": 2}]
    spec = {"budget_baseline": {"run_count": 1, "ledger_prefix_sha256": ledger_digest(prior), "gpu_hours": 1.4},
            "max_additional_gpu_hours": 2}
    entries = prior + [{"run_id": "failure", "status": "failed", "gpu_hours": .3, "reserved_hours": 1},
                       {"run_id": "running", "status": "running", "reserved_hours": .5}]
    assert campaign_remaining_hours(spec, entries) == pytest.approx(1.2)
    assert campaign_remaining_hours(spec, entries + [{"gpu_hours": 1.5, "reserved_hours": 2}]) == 0
    entries[0] = {**prior[0], "gpu_hours": 0}
    with pytest.raises(ValueError, match="baseline changed"):
        campaign_remaining_hours(spec, entries)


def test_run_deadline_includes_setup_and_cleanup_margin():
    assert remaining_run_seconds(100, .25, 120) == 878
    assert remaining_run_seconds(100, .25, 1000) == 0
