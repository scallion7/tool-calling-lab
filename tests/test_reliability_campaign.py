import json
from pathlib import Path

import pytest

from tool_calling_lab.reliability_campaign import ARMS, SEEDS, SPEC, assess, comparison, plan, select_mixture


def test_predeclared_matrix(tmp_path):
    jobs = plan(json.loads(SPEC.read_text()), tmp_path)
    assert len({job["run_id"] for job in jobs}) == 30
    assert [job["kind"] for job in jobs] == ["train"] * 6 + ["eval"] * 24
    for split in ("test", "recovery_test"):
        subset = [job for job in jobs if job["split"] == split]
        assert len(subset) == 12
        assert all(Path(job["adapter"]).parent.name.endswith(f"train{job['seed']}") for job in subset)
    assert comparison([])["assessment"] == "incomplete"


def test_whole_tasks_share_two_components():
    def bundle(name, category):
        return dict(
            id=name, input_tokens=10, loss_tokens=2, group=category, family=category, stratum=category
        )

    normal = [bundle(str(i), ("fields", "other", "arithmetic")[i % 3]) for i in range(60)]
    fault = [bundle(f"f{i}", "retry") for i in range(10)]
    tokens = dict(normal=100, fault=50, additional=50)
    reports = [select_mixture(normal, fault, arm, tokens, 42, 0.01)[1] for arm in ARMS]
    for part in ("normal", "fault"):
        assert reports[0]["sources"][part] == reports[1]["sources"][part]
    for report in reports:
        assert (report["actual_input_tokens"], report["loss_tokens"], report["tasks"]) == (200, 40, 20)
    assert set(reports[1]["sources"]["additional"]["strata"]) <= {"arithmetic", "fields"}


@pytest.mark.parametrize(
    ("focused", "reference", "expected"),
    [(True, True, "supported"), (False, False, "not_supported"), (True, False, "not_supported")],
)
def test_primary_and_all_fault_guardrail(focused, reference, expected):
    def group(success):
        return [dict(task_id=str(i), group=str(i // 2), success=success) for i in range(4)]

    scores = {}
    for seed in SEEDS:
        for method, success in (("mix_focused", focused), ("mix_random", False), ("r3_random", False)):
            scores[method, seed, "test"] = group(success)
        scores["mix_focused", seed, "recovery_test"] = group(reference)
        scores["r4_retry", seed, "recovery_test"] = group(True)
    contrasts, assessment = assess(scores, 0.05)
    assert assessment == expected
    assert contrasts["primary"]["tasks"] == 4
