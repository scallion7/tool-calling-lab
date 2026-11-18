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


def test_continuation_rejoins_train_and_both_eval_splits(tmp_path, monkeypatch):
    from tool_calling_lab.io import sha256, write_json
    from tool_calling_lab.reliability_attempts import resolve_attempts, ledger_attempts

    spec = json.loads(SPEC.read_text())
    jobs = plan(spec, tmp_path)
    original = jobs[0]["run_id"]
    source = tmp_path / "runs" / original
    source.mkdir(parents=True)
    checkpoint = source / "checkpoint.pt"
    checkpoint.write_bytes(b"optimizer-boundary")
    records = []

    def attempt(name, parent=None, status="paused", seed=42):
        directory = tmp_path / "runs" / name
        record = dict(
            kind="train",
            status=status,
            run_id=name,
            seed=seed,
            output_sha256={"checkpoint.pt": sha256(checkpoint)},
        )
        if parent:
            path = tmp_path / "runs" / parent / "checkpoint.pt"
            record["resume_from"] = dict(run_id=parent, path=str(path), sha256=sha256(path))
        write_json(directory / "run.json", record)
        records.append(dict(run_id=name, record=str(directory / "run.json"), status=status))

    attempt(original)
    attempt("continuation", original, status="completed")
    entries = list(ledger_attempts(records))
    resolved, ancestors = resolve_attempts(jobs, entries, tmp_path)
    assert ancestors == {original} and resolved[0]["run_id"] == "continuation"
    assert [j["split"] for j in resolved if j["adapter"] == str(tmp_path / "runs/continuation/adapter")] == [
        "test",
        "recovery_test",
    ]
    assert len(resolved) == 30 and {j["run_id"] for j in resolved[1:]} == {j["run_id"] for j in jobs[1:]}
    monkeypatch.setattr("tool_calling_lab.reliability_campaign.check_inputs", lambda *_: None)

    def record(row, job, spec):
        assert row["run_id"] == job["run_id"] == "continuation"
        raise LookupError("resumed run consumed")

    monkeypatch.setattr("tool_calling_lab.reliability_campaign._record", record)
    with pytest.raises(LookupError, match="resumed run consumed"):
        comparison(entries)
    attempt("second-branch", original)
    with pytest.raises(ValueError, match="sole latest"):
        resolve_attempts(jobs, ledger_attempts(records), tmp_path)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recorded parent"):
        resolve_attempts(jobs, entries, tmp_path)
