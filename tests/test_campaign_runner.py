from pathlib import Path
import subprocess

import pytest

from tool_calling_lab.campaign_runner import run_plan


def runs():
    return [dict(run_id=name, kind="eval", protocol="native", split="test", selection_seed=42,
                 seed=42, strategy="random", manifest="manifest with spaces.json", adapter=None,
                 prompt_profile="retry_explicit") for name in ("first", "second")]


SPEC = dict(model_config="model.json", max_hours_per_run=.25)


def test_verified_reuse_then_supervised_new_job(tmp_path, monkeypatch):
    (tmp_path / "runs" / "first").mkdir(parents=True)
    events = []

    def verify(directory, run, spec, spec_path):
        assert directory == tmp_path / "runs" / "first"
        assert spec is SPEC and spec_path == "campaign.json"
        events.append(("verify", run["run_id"]))

    def launch(command, check):
        assert check is True
        assert command[1:4] == ["-m", "tool_calling_lab.cli", "run"]
        assert command[command.index("--manifest") + 1] == "manifest with spaces.json"
        assert command[command.index("--prompt-profile") + 1] == "retry_explicit"
        assert command[command.index("--hours") + 1] == "0.25"
        events.append(("launch", command[command.index("--run-id") + 1]))

    monkeypatch.setattr("tool_calling_lab.campaign_runner.subprocess.run", launch)
    result = run_plan(runs(), SPEC, "campaign.json", tmp_path, verify)
    assert events == [("verify", "first"), ("launch", "second")]
    assert [row["action"] for row in result] == ["reuse", "run"]


@pytest.mark.parametrize("existing", [False, True])
def test_first_failed_job_or_reuse_aborts_remainder(tmp_path, monkeypatch, existing):
    calls = []
    if existing:
        (tmp_path / "runs" / "first").mkdir(parents=True)

    def fail(*args, **kwargs):
        calls.append(1)
        raise ValueError("changed evidence") if existing else subprocess.CalledProcessError(1, "worker")

    monkeypatch.setattr("tool_calling_lab.campaign_runner.subprocess.run", fail)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        run_plan(runs(), SPEC, Path("campaign.json"), tmp_path, fail)
    assert calls == [1]


def test_duplicate_plan_is_rejected_before_work(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        run_plan([runs()[0], runs()[0]], SPEC, "campaign.json", tmp_path, None)
