"""Runtime boundaries for prompt-only evaluations; no real GPU processes."""
import argparse
import json
from pathlib import Path

import pytest

from tool_calling_lab.io import write_json
from tool_calling_lab.runtime import supervise


def arguments(tmp_path, **changes):
    budget = tmp_path / "budget.json"
    write_json(budget, {"status": "confirmed_by_user", "total_gpu_hours": 12,
                       "max_run_hours": 2, "external_cost_limit": 0,
                       "gpu_uuid": "GPU-test", "minimum_free_mib": 18000,
                       "artifact_root": str(tmp_path / "artifacts")})
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": {}})
    values = dict(hours=.25, limit_tasks=None, kind="eval", protocol="native",
                  prompt_profile="retry_explicit", budget=str(budget), campaign=None,
                  run_id="R5-test", adapter=None, config="configs/model.json",
                  manifest=str(manifest), strategy="random", split="dev", seed=42,
                  dev_errors=None, pool_errors=None, selection_seed=42)
    values.update(changes)
    return argparse.Namespace(**values)


@pytest.mark.parametrize("kind", ["train", "witness", "probe"])
def test_nonstandard_prompt_cannot_silently_change_training_or_probe(tmp_path, kind):
    with pytest.raises(ValueError, match="Prompt profiles are evaluation-only"):
        supervise(arguments(tmp_path, kind=kind, protocol="legacy"))
    assert not (tmp_path / "artifacts").exists()


def test_local_uncommitted_development_cannot_start_or_reserve_gpu(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    root = Path(json.loads(Path(args.budget).read_text())["artifact_root"])
    entries = [{"run_id": "old", "status": "completed", "gpu_hours": 3.5, "reserved_hours": 2}]
    write_json(root / "resource_usage.json", entries)
    before = (root / "resource_usage.json").read_bytes()

    def dirty_only(command, **kwargs):
        assert command == ["git", "status", "--porcelain"]
        return " M src/tool_calling_lab/protocol.py\n"

    monkeypatch.setattr("tool_calling_lab.runtime.subprocess.check_output", dirty_only)
    with pytest.raises(ValueError, match="Commit changes before a model run"):
        supervise(args)
    assert not (root / "runs").exists()
    assert (root / "resource_usage.json").read_bytes() == before


@pytest.mark.parametrize("change", [{"limit_tasks": 1}, {"split": "dev"}, {"protocol": "native_multi"}])
def test_external_runs_cannot_silently_reduce_the_fixed_subset(tmp_path, change):
    values = dict(kind="external_eval", prompt_profile="standard", protocol="native", split="test")
    values.update(change)
    with pytest.raises(ValueError, match="complete test subset"):
        supervise(arguments(tmp_path, **values))
    assert not (tmp_path / "artifacts").exists()


def test_prompt_metadata_reaches_worker_record_and_budget_settlement(tmp_path, monkeypatch):
    from tool_calling_lab.protocol import prompt_profile_metadata

    args = arguments(tmp_path)

    def inspect(command, **kwargs):
        if command == ["git", "status", "--porcelain"]:
            return ""
        if command == ["git", "rev-parse", "HEAD"]:
            return "test-source-commit\n"
        assert command[0] == "nvidia-smi" and "--id=GPU-test" in command
        return "24000, 15\n"

    class Child:
        pid = 123

        def __init__(self, command, **kwargs):
            record = json.loads(Path(command[-1]).read_text())
            assert all(record[key] == value for key, value in prompt_profile_metadata("retry_explicit").items())
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"

        def wait(self, timeout):
            assert 0 < timeout <= 900
            return 0

    monkeypatch.setattr("tool_calling_lab.runtime.subprocess.check_output", inspect)
    monkeypatch.setattr("tool_calling_lab.runtime.subprocess.Popen", Child)
    supervise(args)
    root = tmp_path / "artifacts"
    record = json.loads((root / "runs" / args.run_id / "run.json").read_text())
    ledger = json.loads((root / "resource_usage.json").read_text())
    assert record["status"] == ledger[0]["status"] == "completed"
    assert record["prompt_profile"] == "retry_explicit"
    assert ledger[0]["gpu_hours"] == record["gpu_hours"]
