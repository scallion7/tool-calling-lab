from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab import prompt_campaign as campaign
from tool_calling_lab.io import sha256, write_json
from tool_calling_lab.runtime import campaign_remaining_hours, ledger_digest


def spec():
    return json.loads(Path("configs/prompt_campaign.json").read_text())


def test_matrix_pairs_prompts_within_protocol_and_model_without_new_training():
    runs, models = campaign.planned_runs(spec(), Path("/artifacts"))
    assert len(runs) == len({r["run_id"] for r in runs}) == 48
    assert all(r["kind"] == "eval" for r in runs)
    assert len(models) == 6
    assert [r["split"] for r in runs] == [split for split in campaign.SPLITS for _ in range(16)]
    for split in campaign.SPLITS:
        selected = [r for r in runs if r["split"] == split]
        for model in [None, *[m["adapter"] for m in models]]:
            paired = [r for r in selected if r["adapter"] == model]
            protocols = ("legacy", "native") if model is None else ("legacy",)
            assert {(r["protocol"], r["prompt_profile"]) for r in paired} == {
                (protocol, profile) for protocol in protocols for profile in campaign.PROFILES}
    assert all("R3-random_added" in m["adapter"] if m["method"] == "r3_random"
               else "R4-retry_random" in m["adapter"] for m in models)


@pytest.mark.parametrize("key,value", [("profiles", ["standard"]), ("base_protocols", ["native"]),
    ("planned_new_training_runs", 6), ("training_seeds", [42]),
    ("primary_comparison", {"metric": "recovery_given_exposure"}), ("decoding", {"max_actions": 5})])
def test_matrix_rejects_posthoc_design_changes(key, value):
    changed = spec()
    changed[key] = value
    with pytest.raises(ValueError):
        campaign.planned_runs(changed, Path("/artifacts"))


def test_campaign_budget_uses_existing_ledger_and_charges_failed_runs():
    entries = [dict(run_id="old", status="completed", gpu_hours=3.5, reserved_hours=1)]
    config = deepcopy(spec())
    config["budget_baseline"] = dict(run_count=1, gpu_hours=3.5, ledger_prefix_sha256=ledger_digest(entries))
    assert campaign_remaining_hours(config, entries) == 1.5
    entries.append(dict(run_id="failed", status="failed", gpu_hours=.2, reserved_hours=.25))
    assert campaign_remaining_hours(config, entries) == pytest.approx(1.3)
    entries[0]["gpu_hours"] = 0
    with pytest.raises(ValueError, match="baseline changed"):
        campaign_remaining_hours(config, entries)


def test_reuse_record_binds_profile_dependencies_budget_and_sources(tmp_path):
    from tool_calling_lab.protocol import prompt_profile_metadata
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": {}})
    config = spec()
    config["evaluation_manifest"] = str(manifest)
    path = tmp_path / "campaign.json"
    write_json(path, config)
    runs, _ = campaign.planned_runs(config, tmp_path)
    expected = campaign.expected_record(runs[1], config, path)
    assert expected["dependency_lock_sha256"] == sha256("uv.lock")
    assert expected["budget_config_sha256"] == sha256("configs/budget.json")
    assert expected["execution_source_sha256"]
    assert all(expected[key] == value for key, value in prompt_profile_metadata("retry_explicit").items())


def test_existing_failed_run_cannot_be_silently_reused(tmp_path, monkeypatch):
    run = {"run_id": "R5-base-native-retry_explicit-test"}
    monkeypatch.setattr(campaign, "expected_record", lambda *args: run)
    write_json(tmp_path / "run.json", {**run, "status": "failed"})
    with pytest.raises(ValueError, match="failed or inputs differ"):
        campaign.verify_completed(tmp_path, run, {})
