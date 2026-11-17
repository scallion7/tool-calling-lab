from copy import deepcopy
import json
from pathlib import Path

import pytest

from tool_calling_lab import retry_campaign as campaign
from tool_calling_lab.io import sha256, write_json
from tool_calling_lab.runtime import campaign_remaining_hours


def spec():
    return json.loads(Path("configs/retry_campaign.json").read_text())


def test_matrix_keeps_independent_test_order_and_reuses_only_declared_controls():
    runs, models = campaign.planned_runs(spec(), Path("/artifacts"))
    assert len(runs) == len({r["run_id"] for r in runs}) == 39
    trains = [r for r in runs if r["kind"] == "train"]
    assert len(trains) == 6 and len(models) == 9
    assert {(r["strategy"], r["seed"]) for r in trains} == {
        (strategy, seed) for strategy in ("clean_random", "retry_random") for seed in (42, 43, 44)}
    for model in models:
        rows = [r for r in runs if r["adapter"] == model["adapter"]]
        assert len(rows) == 3 and {r["split"] for r in rows} == {"dev", "test", "recovery_test"}
        assert all(r["protocol"] == "legacy" for r in rows)
        if model["method"] == "r3_random":
            assert model["adapter"] == f"/artifacts/runs/R3-random_added-train{model['seed']}/adapter"
    first_test = next(i for i, r in enumerate(runs) if r["split"] != "dev")
    assert sum(r["kind"] == "train" for r in runs[:first_test]) == 6
    assert all(r["split"] != "dev" for r in runs[first_test:])


@pytest.mark.parametrize("key,value", [("selection_seed", 43), ("planned_new_runs", 40),
                                      ("methods", ["clean_random", "retry_random"]),
                                      ("splits", ["dev", "test"])])
def test_matrix_mutations_fail_closed(key, value):
    changed = spec()
    changed[key] = value
    with pytest.raises(ValueError):
        campaign.planned_runs(changed, Path("/artifacts"))


def test_frozen_ledger_prefix_is_not_a_fresh_project_budget():
    from tool_calling_lab.runtime import ledger_digest
    entries = [{"run_id": "previous", "status": "completed", "gpu_hours": 3, "reserved_hours": 2}]
    config = deepcopy(spec())
    config["budget_baseline"] = {"run_count": 1, "gpu_hours": 3, "ledger_prefix_sha256": ledger_digest(entries)}
    assert campaign_remaining_hours(config, entries) == 2
    entries.append({"run_id": "failed", "status": "failed", "gpu_hours": .3, "reserved_hours": 1})
    assert campaign_remaining_hours(config, entries) == pytest.approx(1.7)
    entries[0]["gpu_hours"] = 0
    with pytest.raises(ValueError, match="baseline changed"):
        campaign_remaining_hours(config, entries)


def test_completed_training_requires_matching_evidence_and_no_overwrite(tmp_path, monkeypatch):
    run = {"run_id": "R4-clean_random-train42", "kind": "train"}
    expected = {**run, "execution_source_sha256": {"worker.py": "frozen"}}
    monkeypatch.setattr(campaign, "expected_record", lambda *args: expected)
    write_json(tmp_path / "metrics.json", {"save_reload_verified": True})
    record = {**expected, "status": "completed", "output_sha256": {"metrics.json": sha256(tmp_path / "metrics.json")}}
    write_json(tmp_path / "run.json", record)
    campaign.verify_completed(tmp_path, run, {})
    for key, value in (("status", "failed"), ("execution_source_sha256", {}), ("output_sha256", {})):
        bad = {**record, key: value}
        write_json(tmp_path / "run.json", bad)
        with pytest.raises(ValueError):
            campaign.verify_completed(tmp_path, run, {})
    write_json(tmp_path / "run.json", record)
    write_json(tmp_path / "metrics.json", {"save_reload_verified": False})
    with pytest.raises(ValueError, match="output changed"):
        campaign.verify_completed(tmp_path, run, {})


def test_reuse_expected_record_includes_dependency_and_budget_hashes(tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": {}})
    config = spec()
    config["evaluation_manifest"] = str(manifest)
    path = tmp_path / "campaign.json"
    write_json(path, config)
    runs, _ = campaign.planned_runs(config, tmp_path)
    expected = campaign.expected_record(runs[0], config, path)
    assert expected["dependency_lock_sha256"] == sha256("uv.lock")
    assert expected["budget_config_sha256"] == sha256("configs/budget.json")
