import json
import pytest
from tool_calling_lab.io import sha256, write_json, write_jsonl
from tool_calling_lab.evaluation import EVALUATOR_VERSION
from tool_calling_lab import worker


@pytest.mark.parametrize("defect", ["duplicate", "checksum"])
def test_reject_changed_or_duplicate_e0_diagnostics(tmp_path, monkeypatch, defect):
    p = tmp_path/"trajectories.jsonl"
    rows = [{"task_id": "a", "failure": "wrong_answer", "success": False},
            {"task_id": "b", "failure": None, "success": True}]
    if defect == "duplicate": rows.append(rows[0])
    write_jsonl(p, rows)
    write_json(tmp_path/"metrics.json", {"trajectories_sha256": sha256(p) if defect == "duplicate" else "wrong",
                                       "evaluator_version": EVALUATOR_VERSION})
    write_json(tmp_path/"run.json", {"kind": "eval", "status": "completed", "split": "dev", "adapter": None,
                                   "limit_tasks": None, "config_sha256": "c", "manifest_sha256": "m"})
    monkeypatch.setattr(worker, "load_split", lambda record,split: [{"id":"a"},{"id":"b"}])
    record = {"strategy":"error", "dev_errors":str(p), "pool_errors":None, "config_sha256":"c", "manifest_sha256":"m"}
    with pytest.raises(ValueError, match="coverage mismatch|incomplete or changed"):
        worker.prepare_bundles(record, {}, None)
