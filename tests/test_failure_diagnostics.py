import json

import pytest

from tool_calling_lab.diagnostics import failure_analysis
from tool_calling_lab.io import read_jsonl, sha256, write_json, write_jsonl


@pytest.fixture
def evidence(tmp_path):
    dataset, trajectory = tmp_path / "test.jsonl", tmp_path / "trajectories.jsonl"
    answers = [{"a": 1}, {"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 3},
               {"a": 9, "c": 3}, None]
    tasks = [{"id": str(i), "goal": {"required_calls": [], "terminal": {
        "type": "answer", "value": {"a": 1, "b": 2}}}} for i in range(len(answers))]
    trajectories = [{"task_id": str(i), "success": False, "failure": "wrong_answer", "calls": [],
                     "actions": [{"type": "answer", "value": value} if value is not None
                                 else {"type": "clarify", "field": "id"}]}
                    for i, value in enumerate(answers)]
    write_jsonl(dataset, tasks)
    write_jsonl(trajectory, trajectories)
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"files": {"test": {"path": str(dataset), "sha256": sha256(dataset)}}})
    record = {"run_id": "eval-test", "kind": "eval", "status": "completed", "split": "test",
              "manifest": str(manifest), "manifest_sha256": sha256(manifest), "limit_tasks": None}
    record_path = tmp_path / "run.json"
    write_json(record_path, record)
    write_json(tmp_path / "metrics.json", {"trajectories_sha256": sha256(trajectory),
                                         "tasks": 5, "successes": 0})
    return {**record, "record": str(record_path)}


def test_subtypes_overlap_and_references_do_not_copy_actions(evidence):
    before = json.dumps(evidence)
    result = failure_analysis([evidence])["runs"][0]
    assert result["tasks"] == result["failures"] == 5
    assert result["original_failure_counts"] == {"wrong_answer": 5}
    assert result["wrong_answer"] == {"denominator": 5, "subtype_counts": {
        "missing_fields": 2, "extra_fields": 2, "incorrect_values": 2, "terminal_type": 1}}
    assert len(result["examples"]) == 3
    assert all("actions" not in ex and "value" not in ex for ex in result["examples"])
    assert json.dumps(evidence) == before
    assert failure_analysis([{"kind": "train", "status": "completed"}])["runs"] == []


@pytest.mark.parametrize("filename,match", [("manifest.json", "Manifest checksum"),
                                            ("test.jsonl", "Dataset checksum"),
                                            ("trajectories.jsonl", "Trajectory checksum")])
def test_changed_evidence_is_rejected(evidence, tmp_path, filename, match):
    with (tmp_path / filename).open("a") as out:
        out.write("\n")
    with pytest.raises(ValueError, match=match):
        failure_analysis([evidence])


def test_duplicate_trajectory_ids_rejected_even_with_updated_checksum(evidence, tmp_path):
    path = tmp_path / "trajectories.jsonl"
    rows = read_jsonl(path)
    rows[-1] = rows[0]
    write_jsonl(path, rows)
    write_json(tmp_path / "metrics.json", {"trajectories_sha256": sha256(path),
                                         "tasks": 5, "successes": 0})
    with pytest.raises(ValueError, match="coverage"):
        failure_analysis([evidence])


def test_partial_run_uses_recorded_prefix_and_true_denominator(evidence, tmp_path):
    record_path = tmp_path / "run.json"
    record = json.loads(record_path.read_text())
    record["limit_tasks"] = 2
    write_json(record_path, record)
    path = tmp_path / "trajectories.jsonl"
    write_jsonl(path, read_jsonl(path)[:2])
    write_json(tmp_path / "metrics.json", {"trajectories_sha256": sha256(path),
                                         "tasks": 2, "successes": 0})
    run = failure_analysis([evidence])["runs"][0]
    assert run["tasks"] == run["wrong_answer"]["denominator"] == 2


def test_other_failures_and_successes_are_excluded_from_subtype_denominator(evidence, tmp_path):
    path = tmp_path / "trajectories.jsonl"
    rows = read_jsonl(path)
    rows[0].update(success=True, failure=None, actions=[{
        "type": "answer", "value": {"a": 1, "b": 2}}])
    rows[1].update(failure="invalid_format", actions=["unparseable"])
    write_jsonl(path, rows)
    write_json(tmp_path / "metrics.json", {"trajectories_sha256": sha256(path),
                                         "tasks": 5, "successes": 1})
    original_hash = sha256(path)
    run = failure_analysis([evidence])["runs"][0]
    assert run["tasks"] == 5 and run["failures"] == 4
    assert run["original_failure_counts"] == {"invalid_format": 1, "wrong_answer": 3}
    assert run["wrong_answer"]["denominator"] == 3
    assert sha256(path) == original_hash
