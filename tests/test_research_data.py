import json
import re
from pathlib import Path

import pytest

from tool_calling_lab.data import reference_actions
from tool_calling_lab.evaluation import evaluate
from tool_calling_lab.io import sha256
from tool_calling_lab.research_data import (
    build_research_dataset, generate_research_dataset, review_task, validate_research_dataset,
)


def test_research_reference_execution_separation_and_target_diversity():
    splits = generate_research_dataset()
    result = validate_research_dataset(splits)
    assert result["split_counts"] == {"dev": 24, "test": 48, "unseen_test": 24}
    assert result["group_counts"] == {"dev": 6, "test": 8, "unseen_test": 6}
    assert result["reference_validation"]["successes"] == 96
    assert all(item["distinct_target_field_values"] >= 2 for item in result["answer_diversity"].values())
    assert generate_research_dataset() == splits


def test_dependency_requires_a_real_observation_turn():
    task = next(t for t in generate_research_dataset()["test"] if t["goal"].get("require_observation_between_calls"))
    actions = reference_actions(task)
    assert evaluate(task, actions, action_turns=[0, 1, 2])["success"]
    assert not evaluate(task, actions, action_turns=[0, 0, 1])["success"]
    assert not evaluate(task, actions)["success"]


def test_reference_values_match_independent_business_arithmetic():
    for task in generate_research_dataset()["test"]:
        value = task["goal"]["terminal"]["value"]
        if task["family"] == "store_open_minutes":
            hours = next(iter(task["state"]["hours"].values()))
            assert value == {"minutes": (int(hours["close"][:2]) - int(hours["open"][:2])) * 60}
        elif task["family"] == "opened_return_policy":
            policy = next(iter(task["state"]["policies"].values()))
            match = re.search(r"已持有 (\d+) 天，(已拆封|未拆封)", task["user"])
            assert match
            eligible = int(match.group(1)) <= policy["days"] and (match.group(2) == "未拆封" or policy["opened_allowed"])
            assert value == {"eligible": eligible, "window_days": policy["days"]}
    # Conversion reference constants are independent of tool implementations.
    examples = [t["goal"]["terminal"]["value"]["value"] for t in generate_research_dataset()["unseen_test"]
                if t["group"] == "convert:length_cm_to_m"]
    assert sorted(examples) == [1, 2.5, 3.75, 12]


def test_quality_checks_reject_constant_target_even_if_reference_execution_passes():
    splits = generate_research_dataset()
    for task in splits["unseen_test"]:
        if task["group"] == "convert:length_cm_to_m":
            task["quality_checks"]["variable_answer_field"] = "unit"
    with pytest.raises(AssertionError, match="constant target"):
        validate_research_dataset(splits)


def test_freeze_checks_without_review_queue(tmp_path):
    manifest_path = tmp_path / "data/manifests/research.json"
    manifest = build_research_dataset(tmp_path / "artifacts", manifest_path)
    assert manifest["validation_method"] == "automated"
    assert not (tmp_path / "data/review_queue.json").exists()
    task_id = generate_research_dataset()["test"][0]["id"]
    assert review_task(manifest_path, task_id)["validation_method"] == "automated"
    before = {str(p): sha256(p) for p in [manifest_path, *[Path(x["path"]) for x in manifest["files"].values()]]}
    assert build_research_dataset(tmp_path / "artifacts", manifest_path) == manifest
    assert before == {p: sha256(p) for p in before}
    path = Path(manifest["files"]["test"]["path"])
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="frozen dataset"):
        build_research_dataset(tmp_path / "artifacts", manifest_path)
    with pytest.raises(ValueError, match="checksum"):
        review_task(manifest_path, task_id)


def test_manifest_and_review_lookup_fail_closed(tmp_path):
    manifest_path = tmp_path / "data/manifests/research.json"
    manifest = build_research_dataset(tmp_path / "artifacts", manifest_path)
    with pytest.raises(ValueError, match="Expected one task"):
        review_task(manifest, "missing")
    manifest["seed"] = -1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen manifest"):
        build_research_dataset(tmp_path / "artifacts", manifest_path)


def test_unrelated_legacy_queue_is_ignored(tmp_path):
    manifest_path = tmp_path / "data/manifests/research.json"
    queue = tmp_path / "data/review_queue.json"
    queue.parent.mkdir(parents=True)
    queue.write_text("unrelated file")
    build_research_dataset(tmp_path / "artifacts", manifest_path)
    assert queue.read_text() == "unrelated file"


def test_reformatted_frozen_data_is_not_silently_accepted(tmp_path):
    manifest_path = tmp_path / "data/manifests/research.json"
    manifest = build_research_dataset(tmp_path / "artifacts", manifest_path)
    path = Path(manifest["files"]["test"]["path"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="frozen dataset"):
        build_research_dataset(tmp_path / "artifacts", manifest_path)


def test_archived_manifest_reproduces_original_bytes_without_a_queue(tmp_path):
    manifest_path = tmp_path / "manifests/research.json"
    archived = json.loads(Path("data/manifests/research.json").read_text())
    for split, item in archived["files"].items():
        item["path"] = str(tmp_path / "data" / archived["version"] / (split + ".jsonl"))
    manifest_path.parent.mkdir()
    frozen_bytes = (json.dumps(archived, ensure_ascii=False, indent=2) + "\n").encode()
    manifest_path.write_bytes(frozen_bytes)
    result = build_research_dataset(tmp_path, manifest_path)
    assert result == archived
    assert manifest_path.read_bytes() == frozen_bytes
    assert all(sha256(item["path"]) == item["sha256"] for item in result["files"].values())
    assert not (tmp_path / "review_queue.json").exists()

    Path(result["files"]["dev"]["path"]).unlink()
    archived["seed"] += 1
    manifest_path.write_text(json.dumps(archived, ensure_ascii=False, indent=2) + "\n")
    with pytest.raises(ValueError, match="frozen manifest"):
        build_research_dataset(tmp_path, manifest_path)
    assert not Path(result["files"]["dev"]["path"]).exists()
