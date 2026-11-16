from copy import deepcopy
import pytest
from tool_calling_lab.data import generate, validate, build_dataset
from tool_calling_lab.io import read_jsonl


def test_all_references_and_splits():
    splits = generate()
    result = validate(splits)
    assert result["split_counts"] == {"train": 432, "dev": 72, "test": 72, "unseen_test": 96}
    assert result["reference_validation"]["successes"] == 672
    assert generate() == splits


def test_leakage_detected():
    splits = generate()
    row = deepcopy(splits["train"][0]); row["id"] = "leak"; row["split"] = "dev"
    splits["dev"].append(row)
    with pytest.raises(AssertionError, match="group leakage"):
        validate(splits)


def test_artifact_and_manifest(tmp_path):
    first = build_dataset(tmp_path, tmp_path / "manifest.json")
    second = build_dataset(tmp_path, tmp_path / "manifest.json")
    assert first == second
    assert len(read_jsonl(first["files"]["dev"]["path"])) == 72
