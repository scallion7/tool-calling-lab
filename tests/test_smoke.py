import sys

from tool_calling_lab.smoke import run_smoke


def test_portable_smoke_is_reference_only_and_needs_no_server_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    result = run_smoke()
    assert result["status"] == "passed"
    assert result["checks_passed"] == 27
    assert not result["model_inference"] and not result["gpu_used"]
    assert result["evidence_type"] == "reference_execution"
    assert set(tmp_path.iterdir()) == before
