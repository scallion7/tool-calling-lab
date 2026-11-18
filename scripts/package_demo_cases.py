"""Refresh the single portable excerpt from indexed, verified original R4 runs."""
import hashlib
import json
from pathlib import Path

from tool_calling_lab.demo import SAVED_COMPARISONS, _execution_task_digest, saved_demo
from tool_calling_lab.io import read_jsonl, sha256

REPO = Path(__file__).resolve().parents[1]


def main():
    index = json.loads((REPO / "artifacts/manifests/runs.json").read_text())
    indexed = {row["run_id"]: row for row in index["runs"]}
    runs = {}
    for _, _, split, task_id in SAVED_COMPARISONS:
        for method in ("r3_random", "retry_random"):
            run_id = f"R4-{method}-train42-{split}"
            entry = indexed[run_id]
            directory = Path(entry["record"]).parent
            for item in entry["files"]:
                if sha256(directory / item["relative_path"]) != item["sha256"]:
                    raise ValueError(f"Changed indexed artifact in {run_id}")
            record = json.loads((directory / "run.json").read_text())
            saved_demo(directory.parent.parent, run_id, task_id)
            dataset = json.loads(Path(record["manifest"]).read_text())["files"][split]
            task = next(t for t in read_jsonl(dataset["path"]) if t["id"] == task_id)
            run = runs.setdefault(run_id, {
                "git_commit": record["git_commit"], "protocol": record["protocol"],
                "prompt_profile": record.get("prompt_profile", "standard"),
                "trajectory_sha256": record["output_sha256"]["trajectories.jsonl"],
                "dataset_sha256": dataset["sha256"], "cases": {},
            })
            lines = (directory / "trajectories.jsonl").read_bytes().splitlines(keepends=True)
            for number, line in enumerate(lines, 1):
                row = json.loads(line)
                if row["task_id"] == task_id:
                    run["cases"][task_id] = {"line_number": number, "line_sha256": hashlib.sha256(line).hexdigest(),
                                              "execution_task_sha256": _execution_task_digest(task), "trajectory": row}
                    break
            else:
                raise ValueError(f"Missing {task_id} in {run_id}")
    path = REPO / "src/tool_calling_lab/static/model_cases.json"
    path.write_text(json.dumps(runs, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
