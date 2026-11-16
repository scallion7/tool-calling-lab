"""Small summaries and artifact references, never copies of full run records."""
import json
from pathlib import Path

from .io import sha256, write_json


def collect(root, report_path="reports/experiments.json", manifest_path="artifacts/manifests/runs.json"):
    root = Path(root).expanduser()
    ledger = root/"resource_usage.json"
    entries = json.loads(ledger.read_text()) if ledger.exists() else []
    rows, manifests = [], []
    for entry in entries:
        record_path = Path(entry["record"])
        record = json.loads(record_path.read_text())
        run_dir = record_path.parent
        row = {"run_id": record["run_id"], "status": record["status"], "kind": record["kind"],
               "git_commit": record["git_commit"], "seed": record["seed"],
               "strategy": record["strategy"], "split": record["split"], "gpu_hours": record.get("gpu_hours"),
               "record": str(record_path)}
        metrics_path = run_dir/"metrics.json"
        if metrics_path.is_file() and record["status"] == "completed":
            metrics = json.loads(metrics_path.read_text())
            # Only comparison-relevant numbers; complete diagnostics remain at source.
            row["summary"] = {k: metrics[k] for k in ["tasks", "successes", "task_success_rate", "mean_latency_seconds",
                "actual_input_tokens", "actual_loss_tokens", "optimizer_steps", "training_tokens_per_second",
                "peak_allocated_mib", "save_reload_verified", "max_observed_length"] if k in metrics}
        rows.append(row)
        manifests.append({"run_id": record["run_id"], "record": str(record_path),
                          "files": [{"relative_path": str(p.relative_to(run_dir)), "sha256": sha256(p), "bytes": p.stat().st_size}
                                    for p in sorted(run_dir.rglob("*")) if p.is_file()]})
    result = {"evidence_level": "exploratory_automatic_data_single_seed", "runs": rows,
              "total_gpu_hours": sum(e.get("gpu_hours", e["reserved_hours"]) for e in entries),
              "resource_ledger": str(ledger),
              "limitations": ["非人工核验数据", "单训练种子", "开发集用于选样和分析", "未做正式冻结测试比较"]}
    write_json(report_path, result)
    write_json(manifest_path, {"root": str(root), "runs": manifests})
    return result
