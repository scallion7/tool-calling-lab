"""Small summaries and artifact references, never copies of full run records."""
import json
from pathlib import Path

from .io import sha256, write_json
from .analysis import aggregate, protocol_comparison
from .diagnostics import failure_analysis
from .research_analysis import research_comparison
from .remediation_analysis import remediation_comparison
from .retry_analysis import retry_comparison
from .prompt_analysis import prompt_comparison
from .external import external_comparison
from .reliability_campaign import comparison as reliability_comparison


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
               "protocol": record.get("protocol", "legacy"),
               "selection_seed": record.get("selection_seed", 42),
               "record": str(record_path)}
        if record.get("resume_from"):
            row["resumed_from"] = record["resume_from"]["run_id"]
        if "prompt_profile" in record:
            row["prompt_profile"] = record["prompt_profile"]
        metrics_path = run_dir/"metrics.json"
        if metrics_path.is_file() and record["status"] == "completed":
            metrics = json.loads(metrics_path.read_text())
            # Only comparison-relevant numbers; complete diagnostics remain at source.
            row["summary"] = {k: metrics[k] for k in ["tasks", "successes", "task_success_rate", "mean_latency_seconds",
                "actual_input_tokens", "actual_loss_tokens", "optimizer_steps", "training_tokens_per_second",
                "peak_allocated_mib", "save_reload_verified", "max_observed_length",
                "total_input_tokens", "total_generated_tokens", "format_valid_rate", "controlled_recovery",
                "matches", "match_rate", "metric", "metric_version"] if k in metrics}
        rows.append(row)
        manifests.append({"run_id": record["run_id"], "record": str(record_path),
                          "files": [{"relative_path": str(p.relative_to(run_dir)), "sha256": sha256(p), "bytes": p.stat().st_size}
                                    for p in sorted(run_dir.rglob("*")) if p.is_file()]})
    used=sum(e.get("gpu_hours", e["reserved_hours"]) for e in entries)
    result = {"evidence_level": "exploratory_simulation_only", "runs": rows,
              "total_gpu_hours": sum(e.get("gpu_hours", e["reserved_hours"]) for e in entries),
              "resource_ledger": str(ledger),
              "remaining_gpu_hours": max(0,json.loads(Path("configs/budget.json").read_text())["total_gpu_hours"]-used),
              "aggregate": aggregate(rows),
              "protocol_comparison": protocol_comparison(rows),
              "research_comparison": research_comparison(rows),
              "remediation_comparison": remediation_comparison(rows),
              "retry_comparison": retry_comparison(rows),
              "prompt_comparison": prompt_comparison(rows),
              "external_comparison": external_comparison(rows),
              "reliability_comparison": reliability_comparison(rows),
              "failure_analysis": failure_analysis(rows),
              "limitations": ["任务来自确定性合成数据，结论限于模拟工具环境", "历史未见工具仅两个同类查表工具；R2增加三类未见工具，但每类样本仍有限",
                              "历史活动仅一个固定选样种子；R2分别改变选样与训练种子，未做完整交叉矩阵",
                              "P1集合仍为已有工具且六道 count_even 答案均为3，不支持一般计数推理能力结论",
                              "两代旧测试已用于开发；R2在另行冻结的新任务上进行预定比较", "首轮至R5训练未使用优化步断点；辅助指标覆盖范围随历史评测版本变化",
                              "原生基线仅工具调用协议原生，终止答案仍用项目JSON；不同协议输入长度不同，推理token单列",
                              "native每轮仅允许一个调用；native_multi允许多个但沿用相同总动作预算；终止仍为JSON",
                              "原始 mean_loss 是动作样本均值，不是全局逐 token 交叉熵；CPU 选样/生成时间未独立计时"]}
    write_json(report_path, result)
    write_json(manifest_path, {"root": str(root), "runs": manifests})
    return result
