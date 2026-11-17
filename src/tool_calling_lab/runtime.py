"""Single-GPU supervisor with cumulative accounting, including failed runs."""
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from .io import sha256, write_json


def remaining_hours(budget, entries):
    if budget["status"] != "confirmed_by_user":
        raise ValueError("Resource budget is not confirmed")
    consumed = sum(e.get("gpu_hours", e["reserved_hours"]) for e in entries)
    return max(0, budget["total_gpu_hours"] - consumed)


def supervise(args):
    if not math.isfinite(args.hours) or args.hours <= 0:
        raise ValueError("hours must be positive and finite")
    if args.limit_tasks is not None and args.limit_tasks <= 0:
        raise ValueError("limit-tasks must be positive")
    if args.kind != "eval" and args.protocol != "legacy":
        raise ValueError("Protocol variants are evaluation-only; training remains legacy")
    budget = json.loads(Path(args.budget).read_text())
    root = Path(budget["artifact_root"]).expanduser()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("run-id must contain only letters, digits, underscores and hyphens")
    with (root / "gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = root / "resource_usage.json"
        entries = json.loads(ledger.read_text()) if ledger.exists() else []
        available = remaining_hours(budget, entries)
        limit = min(args.hours, budget["max_run_hours"], available)
        if limit <= 0:
            raise ValueError("GPU budget exhausted or nonpositive duration")
        run_dir = root / "runs" / args.run_id
        if run_dir.exists():
            raise ValueError("Run already exists; inspect it instead of overwriting")
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        if dirty.strip():
            raise ValueError("Commit changes before a model run so source provenance is exact")
        gpu = subprocess.check_output(["nvidia-smi", "--id="+budget["gpu_uuid"],
                                       "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"], text=True)
        free, used = map(int, gpu.strip().split(","))
        if free < budget["minimum_free_mib"] or used >= 500:
            raise ValueError(f"GPU is occupied: free={free} used={used} MiB")
        run_dir.mkdir(parents=True, mode=0o700)
        record = {"run_id": args.run_id, "kind": args.kind, "status": "running", "reserved_hours": limit,
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "config": str(Path(args.config).resolve()), "config_sha256": sha256(args.config),
                  "budget_config_sha256": sha256(args.budget), "dependency_lock_sha256": sha256("uv.lock"),
                  "protocol_sha256": sha256(Path(__file__).with_name("protocol.py")),
                  "evaluator_sha256": sha256(Path(__file__).with_name("evaluation.py")),
                  "manifest": str(Path(args.manifest).resolve()), "manifest_sha256": sha256(args.manifest),
                  "strategy": args.strategy, "split": args.split, "seed": args.seed,
                  "adapter": args.adapter, "dev_errors": args.dev_errors, "pool_errors": args.pool_errors,
                  "artifact_root": str(root), "run_dir": str(run_dir), "gpu_uuid": budget["gpu_uuid"],
                  "limit_tasks": args.limit_tasks, "protocol": args.protocol, "started_unix": time.time()}
        if args.adapter:
            adapter = Path(args.adapter).expanduser()
            record["adapter_sha256"] = {name: sha256(adapter / name)
                                        for name in ("adapter_config.json", "adapter_model.safetensors")}
        entry = {"run_id": args.run_id, "record": str(run_dir/"run.json"),
                 "status": "running", "reserved_hours": limit}
        entries.append(entry)
        write_json(ledger, entries)
        write_json(run_dir / "run.json", record)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=budget["gpu_uuid"], HF_HOME=str(root / "hf"),
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
        child = None
        try:
            with (run_dir / "stdout.log").open("w") as log:
                child = subprocess.Popen([sys.executable, "-m", "tool_calling_lab.worker", str(run_dir / "run.json")],
                                         env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                print(f"run={args.run_id} pid={child.pid} limit_hours={limit} log={run_dir / 'stdout.log'}", flush=True)
                code = child.wait(timeout=limit*3600)
            record["status"] = "completed" if code == 0 else "failed"
            record["exit_code"] = code
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            record["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
            record["exception"] = type(exc).__name__
            raise
        finally:
            record["ended_unix"] = time.time()
            record["gpu_hours"] = (record["ended_unix"]-record["started_unix"])/3600
            entry.update(status=record["status"], gpu_hours=record["gpu_hours"])
            write_json(run_dir / "run.json", record)
            write_json(ledger, entries)
        print(json.dumps({"run_id": args.run_id, "status": record["status"], "gpu_hours": record["gpu_hours"]}))
        if record["exit_code"]:
            raise SystemExit(record["exit_code"])
