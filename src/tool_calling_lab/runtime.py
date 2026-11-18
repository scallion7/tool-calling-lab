"""Single-GPU supervisor with cumulative accounting, including failed runs."""
import fcntl
import hashlib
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


def ledger_digest(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def campaign_remaining_hours(spec, entries):
    baseline = spec["budget_baseline"]
    count = baseline["run_count"]
    allowance = spec["max_additional_gpu_hours"]
    if type(count) is not int or count < 0 or count > len(entries):
        raise ValueError("Invalid campaign ledger baseline")
    if not math.isfinite(allowance) or allowance <= 0:
        raise ValueError("Campaign allowance must be positive and finite")
    prefix = entries[:count]
    if ledger_digest(prefix) != baseline["ledger_prefix_sha256"]:
        raise ValueError("Campaign ledger baseline changed")
    used_before = sum(e.get("gpu_hours", e["reserved_hours"]) for e in prefix)
    if not math.isclose(used_before, baseline["gpu_hours"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Campaign baseline accounting mismatch")
    consumed = sum(e.get("gpu_hours", e["reserved_hours"]) for e in entries)
    return max(0, used_before + allowance - consumed)


def execution_source_hashes():
    directory = Path(__file__).parent
    names = ("worker.py", "protocol.py", "evaluation.py", "sandbox.py", "unseen_tools.py",
             "expanded_tools.py", "selection.py", "data.py", "remediation_selection.py", "recovery.py",
             "retry_selection.py", "retry_campaign.py", "prompt_campaign.py", "campaign_runner.py",
             "runtime.py", "external.py", "external_worker.py", "demo.py",
             "training_checkpoint.py", "reliability_campaign.py", "reliability_attempts.py")
    return {name: sha256(directory / name) for name in names if (directory / name).exists()}


def remaining_run_seconds(started_unix, limit_hours, now):
    # Loading/setup is billed from started_unix too; leave time for termination
    # and final evidence/accounting writes instead of granting a second clock.
    return max(0, started_unix + limit_hours * 3600 - now - 2)


def supervise(args):
    from .protocol import prompt_profile_metadata
    profile = prompt_profile_metadata(getattr(args, "prompt_profile", "standard"))
    if not math.isfinite(args.hours) or args.hours <= 0:
        raise ValueError("hours must be positive and finite")
    if args.limit_tasks is not None and args.limit_tasks <= 0:
        raise ValueError("limit-tasks must be positive")
    if args.kind not in {"eval", "external_eval"} and args.protocol != "legacy":
        raise ValueError("Protocol variants are evaluation-only; training remains legacy")
    if args.kind != "eval" and profile["prompt_profile"] != "standard":
        raise ValueError("Prompt profiles are evaluation-only; training remains standard")
    if args.kind == "external_eval" and (args.protocol not in {"legacy", "native"}
                                         or args.split != "test" or args.limit_tasks is not None):
        raise ValueError("External evaluations require the complete test subset and legacy/native protocol")
    budget = json.loads(Path(args.budget).read_text())
    campaign_path = getattr(args, "campaign", None)
    campaign = json.loads(Path(campaign_path).read_text()) if campaign_path else None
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
        if campaign:
            limit = min(limit, campaign_remaining_hours(campaign, entries), campaign["max_hours_per_run"])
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
        adapter_hashes = None
        if args.adapter:
            adapter = Path(args.adapter).expanduser()
            adapter_hashes = {name: sha256(adapter / name)
                              for name in ("adapter_config.json", "adapter_model.safetensors")}
        checkpoint_args = {}
        for key in ("checkpoint_every","stop_after_steps"):
            value = getattr(args,key,None)
            if value is not None:
                if type(value) is not int or value < 1 or args.kind != "train":
                    raise ValueError("Checkpoint options require training and positive step counts")
                checkpoint_args[key] = value
        parent_id = getattr(args,"resume_from",None)
        if parent_id:
            if args.kind != "train" or not re.fullmatch(r"[A-Za-z0-9_-]+",parent_id):
                raise ValueError("Resume requires a previous training run ID")
            parent = root / "runs" / parent_id
            source = json.loads((parent/"run.json").read_text())
            if source["run_id"] != parent_id or source["kind"] != "train" or source["status"] not in {"paused","interrupted","timeout","failed"}:
                raise ValueError("Resume requires an unfinished training attempt")
            checkpoint = parent/"checkpoint.pt"
            digest = sha256(checkpoint)
            recorded_digest = source.get("output_sha256", {}).get("checkpoint.pt")
            if (source["status"] == "paused" or recorded_digest is not None) and digest != recorded_digest:
                raise ValueError("Parent checkpoint differs from the original attempt")
            if source.get("checkpoint_every") and "checkpoint_every" not in checkpoint_args:
                checkpoint_args["checkpoint_every"] = source["checkpoint_every"]
            checkpoint_args["resume_from"] = {"run_id": parent_id, "path": str(checkpoint), "sha256": digest}
        record = {"run_id": args.run_id, "kind": args.kind, "status": "running", "reserved_hours": limit,
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "config": str(Path(args.config).resolve()), "config_sha256": sha256(args.config),
                  "budget_config_sha256": sha256(args.budget), "dependency_lock_sha256": sha256("uv.lock"),
                  "protocol_sha256": sha256(Path(__file__).with_name("protocol.py")),
                  "evaluator_sha256": sha256(Path(__file__).with_name("evaluation.py")),
                  "execution_source_sha256": execution_source_hashes(),
                  "manifest": str(Path(args.manifest).resolve()), "manifest_sha256": sha256(args.manifest),
                  "strategy": args.strategy, "split": args.split, "seed": args.seed,
                  "adapter": args.adapter, "dev_errors": args.dev_errors, "pool_errors": args.pool_errors,
                  "artifact_root": str(root), "run_dir": str(run_dir), "gpu_uuid": budget["gpu_uuid"],
                  "limit_tasks": args.limit_tasks, "protocol": args.protocol, "started_unix": time.time()}
        record.update(profile)
        record.update(checkpoint_args)
        record["selection_seed"] = (args.selection_seed if args.selection_seed is not None
                                    else json.loads(Path(args.config).read_text())["seed"])
        if campaign:
            record["campaign"] = {"name": campaign["campaign"], "path": str(Path(campaign_path).resolve()),
                                  "sha256": sha256(campaign_path)}
        if adapter_hashes:
            record["adapter_sha256"] = adapter_hashes
        if parent_id:
            from .training_checkpoint import IDENTITY_KEYS
            if any(record.get(key) != source.get(key) for key in IDENTITY_KEYS):
                raise ValueError("Resume inputs differ from the parent training run")
        run_dir.mkdir(parents=True, mode=0o700)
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
                code = child.wait(timeout=remaining_run_seconds(record["started_unix"], limit, time.time()))
            record["status"] = "completed" if code == 0 else "failed"
            if code == 75 and record.get("stop_after_steps") and (run_dir/"checkpoint.pt").is_file():
                record["status"] = "paused"
            record["exit_code"] = code
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            record["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
            record["exception"] = type(exc).__name__
            raise
        finally:
            if record["status"] in {"completed", "paused"}:
                record["output_sha256"] = {str(p.relative_to(run_dir)): sha256(p)
                                            for p in sorted(run_dir.rglob("*")) if p.is_file() and p.name != "run.json"}
            elif (run_dir / "checkpoint.pt").is_file():
                record["output_sha256"] = {"checkpoint.pt": sha256(run_dir / "checkpoint.pt")}
            record["ended_unix"] = time.time()
            record["gpu_hours"] = (record["ended_unix"]-record["started_unix"])/3600
            entry.update(status=record["status"], gpu_hours=record["gpu_hours"])
            write_json(run_dir / "run.json", record)
            write_json(ledger, entries)
        print(json.dumps({"run_id": args.run_id, "status": record["status"], "gpu_hours": record["gpu_hours"]}))
        if record["exit_code"]:
            raise SystemExit(record["exit_code"])
