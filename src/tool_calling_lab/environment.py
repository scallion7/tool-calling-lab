import importlib.metadata
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from .io import sha256


def inspect_environment():
    query = "index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version"
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True,
    )
    keys = ["index", "uuid", "name", "memory_total_mib", "memory_used_mib", "utilization_percent", "driver"]
    packages = {}
    for name in ["torch", "transformers", "peft", "accelerate", "pytest"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    disk = shutil.disk_usage(".")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=True).stdout.strip()
    return {
        "observed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "git_commit": commit,
        "python": sys.version, "executable": sys.executable,
        "os": platform.platform(), "disk_free_bytes": disk.free,
        "gpus": [dict(zip(keys, map(str.strip, line.split(",")))) for line in gpu.stdout.splitlines()],
        "packages": packages,
        "budget_config": "configs/budget.json",
        "dependency_spec_sha256": {name: sha256(name) for name in ("pyproject.toml", "uv.lock")},
        "environment_reuse": "Compare these hashes with the previous committed environment record before rebuilding",
    }
