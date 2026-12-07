import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


def _first(path, key):
    with open(path) as f:
        return next((l.split(":", 1)[1].strip() for l in f if l.startswith(key)), None)


def _cgroup_memory():
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):  # cgroup v2, then v1
        if Path(p).exists():
            return Path(p).read_text().strip()
    return None


def environment():
    """Hardware and software details the AAAI reproducibility checklist asks for, read from the running machine."""
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    assert smi and freeze.strip(), "nvidia-smi or pip freeze printed nothing"
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpu": _first("/proc/cpuinfo", "model name"),
        "cpus_visible": len(os.sched_getaffinity(0)), "cpus_host": os.cpu_count(),
        "ram_host_gb": round(int(_first("/proc/meminfo", "MemTotal").split()[0]) / 2 ** 20, 1),
        "memory_limit_cgroup": _cgroup_memory(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpus": smi.splitlines(), "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
    }, freeze


def code_hashes(*paths):
    """SHA-256 of the code files that produced a run."""
    return {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
