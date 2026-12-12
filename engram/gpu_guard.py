"""Zero-GPU-contention guard. Nothing in this package touches the GPU unless BOTH hold:
  1. env ENGRAM_ALLOW_GPU=1 (or legacy L1_ALLOW_GPU=1; tests and CI never set it), and
  2. no sibling GPU job is detected (process scan + optional lock file).
`import mlx` is only ever performed behind `require_gpu_free()`."""
from __future__ import annotations

import os
import subprocess
from typing import Iterable

SIBLING_PATTERNS = (
    "voltron-nonmc-suite",
    "voltron_nonmc_suite",
    "nonmc_suite",
    "unit3_batch",
    "fleet2.py",
    "final_gate.py",
    "strict_gate.py",
    "bench_dec.py",
    "mlx_lm.generate",
    "mlx_lm.server",
)
SELF_PATTERNS = ("engram", "voltron_l1_cortex")


def lock_file_path() -> str:
    return os.environ.get("ENGRAM_GPU_LOCK") or os.environ.get("L1_GPU_LOCK") or "/tmp/engram_gpu.lock"


class GPUBusy(RuntimeError):
    pass


def busy_processes(patterns: Iterable[str] = SIBLING_PATTERNS, ps_output: str | None = None) -> list[str]:
    if ps_output is None:
        try:
            ps_output = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            return []
    me = str(os.getpid())
    hits = []
    for line in ps_output.splitlines():
        line = line.strip()
        if not line or line.split(None, 1)[0] == me:
            continue
        if any(s in line for s in SELF_PATTERNS):
            continue
        if any(p in line for p in patterns):
            hits.append(line[:200])
    return hits


def gpu_opt_in() -> bool:
    return os.environ.get("ENGRAM_ALLOW_GPU") == "1" or os.environ.get("L1_ALLOW_GPU") == "1"


def require_gpu_free(ps_output: str | None = None) -> None:
    """Raise unless the operator opted in AND no sibling GPU job runs. Call before any mlx import / weight load."""
    if not gpu_opt_in():
        raise GPUBusy("GPU use not enabled: set ENGRAM_ALLOW_GPU=1 (or L1_ALLOW_GPU=1)")
    lock = lock_file_path()
    if os.path.exists(lock):
        raise GPUBusy(f"GPU lock file present: {lock}")
    hits = busy_processes(ps_output=ps_output)
    if hits:
        raise GPUBusy("sibling GPU job detected: " + hits[0])
