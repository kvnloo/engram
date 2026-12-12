"""Zero-GPU-contention guard. Nothing in this package touches the GPU unless ALL hold:
  1. env ENGRAM_ALLOW_GPU=1 (or legacy L1_ALLOW_GPU=1; tests and CI never set it),
  2. MLX_DSPARK_FORCE_SMALL_M is unset, and
  3. the llm_gate broker grants a batch lease (atomic, TTL'd, revocable; see gate_client.py).
The old `ps`-grep scan was racy (check-then-act) and is now diagnostics only: `busy_processes` never
grants anything. `import mlx` is only ever performed behind `require_gpu_free()`."""
from __future__ import annotations

import os
import subprocess
from typing import Iterable, Optional

from .gate_client import GateClient, GateRefused, Lease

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


def require_gpu_free(client: Optional[GateClient] = None, *, expect_gb: float = 10.0, quantum_ms: int = 0) -> Lease:
    """Return a granted batch Lease or raise GPUBusy. Call before any mlx import / weight load.

    Fail closed: no opt-in, a forbidden env, an absent/unreachable broker, or any verdict other than
    `grant` under ADMIT raises. A stale lock file also refuses (operator override, kept from v0)."""
    if not gpu_opt_in():
        raise GPUBusy("GPU use not enabled: set ENGRAM_ALLOW_GPU=1 (or L1_ALLOW_GPU=1)")
    lock = lock_file_path()
    if os.path.exists(lock):
        raise GPUBusy(f"GPU lock file present: {lock}")
    try:
        return (client or GateClient()).acquire("batch", expect_gb, quantum_ms)
    except GateRefused as e:
        raise GPUBusy(f"gate refused: {e}") from e
