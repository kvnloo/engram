"""GUARDED live check: compiled pure-Q4 Dec through GateClient + residency + trace, greedy parity, snapshot parity.

Loads ~10 GB of weights onto the GPU. It refuses to run unless ALL of these hold:
  * ENGRAM_ALLOW_GPU=1 and MLX_DSPARK_FORCE_SMALL_M unset
  * `sysctl vm.swapusage` used swap < 4 GiB (override only with --max-swap-gib)
  * the llm_gate broker grants a batch lease (ADMIT)
Run (from the engram repo root):
  ENGRAM_ALLOW_GPU=1 ENGRAM_MLX_SRC=<voltron_mlx_fast>/src python3 benchmarks/dec_parity.py --out /tmp/engram_dec_parity.json
Nothing here is imported by the test suite.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time

sys.path.insert(0, ".")
from engram import GateClient, GateRefused, GPUBusy, MemoryTraceSink, ResidencyManager, StateLayoutManifest, require_gpu_free  # noqa: E402
from engram.mlx import DecAdapter, HybridStateLayout, MLXEngine  # noqa: E402
from engram.prefix_cache import HybridLayout, PrefixStateCache  # noqa: E402

PROMPT = [1] + list(range(100, 228))  # synthetic ids; real prompts come from the tokenizer


def swap_used_gib() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)([MG])", out)
    if not m:
        raise SystemExit("cannot read vm.swapusage; refusing")
    v = float(m.group(1))
    return v / 1024 if m.group(2) == "M" else v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-swap-gib", type=float, default=4.0)
    ap.add_argument("--new-tokens", type=int, default=64)
    a = ap.parse_args()
    swap = swap_used_gib()
    if swap >= a.max_swap_gib:
        print(f"REFUSED: swap {swap:.2f} GiB >= {a.max_swap_gib} GiB", file=sys.stderr)
        return 3
    gate = GateClient()
    try:
        lease = require_gpu_free(gate, expect_gb=10.0)
    except GPUBusy as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    gate.release(lease)  # the engine takes its own per-generate lease
    layout = HybridStateLayout(HybridLayout())
    mgr = ResidencyManager(StateLayoutManifest(), layout)
    t0 = time.perf_counter()
    eng = MLXEngine(lambda l: DecAdapter.load(l), gate, mgr, model_id=DecAdapter.model_id,
                    prefix_cache=PrefixStateCache(layout.layout, budget_bytes=StateLayoutManifest().prefix_cache))
    sink = MemoryTraceSink()
    runs = {}
    for name in ("cold", "warm_prefix_hit"):
        w = sink.open(f"bench-{name}", "0" * 64, "treatment", "0" * 64)
        t = time.perf_counter()
        r = eng.generate(PROMPT, w, max_new_tokens=a.new_tokens)
        runs[name] = {"tokens": list(r.tokens), "hit": r.prefix_hit_tokens, "s": time.perf_counter() - t}
        w.finalize()
    ok = runs["cold"]["tokens"] == runs["warm_prefix_hit"]["tokens"] and runs["warm_prefix_hit"]["hit"] == len(PROMPT)
    res = {"swap_gib_before": swap, "load_and_cold_s": time.perf_counter() - t0, "snapshot_greedy_parity": ok,
           "tok_s_cold": a.new_tokens / runs["cold"]["s"], "tok_s_warm": a.new_tokens / runs["warm_prefix_hit"]["s"],
           "swap_gib_after": swap_used_gib()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
