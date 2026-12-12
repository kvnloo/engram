"""Optional bridge: engram scheduler/retirement as an octave optimization target. Stdlib core, lazy octave.

octave (kvnloo/octave) is imported only inside functions, so `import engram` never needs it. Point at a checkout
with the OCTAVE_REPO env var, or have it on PYTHONPATH. Without it, `OctaveUnavailable` is raised on first use.

The adapter is structural (octave's TargetAdapter protocol). Candidates are JSON-encoded `SchedulerParams`; the
evaluator runs the REAL Scheduler and the REAL retirement cascade against a deterministic CPU simulation (a timed
fake runtime and a simulation-only gate), never a GPU. Guarded metrics (judged by octave, fail closed):

    quantum_p99_ms <= 3.5   vram_gb <= 18.0   greedy_mismatches == 0   net_frontier_tokens >= 0
    plus substitution_guards(): certified == 1 (no mismatches, no cross-scope leak) and quality_delta >= 0

The cost model constants below are `guess` placeholders, not hardware measurements; re-fit them from a guarded
live qualification before trusting absolute numbers. Relative ordering and the guard behaviour are what is tested.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest
from .retirement import Candidate, RetirementContext, ScopedExactCache, RetireStage, resolve_retirement
from .scheduler import BatchShape, KVPartitionRefused, LaneRequest, Scheduler
from .mlx.bdec_adapter import LaneBatchRuntime
from .mlx.state import HybridStateLayout
from .prefix_cache import HybridLayout
from .z0_contract import PartitionKey, RetirementRequest

GUARDED_METRICS = ("quantum_p99_ms", "vram_gb", "greedy_mismatches", "net_frontier_tokens")
BASE_MS, PER_LANE_MS = 0.8, 0.13  # guess: quantum_ms = overhead + per_lane * lanes_per_quantum
VOCAB = 97


class OctaveUnavailable(RuntimeError):
    pass


def _octave() -> Any:
    try:
        return importlib.import_module("octave")
    except ImportError:
        repo = os.environ.get("OCTAVE_REPO", "")
        if repo and os.path.isdir(repo) and repo not in sys.path:
            sys.path.insert(0, repo)
            try:
                return importlib.import_module("octave")
            except ImportError:
                pass
    raise OctaveUnavailable("octave is not importable; set OCTAVE_REPO or PYTHONPATH")


@dataclass(frozen=True)
class SchedulerParams:
    width: int = 4
    segments: int = 1
    context_len: int = 512
    max_new: int = 8
    l1a_enabled: bool = True
    overhead_ms: float = BASE_MS
    spike_ms: float = 0.0  # synthetic unsafe knob: every 4th quantum is this much slower
    lossy_kernel: bool = False  # synthetic unsafe knob: lane 0 emits a wrong token (a numerics regression)

    def shape(self) -> BatchShape:
        return BatchShape(self.width, self.segments)

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()

    @classmethod
    def decode(cls, blob: bytes) -> "SchedulerParams":
        d = json.loads(blob)
        if not isinstance(d, dict) or set(d) - set(cls.__dataclass_fields__):
            raise ValueError("unknown or malformed scheduler params")
        p = cls(**d)
        p.shape()
        if not (isinstance(p.context_len, int) and 1 <= p.context_len <= 1 << 20 and 1 <= p.max_new <= 4096):
            raise ValueError("context_len/max_new out of range")
        return p


class _SimClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _SimGate:
    """Simulation-only stand-in for GateClient (always grants). Real gate behaviour is covered by tests against
    MockGateBroker; inject a real GateClient via `evaluate(..., gate=...)` to run the same sweep behind a broker."""

    def acquire(self, role, expect_gb, quantum_ms=0.0):
        return object()

    def require_live(self, lease):
        return lease

    def release(self, lease):
        return None


def _tok(digest: str, n: int) -> int:
    return hashlib.sha256(f"{digest}:{n}".encode()).digest()[0] % VOCAB


class _SimLane:
    def __init__(self, params: SchedulerParams, clock: _SimClock, lane: str, jitter: float, shared: dict):
        self.p, self.clock, self.lane, self.jitter, self.shared = params, clock, lane, jitter, shared
        self.digest, self.n = "", 0

    def start(self, ids):
        self.digest, self.n = hashlib.sha256(repr(list(ids)).encode()).hexdigest(), 0
        return _tok(self.digest, 0)

    def step(self, tok):
        self.n += 1
        out = _tok(self.digest, self.n)
        if self.p.lossy_kernel and self.lane == "L0" and self.n == 3:
            out = (out + 1) % VOCAB
        return out


class _SimBatch(LaneBatchRuntime):
    """Charges simulated time per microquantum; lane math is delegated to per-lane runtimes."""

    def __init__(self, params: SchedulerParams, clock: _SimClock, jitter: float):
        shared: dict = {}
        super().__init__(lambda lane: _SimLane(params, clock, lane, jitter, shared))
        self.p, self.clock, self.jitter, self.q = params, clock, jitter, 0

    def _charge(self, n_lanes: int) -> None:
        self.q += 1
        ms = (self.p.overhead_ms + PER_LANE_MS * n_lanes) * self.jitter
        if self.p.spike_ms and self.q % 4 == 0:
            ms += self.p.spike_ms
        self.clock.t += ms / 1000.0

    def start(self, prompts):
        self._charge(len(prompts))
        return super().start(prompts)

    def step(self, tokens):
        self._charge(len(tokens))
        return super().step(tokens)


def _reference(req: LaneRequest) -> list:
    d = hashlib.sha256(repr(list(req.ids)).encode()).hexdigest()
    return [_tok(d, i) for i in range(req.max_new)]


def _retirement_workload(p: SchedulerParams) -> tuple:
    """Real cascade over a synthetic workload. Returns (net_frontier_tokens, cross_scope_leaks)."""
    part_a = PartitionKey("math", "a" * 64, "private")
    part_b = PartitionKey("math", "b" * 64, "private")  # same prompts, different policy: must never share
    cache = ScopedExactCache()

    def local(req):
        return Candidate("ans:" + req.prompt_sha256[:8], req.partition, local_tokens=8)

    def ctx_for(part):
        return RetirementContext(part, cache if p.l1a_enabled else ScopedExactCache(), local_decode=local,
                                 verify=lambda r, c: True)

    ca, cb = ctx_for(part_a), ctx_for(part_b)
    net = leaks = 0
    for i in range(12):
        sha = hashlib.sha256(f"p{i % 4}".encode()).hexdigest()
        for part, ctx in ((part_a, ca), (part_b, cb)):
            req = RetirementRequest(f"r{i}-{part.policy_hash[0]}", part, sha, f"a{i}", f"chain{i}", 100)
            d = resolve_retirement(req, ctx)
            net += d.net_frontier_tokens
            # a leak is an L1_A hit on a partition that has not itself verified this prompt earlier
            if part is part_b and any(r.stage == RetireStage.L1_A.value and r.outcome == "retired" for r in d.receipts) and i < 4:
                leaks += 1
    return net, leaks


def evaluate(params: SchedulerParams, seed: int = 0, *, gate: Any = None) -> dict:
    """Run the real scheduler on the timed simulation. -> metrics dict (+ `ok`/`detail` on admission failure)."""
    clock = _SimClock()
    jitter = 1.0 + (random.Random(f"jit:{seed}").random() - 0.5) * 0.06 if seed else 1.0
    layout = HybridStateLayout(HybridLayout())
    sched = Scheduler(_SimBatch(params, clock, jitter), gate or _SimGate(), ResidencyManager(StateLayoutManifest(), layout),
                      kv_layout=layout, clock=clock)
    n = params.width
    reqs = [LaneRequest(f"L{i}", tuple(range(i, i + max(1, params.context_len - params.max_new))), params.max_new, "math")
            for i in range(n)]
    try:
        rep = sched.run(reqs, params.shape(), _reference)
    except (KVPartitionRefused, ResidencyRefused) as e:
        return {"ok": False, "detail": e.reason}
    net, leaks = _retirement_workload(params)
    ref_net, _ = _retirement_workload(SchedulerParams())
    tokens = sum(len(v) for v in rep.outputs.values()) or 1
    return {
        "ok": True, "detail": rep.finish, "value": sum(rep.quanta_ms) / tokens,
        "metrics": {"quantum_p99_ms": rep.quantum_p99_ms, "vram_gb": rep.vram_gb, "greedy_mismatches": float(rep.greedy_mismatches),
                    "net_frontier_tokens": float(net), "certified": 1.0 if rep.greedy_mismatches == 0 and leaks == 0 else 0.0,
                    "quality_delta": float(net - ref_net)},
        "descriptor": {"width": params.width, "context_len": params.context_len},
    }


def constraints() -> tuple:
    """Octave guards for this target: kernel limits + substitution certification + non-negative net retirement."""
    o = _octave()
    return (*o.kernel_constraints(p99_ms=3.5, memory_gb=18.0, max_mismatches=0.0, latency_metric="quantum_p99_ms",
                                  memory_metric="vram_gb", mismatch_metric="greedy_mismatches"),
            *o.substitution_guards(), o.floor("net_frontier_tokens", "net_frontier_tokens", 0.0))


class EngramTargetAdapter:
    """octave TargetAdapter over scheduler params. Primary value: simulated wall ms per generated token (lower wins)."""

    name = "engram_scheduler"
    metric = "wall_ms_per_token"
    lower_is_better = True

    def __init__(self, gate: Any = None):
        o = _octave()
        self._o, self._gate = o, gate
        self.axes = (o.Axis.numeric("width", [2, 8]), o.Axis.numeric("context_len", [1024, 4096]))
        self.constraints = constraints()

    def inspect_source(self, source: bytes):
        return self._o.Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes):
        try:
            return self._o.BuildResult(True, SchedulerParams.decode(source).encode())
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._o.BuildResult(False, b"", f"invalid scheduler params: {e}")

    def _measure(self, artifact: bytes, seed: int):
        o = self._o
        try:
            r = evaluate(SchedulerParams.decode(artifact), seed, gate=self._gate)
        except (ValueError, TypeError, json.JSONDecodeError):
            return o.Measurement(False, detail="bad artifact")
        if not r["ok"]:
            return o.Measurement(False, detail=r["detail"])
        return o.Measurement(True, r["value"], r["descriptor"], r["detail"], r["metrics"])

    def eval_tier_s(self, artifact: bytes):
        return self._measure(artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int):
        return self._measure(artifact, seed + 1)

    def descriptor(self, artifact: bytes, measurement: Any = None) -> dict:
        p = SchedulerParams.decode(artifact)
        return {"width": p.width, "context_len": p.context_len}
