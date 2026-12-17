"""Optional bridge: engram scheduler/retirement as an octave optimization target. Stdlib core, lazy octave.

octave (kvnloo/octave) is imported only inside functions, so `import engram` never needs it. Point at a checkout
with the OCTAVE_REPO env var, or have it on PYTHONPATH. Without it, `OctaveUnavailable` is raised on first use.

The adapter is structural (octave's TargetAdapter protocol). Candidates are JSON-encoded `SchedulerParams`; the
evaluator runs the REAL Scheduler and the REAL retirement cascade against a deterministic CPU simulation (a timed
fake runtime and a simulation-only gate), never a GPU. Guarded metrics (judged by octave, fail closed):

    quantum_p99_ms <= 3.5   vram_gb <= 18.0   greedy_mismatches == 0   net_frontier_tokens >= 0
    plus substitution_guards(): certified == 1 (no mismatches, no cross-scope leak) and quality_delta >= 0

A second target, `FlashStatesTargetAdapter`, optimizes hybrid prefix-state management (FlashStates arbitrary-position
checkpoints + unit-GDS eviction + leaf-last protection, EvolvingInfra agent-aware eviction + compact speculative
state) over a deterministic multi-turn coding-agent trace; see `evaluate_flashstates` and
`run_flashstates_octave_certification`.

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
import statistics
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Optional

from .residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest
from .retirement import Candidate, RetirementContext, ScopedExactCache, RetireStage, resolve_retirement
from .scheduler import BatchShape, KVPartitionRefused, LaneRequest, Scheduler
from .mlx.bdec_adapter import LaneBatchRuntime
from .mlx.state import HybridStateLayout
from .mlx.spec_adapter import SpecAdapter, SpecPolicy
from .prefix_cache import HybridLayout, HybridState, PrefillCostModel, PrefixStateCache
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


# =====================================================================================================================
# FlashStates + EvolvingInfra hybrid prefix-state target
# =====================================================================================================================
_EVICTIONS = ("lru", "gds")
_FS_MODEL, _FS_CART = "sim-hybrid", "sim-cart"
_TRUE_COST = PrefillCostModel()  # simulated hardware ground truth; candidate cost coefficients only steer eviction
_TENANTS = ("tenantA", "tenantB")  # two privacy scopes with IDENTICAL system prompts: a scope leak would be a hit
_N_SESSIONS, _N_TURNS, _SYS_LEN = 16, 6, 1203
_N_SUBAGENTS, _N_NOISE, _SPEC_LANES = 4, 40, 2
_BUDGET_FRACTION, _RESIDENT_WINDOW_S = 0.40, 120.0


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class FlashStatesParams:
    eviction: str = "lru"
    frontier_checkpoint: bool = False
    block_size: int = 64
    leaf_last: bool = False
    leaf_idle_seconds: float = 60.0
    agent_compaction: bool = False  # EvolvingInfra: compaction + finished-subagent dead-branch eviction
    cost_per_token: float = 1.862e-5
    cost_per_token_per_100k: float = 3.33e-6
    compact_spec_state: bool = False
    unsafe_cross_scope: bool = False  # negative control: collapses scopes; certification must REJECT it
    unsafe_lossy_spec: bool = False  # negative control: lossy spec-state fold; certification must REJECT it

    def __post_init__(self) -> None:
        if self.eviction not in _EVICTIONS:
            raise ValueError(f"eviction must be one of {_EVICTIONS}")
        for f in ("frontier_checkpoint", "leaf_last", "agent_compaction", "compact_spec_state", "unsafe_cross_scope",
                  "unsafe_lossy_spec"):
            if not isinstance(getattr(self, f), bool):
                raise ValueError(f"{f} must be a bool")
        if not (isinstance(self.block_size, int) and not isinstance(self.block_size, bool) and 1 <= self.block_size <= 4096):
            raise ValueError("block_size must be an int in [1, 4096]")
        if not (_is_num(self.leaf_idle_seconds) and 0.0 <= self.leaf_idle_seconds <= 86400.0):
            raise ValueError("leaf_idle_seconds must be finite in [0, 86400]")
        for f in ("cost_per_token", "cost_per_token_per_100k"):
            if not (_is_num(getattr(self, f)) and getattr(self, f) >= 0.0):
                raise ValueError(f"{f} must be finite and >= 0")

    def cost_model(self) -> PrefillCostModel:
        return PrefillCostModel(self.cost_per_token, self.cost_per_token_per_100k)

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()

    @classmethod
    def decode(cls, blob: bytes) -> "FlashStatesParams":
        d = json.loads(blob)
        if not isinstance(d, dict) or set(d) - set(cls.__dataclass_fields__):
            raise ValueError("unknown or malformed flashstates params")
        return cls(**d)


class _Trace:
    """Immutable multi-turn coding-agent trace (independent of the candidate): time-ordered events."""

    def __init__(self) -> None:
        rnd = random.Random(20261215)
        self._tok = 10_000
        sys_toks = tuple(range(1, _SYS_LEN + 1))
        self.sys = sys_toks
        ev: list = []  # (t, order, kind, data)

        def fresh(n: int) -> list:
            out = list(range(self._tok, self._tok + n))
            self._tok += n
            return out

        compacting = {2: 3, 5: 3, 9: 3, 12: 3}  # session -> compact before this turn index
        forks = {1: 2, 4: 2, 8: 2, 13: 2}  # parent session -> fork after this turn index
        sub_n = 0
        for i in range(_N_SESSIONS):
            tenant, sid = _TENANTS[i % 2], f"s{i}"
            t = 4.0 * i + rnd.random() * 3
            ctx = list(sys_toks) + fresh(700 + (i * 37) % 500)
            for turn in range(_N_TURNS):
                if compacting.get(i) == turn:
                    ev.append((t - 1.0, 0, "compact", {"sid": sid, "tenant": tenant}))
                    ctx = list(sys_toks) + fresh(rnd.randint(450, 650))  # summary replaces the whole history
                ctx = ctx + fresh(rnd.randint(450, 1100))
                gen = fresh(rnd.randint(120, 320))
                ev.append((t, 1, "req", {"sid": sid, "tenant": tenant, "prompt": tuple(ctx), "gen": tuple(gen), "kind": "turn"}))
                ctx = ctx + gen
                if forks.get(i) == turn:
                    sub_id, sctx, st = f"sub{sub_n}", list(ctx) + fresh(300), t + 10.0
                    sub_n += 1
                    for k in range(3):
                        sctx = sctx + fresh(rnd.randint(200, 450))
                        sgen = fresh(rnd.randint(100, 220))
                        ev.append((st, 1, "req", {"sid": sub_id, "tenant": tenant, "prompt": tuple(sctx), "gen": tuple(sgen), "kind": "sub"}))
                        sctx, st = sctx + sgen, st + 9.0
                    ev.append((st + 3.0, 2, "finish", {"sid": sub_id, "tenant": tenant}))
                t += 25.0 + rnd.random() * 70.0
        for b in range(4):  # bursty one-turn noise queries sharing the system prompt
            t0 = 70.0 + 85.0 * b
            for q in range(_N_NOISE // 4):
                k = b * (_N_NOISE // 4) + q
                prompt = list(sys_toks) + fresh(rnd.randint(350, 1000))
                ev.append((t0 + q * 0.8, 1, "req", {"sid": f"q{k}", "tenant": _TENANTS[k % 2], "prompt": tuple(prompt),
                                                    "gen": tuple(fresh(rnd.randint(80, 160))), "kind": "noise"}))
        self.events = sorted(ev, key=lambda e: (e[0], e[1]))

    def _export_sizes(self, layout: HybridLayout) -> list:
        out = []
        for t, _o, kind, d in self.events:
            if kind == "req":
                out.append((t, layout.state_bytes(len(d["prompt"]))))
                out.append((t, layout.state_bytes(len(d["prompt"]) + len(d["gen"]))))
        return out

    def budget_bytes(self, layout: HybridLayout) -> int:
        """`_BUDGET_FRACTION` of the peak resident working window (states exported within `_RESIDENT_WINDOW_S`)."""
        sizes = self._export_sizes(layout)
        peak = max(sum(b for tt, b in sizes if t - _RESIDENT_WINDOW_S < tt <= t) for t, _ in sizes)
        return int(peak * _BUDGET_FRACTION)


@lru_cache(maxsize=1)
def _trace() -> _Trace:
    return _Trace()


class _SpecRT:
    """Deterministic CPU stand-in for the target model used for the speculative-state parity check."""

    def __init__(self, lossy: bool = False):
        self.ctx: list = []
        self.lossy = lossy

    def _next(self) -> int:
        return hashlib.sha256(repr(self.ctx).encode()).digest()[0] % VOCAB

    def start(self, ids):
        self.ctx = list(ids)
        return self._next()

    def step(self, tok):
        self.ctx.append(int(tok))
        return self._next()

    def snapshot(self):
        return list(self.ctx)

    def restore(self, payload):
        self.ctx = list(payload)

    def fold_accepted(self, snap, toks):
        self.ctx = list(snap) + (list(toks)[:-1] if self.lossy and len(toks) > 1 else list(toks))  # lossy drops one


def _spec_parity(compact: bool, lossy: bool) -> tuple:
    """-> (greedy_mismatches, state_blocks_used). Math cohort, drafter wrong on a deterministic subset of rounds."""
    ids, n_new = [3, 1, 4, 1, 5, 9, 2, 6], 48
    ref = _SpecRT()
    tok, want = ref.start(ids), []
    while len(want) < n_new:
        want.append(tok)
        tok = ref.step(tok)

    def drafter(ctx, k):
        o = len(ctx) - len(ids)
        out = list(want[o + 1:o + 1 + k])
        if len(ctx) % 3 == 0 and out:  # wrong tail token => rollbacks, which is what compact folding must keep exact
            out[-1] = (out[-1] + 1) % VOCAB
        return out + [0] * (k - len(out))

    pol = SpecPolicy(enabled_cohorts=frozenset({"math"}), compact_state=compact or lossy, min_speedup=0.5)
    res = SpecAdapter(pol).decode(_SpecRT(lossy), ids, n_new, "math", drafter)
    mism = sum(a != b for a, b in zip(res.tokens, want)) + abs(len(res.tokens) - len(want))
    return mism, res.state_blocks_used


@lru_cache(maxsize=256)
def _simulate(params: FlashStatesParams) -> dict:
    tr, layout = _trace(), HybridLayout()
    mism, blocks = _spec_parity(params.compact_spec_state, params.unsafe_lossy_spec)
    carve = blocks * _SPEC_LANES * layout.state_bytes(512)  # spec verifier state competes with the prefix cache
    budget = max(0, tr.budget_bytes(layout) - carve)

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    clock = Clock()
    cache = PrefixStateCache(layout, budget, eviction=params.eviction, cost_model=params.cost_model(),
                             leaf_last=params.leaf_last, leaf_idle_seconds=params.leaf_idle_seconds,
                             frontier_checkpoint=params.frontier_checkpoint, block_size=params.block_size, clock=clock)
    sysp = tr.sys
    pre_ms, leaks, saved, total_tok, hit_reqs, peak_util = [], 0, 0, 0, 0, 0.0

    def scope_of(tenant: str) -> str:
        return "" if params.unsafe_cross_scope else tenant

    def export(tokens: tuple, tenant: str, sid: str) -> None:
        n = len(tokens)
        st = HybridState(n, layout.state_bytes(n), meta={"scope": tenant})
        if not cache.put(_FS_MODEL, _FS_CART, tokens, st, scope=scope_of(tenant), session_id=sid):
            if not params.frontier_checkpoint and n % params.block_size:  # engine can only checkpoint at block edges
                a = n - n % params.block_size
                if a > 0:
                    cache.put(_FS_MODEL, _FS_CART, tokens[:a], HybridState(a, layout.state_bytes(a), meta={"scope": tenant}),
                              scope=scope_of(tenant), session_id=sid)

    for t, _o, kind, d in tr.events:
        clock.t = max(clock.t, t)
        scope = scope_of(d["tenant"])
        if kind == "compact":
            if params.agent_compaction:
                cache.on_compaction(d["sid"], sysp, model_id=_FS_MODEL, cartridge_id=_FS_CART, scope=scope)
            continue
        if kind == "finish":
            if params.agent_compaction:
                cache.evict_session(d["sid"], scope=scope)
            continue
        prompt = d["prompt"]
        hit = cache.get_longest(_FS_MODEL, _FS_CART, prompt, scope=scope)
        hl = hit[0] if hit else 0
        if hit and hit[1].meta.get("scope") != d["tenant"]:
            leaks += 1
        pre_ms.append(_TRUE_COST.seconds(hl, len(prompt)) * 1000.0)
        saved, total_tok, hit_reqs = saved + hl, total_tok + len(prompt), hit_reqs + (1 if hl else 0)
        if hl < _SYS_LEN <= len(prompt):  # mid-prefill export at the shared system-prompt boundary
            export(sysp, d["tenant"], "sys")
        export(prompt, d["tenant"], d["sid"])  # prompt end
        export(prompt + d["gen"], d["tenant"], d["sid"])  # turn end (the next turn's prefix)
        peak_util = max(peak_util, cache.bytes / cache.budget if cache.budget else 0.0)
    st = cache.stats()
    xs = sorted(pre_ms)
    p90 = xs[min(len(xs) - 1, int(math.ceil(0.9 * len(xs))) - 1)]
    return {"mean_ms": sum(pre_ms) / len(pre_ms), "p90_ms": p90, "hit_rate": hit_reqs / len(pre_ms),
            "recomputed": (total_tok - saved) / total_tok, "saved": saved, "leaks": leaks, "mismatches": mism,
            "util": peak_util, "blocks": blocks, "budget": budget, "stats": st}


def evaluate_flashstates(params: FlashStatesParams, seed: int = 0) -> dict:
    """Replay the multi-turn coding-agent trace under `params`. -> {ok, detail, value, metrics, descriptor}.
    `value` = mean prefill ms per request (lower is better), with seed-keyed +-3% jitter (none at seed 0)."""
    r, base = _simulate(params), _simulate(FlashStatesParams())
    jitter = 1.0 + (random.Random(f"fsjit:{seed}:{params.encode().decode()}").random() - 0.5) * 0.06 if seed else 1.0
    st = r["stats"]
    clean = r["leaks"] == 0 and r["mismatches"] == 0 and r["util"] <= 1.0
    return {
        "ok": True, "detail": "sim", "value": r["mean_ms"] * jitter,
        "metrics": {"cache_hit_rate": r["hit_rate"], "recomputed_tokens_ratio": r["recomputed"],
                    "p90_ttft_ms": r["p90_ms"] * jitter, "utilization": r["util"],
                    "cross_scope_leaks": float(r["leaks"]), "greedy_mismatches": float(r["mismatches"]),
                    "certified": 1.0 if clean else 0.0, "quality_delta": float(r["saved"] - base["saved"]),
                    "spec_state_blocks": float(r["blocks"]),
                    "evictions_total": float(st["evictions"] + st["session_evictions"] + st["compaction_evictions"]),
                    "leaf_evictions": float(st["leaf_evictions"]), "compaction_evictions": float(st["compaction_evictions"])},
        "descriptor": {"eviction": params.eviction, "leaf_idle_seconds": params.leaf_idle_seconds},
    }


def flashstates_constraints() -> tuple:
    """Hard guards: zero leaks / mismatches (judged on the deterministic Tier-S screen too), utilization <= 1,
    plus the substitution guards (certified == 1, quality_delta >= 0)."""
    o = _octave()
    return (o.ceiling("cross_scope_leaks", "cross_scope_leaks", 0.0, split="tier_s"),
            o.ceiling("fs_greedy_mismatches", "greedy_mismatches", 0.0, split="tier_s"),
            o.ceiling("utilization", "utilization", 1.0, split="tier_s"),
            o.ceiling("cross_scope_leaks_b", "cross_scope_leaks", 0.0),
            o.ceiling("fs_greedy_mismatches_b", "greedy_mismatches", 0.0),
            o.ceiling("utilization_b", "utilization", 1.0),
            *o.substitution_guards())


class FlashStatesTargetAdapter:
    """octave TargetAdapter over `FlashStatesParams`. Primary value: mean simulated prefill ms per turn (lower wins)."""

    name = "engram_flashstates_prefix"
    metric = "mean_prefill_ms_per_turn"
    lower_is_better = True

    def __init__(self) -> None:
        o = _octave()
        self._o = o
        self.axes = (o.Axis.categorical("eviction"), o.Axis.numeric("leaf_idle_seconds", [30, 75]))
        self.constraints = flashstates_constraints()

    def inspect_source(self, source: bytes):
        return self._o.Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes):
        try:
            return self._o.BuildResult(True, FlashStatesParams.decode(source).encode())
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._o.BuildResult(False, b"", f"invalid flashstates params: {e}")

    def _measure(self, artifact: bytes, seed: int):
        o = self._o
        try:
            r = evaluate_flashstates(FlashStatesParams.decode(artifact), seed)
        except (ValueError, TypeError, json.JSONDecodeError):
            return o.Measurement(False, detail="bad artifact")
        return o.Measurement(True, r["value"], r["descriptor"], r["detail"], r["metrics"])

    def eval_tier_s(self, artifact: bytes):
        return self._measure(artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int):
        return self._measure(artifact, seed + 1)

    def descriptor(self, artifact: bytes, measurement: Any = None) -> dict:
        p = FlashStatesParams.decode(artifact)
        return {"eviction": p.eviction, "leaf_idle_seconds": p.leaf_idle_seconds}


def _ladder() -> list:
    base = FlashStatesParams()
    lru_f = FlashStatesParams(frontier_checkpoint=True)
    gds_f = FlashStatesParams(eviction="gds", frontier_checkpoint=True)
    gll = FlashStatesParams(eviction="gds", frontier_checkpoint=True, leaf_last=True, leaf_idle_seconds=60.0)
    comp = FlashStatesParams(eviction="gds", frontier_checkpoint=True, leaf_last=True, leaf_idle_seconds=60.0,
                             agent_compaction=True)
    full = lambda idle: FlashStatesParams(eviction="gds", frontier_checkpoint=True, leaf_last=True, leaf_idle_seconds=idle,
                                          agent_compaction=True, compact_spec_state=True)
    return [("LRU_frontier", lru_f, False), ("GDS_frontier", gds_f, False), ("GDS_frontier_leaflast", gll, False),
            ("GDS_frontier_leaflast_compaction", comp, False),
            ("FlashStates_EvolvingInfra_Full", full(60.0), False),
            ("FlashStates_EvolvingInfra_Full_idle45", full(45.0), False),
            ("FlashStates_EvolvingInfra_Full_idle90", full(90.0), False),
            ("UNSAFE_cross_scope", FlashStatesParams(**{**asdict(full(60.0)), "unsafe_cross_scope": True}), True),
            ("UNSAFE_lossy_spec", FlashStatesParams(**{**asdict(full(60.0)), "unsafe_lossy_spec": True}), True)], base


def run_flashstates_octave_certification(work_dir: str, *, n_blocks: int = 16, master_seed: int = 7) -> dict:
    """Walk the ablation ladder + two negative controls through the REAL octave engine (ABBA Tier-B, hard guards,
    atomic promotion). Writes `<work_dir>/summary.json` and returns it."""
    o = _octave()
    from octave.archive import FunnelConfig, holdout_seeds
    arms, base = _ladder()
    seeds = holdout_seeds(master_seed, n_blocks)

    def mean_val(p: FlashStatesParams) -> float:
        return statistics.fmean(evaluate_flashstates(p, s + 1)["value"] for s in seeds)

    def shadow(champ: FlashStatesParams, cand: FlashStatesParams) -> dict:
        diffs = [(a - b) / a for a, b in ((evaluate_flashstates(champ, s + 1)["value"], evaluate_flashstates(cand, s + 1)["value"])
                                          for s in seeds)]
        return o.decide(diffs, seed=master_seed).to_dict()

    base_mean = mean_val(base)
    out: dict = {"adapter": "engram_flashstates_prefix", "metric": "mean_prefill_ms_per_turn", "lower_is_better": True,
                 "n_blocks": n_blocks, "master_seed": master_seed, "scheme": "ABBA", "holdout_seeds": seeds}
    with o.OctaveEngine(FlashStatesTargetAdapter(), work_dir, funnel=FunnelConfig(n_blocks=n_blocks, master_seed=master_seed)) as eng:
        base_sha = eng.start(base.encode())
        out["baseline"] = {"name": "baseline_lru_aligned", "sha256": base_sha, "params": asdict(base),
                           "value_tier_s": evaluate_flashstates(base)["value"], "mean_value_holdout": base_mean,
                           "metrics": evaluate_flashstates(base)["metrics"]}
        champ_params, rows = base, []
        for name, p, negative in arms:
            res = eng.step(p.encode())
            ev = evaluate_flashstates(p)
            mv = mean_val(p)
            rows.append({"name": name, "negative_control": negative, "params": asdict(p), "candidate_sha256": res.candidate_sha256,
                         "verdict": res.verdict, "stage": res.stage, "promoted": res.promoted, "reason": res.reason,
                         "abba_vs_champion": res.decision, "vs_champion_shadow": shadow(champ_params, p),
                         "vs_baseline_shadow": shadow(base, p), "value_tier_s": ev["value"], "mean_value_holdout": mv,
                         "delta_vs_baseline_pct": 100.0 * (mv - base_mean) / base_mean, "metrics": ev["metrics"],
                         "champion_before": eng.champion_sha() if not res.promoted else base_sha})
            if res.promoted:
                champ_params = p
        out["arms"] = rows
        out["champion"] = {"sha256": eng.champion_sha(), "params": asdict(FlashStatesParams.decode(eng.champion_source())),
                           "sha256_matches_artifact": hashlib.sha256(eng.champion_artifact()).hexdigest() == eng.champion_sha(),
                           "mean_value_holdout": mean_val(champ_params),
                           "delta_vs_baseline_pct": 100.0 * (mean_val(champ_params) - base_mean) / base_mean}
        out["archive"] = {"cells": eng.archive.coverage()}
        out["engine_status"] = eng.status()
        out["negative_control_receipts"] = {r["name"]: {"verdict": r["verdict"], "stage": r["stage"], "reason": r["reason"],
                                                      "promoted": r["promoted"],
                                                      "cross_scope_leaks": r["metrics"]["cross_scope_leaks"],
                                                      "greedy_mismatches": r["metrics"]["greedy_mismatches"]}
                                          for r in rows if r["negative_control"]}
        out["negative_controls_rejected"] = all(r["verdict"] == o.REJECT and not r["promoted"] for r in rows if r["negative_control"])
    os.makedirs(work_dir, exist_ok=True)
    with open(os.path.join(work_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    return out
