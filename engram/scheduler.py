"""Quantum-matrix micro-batch scheduler (Astra 6.3 PR #5). Pure stdlib; the runtime is injected.

Width ladder B in (1, 2, 4, 8, 16), plus B=64 only as 4 segments of 16 (one segment-step per microquantum).
Hard limits, all fail-closed:

    quantum_p99_ms <= 3.5      strictly under the 4.0 ms broker lease cap; any single quantum > 4.0 ms ends the run
    vram_gb        <= 18.0     via ResidencyManager.admit (the whole resident set, not just KV)
    kv partition   <= 3 GiB    width * kv_bytes(context incl. new tokens); B=64 at 4k ctx is refused (~3.3 GiB)
    greedy_mismatches == 0     lanes whose tokens differ from the reference greedy decode

The lease is re-validated through GateClient.require_live before EVERY microquantum, and an interactive
arrival (the injected `interactive_pending()` flag or a revoked lease) yields before the next quantum starts, so
at most the one in-flight quantum runs after the arrival.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .gate_client import GateClient, GateRefused
from .residency import GiB, ResidencyManager, ResidencyRefused
from .trace_sink import TraceWriter
from .types import TraceStage

WIDTH_LADDER = (1, 2, 4, 8, 16)
SEGMENT_WIDTH = 16


class KVPartitionRefused(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class BatchShape:
    width: int
    segments: int = 1

    def __post_init__(self) -> None:
        ok = (self.segments == 1 and self.width in WIDTH_LADDER) or (self.width == 64 and self.segments == 4)
        if not ok:
            raise ValueError(f"invalid shape B={self.width} x{self.segments}: ladder {WIDTH_LADDER} or 64 as 4 segments")

    @property
    def lanes_per_quantum(self) -> int:
        return self.width // self.segments


@dataclass(frozen=True)
class SchedulerLimits:
    quantum_p99_ms: float = 3.5
    quantum_hard_ms: float = 4.0  # broker lease cap; one quantum above this ends the run
    vram_gb: float = 18.0
    kv_partition_bytes: int = 3 * GiB
    max_greedy_mismatches: int = 0


@dataclass(frozen=True)
class LaneRequest:
    lane_id: str
    ids: tuple
    max_new: int
    cohort: str = ""


class BatchRuntime(Protocol):
    """Lane-indexed runtime. `start` prefills and returns each lane's first greedy token; `step` feeds the previous
    token of each listed lane and returns its next one. Only the listed lanes advance."""

    def start(self, prompts: Mapping[str, Sequence[int]]) -> Mapping[str, int]: ...
    def step(self, tokens: Mapping[str, int]) -> Mapping[str, int]: ...


@dataclass
class RunReport:
    shape: BatchShape
    finish: str  # completed | preempted | quantum_overrun
    outputs: dict = field(default_factory=dict)
    quanta_ms: list = field(default_factory=list)
    quantum_p99_ms: float = 0.0
    vram_gb: float = 0.0
    kv_bytes: int = 0
    greedy_mismatches: int = 0
    lease_checks: int = 0
    quanta_after_interactive: int = 0
    reason: str = ""

    @property
    def quanta(self) -> int:
        return len(self.quanta_ms)


@dataclass(frozen=True)
class Qualification:
    shape: BatchShape
    ok: bool
    reasons: tuple
    report: Optional[RunReport] = None


def nearest_rank_p99(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[max(0, math.ceil(0.99 * len(s)) - 1)]


def choose_shape(n_lanes: int) -> BatchShape:
    """Smallest ladder width that holds n_lanes; 17..64 lanes use the segmented B=64 shape."""
    if n_lanes < 1 or n_lanes > 64:
        raise ValueError("n_lanes must be 1..64")
    for w in WIDTH_LADDER:
        if n_lanes <= w:
            return BatchShape(w)
    return BatchShape(64, 4)


class Scheduler:
    def __init__(
        self,
        runtime: BatchRuntime,
        gate: GateClient,
        residency: ResidencyManager,
        *,
        kv_layout: Any,  # needs kv_bytes(context_len) -> int (engram.mlx.state.HybridStateLayout)
        limits: SchedulerLimits = SchedulerLimits(),
        clock: Callable[[], float] = time.perf_counter,
        interactive_pending: Callable[[], bool] = lambda: False,
        expect_gb: float = 0.0,
        trace: Optional[TraceWriter] = None,
        model_id: str = "",
    ):
        self.runtime, self.gate, self.residency = runtime, gate, residency
        self.kv_layout, self.limits, self.clock = kv_layout, limits, clock
        self.interactive_pending, self.expect_gb = interactive_pending, expect_gb
        self.trace, self.model_id = trace, model_id

    # -- admission ------------------------------------------------------------------------------------------
    def kv_need(self, shape: BatchShape, context_len: int) -> int:
        return shape.width * self.kv_layout.kv_bytes(context_len)

    def check_kv(self, shape: BatchShape, context_len: int) -> int:
        need = self.kv_need(shape, context_len)
        if need > self.limits.kv_partition_bytes:
            raise KVPartitionRefused(
                "kv_partition", f"B={shape.width}@{context_len} needs {need / GiB:.3f} GiB > {self.limits.kv_partition_bytes / GiB:.3f} GiB")
        return need

    # -- run ------------------------------------------------------------------------------------------------
    def run(self, requests: Sequence[LaneRequest], shape: Optional[BatchShape] = None,
            reference: Optional[Callable[[LaneRequest], Sequence[int]]] = None) -> RunReport:
        if not requests:
            raise ValueError("no requests")
        shape = shape or choose_shape(len(requests))
        if len(requests) > shape.width:
            raise ValueError(f"{len(requests)} lanes do not fit B={shape.width}")
        ctx = max(len(r.ids) + r.max_new for r in requests)
        kv = self.check_kv(shape, ctx)  # fail closed before the lease or any runtime work
        rep = RunReport(shape=shape, finish="completed", kv_bytes=kv)
        by_id = {r.lane_id: r for r in requests}
        lanes = [r.lane_id for r in requests]
        step = max(1, math.ceil(len(lanes) / shape.segments))
        segs = [lanes[i:i + step] for i in range(0, len(lanes), step)]
        out: dict = {l: [] for l in lanes}
        last: dict = {}

        with self.residency.admit(shape.width, ctx) as res:
            rep.vram_gb = res.breakdown["m_total_gib"]
            if rep.vram_gb > self.limits.vram_gb:
                raise ResidencyRefused("vram", f"{rep.vram_gb} GiB > {self.limits.vram_gb} GiB")
            lease = self.gate.acquire("batch", self.expect_gb, quantum_ms=self.limits.quantum_p99_ms)
            try:
                def quantum(fn: Callable[[], Mapping[str, int]]) -> Optional[Mapping[str, int]]:
                    if self.interactive_pending():
                        rep.finish, rep.reason = "preempted", "interactive_pending"
                        return None
                    try:
                        self.gate.require_live(lease)
                        rep.lease_checks += 1
                    except GateRefused as e:
                        rep.finish, rep.reason = "preempted", e.reason
                        return None
                    t0 = self.clock()
                    r = fn()
                    dt = (self.clock() - t0) * 1000.0
                    rep.quanta_ms.append(dt)
                    if self.interactive_pending():
                        rep.quanta_after_interactive += 1  # the one in-flight quantum an arrival may cost
                    if dt > self.limits.quantum_hard_ms:
                        rep.finish, rep.reason = "quantum_overrun", f"{dt:.3f} ms > {self.limits.quantum_hard_ms} ms"
                    return r

                stop = False
                for seg in segs:  # prefill, one segment per microquantum
                    r = quantum(lambda s=seg: self.runtime.start({l: by_id[l].ids for l in s}))
                    if r is None or rep.finish != "completed":
                        stop = True
                        if r is not None:
                            self._take(r, out, last, by_id)
                        break
                    self._take(r, out, last, by_id)
                while not stop:
                    live = [l for l in lanes if len(out[l]) < by_id[l].max_new]
                    if not live:
                        break
                    for i in range(0, len(live), step):
                        chunk = live[i:i + step]
                        r = quantum(lambda c=chunk: self.runtime.step({l: last[l] for l in c}))
                        if r is None:
                            stop = True
                            break
                        self._take(r, out, last, by_id)
                        if rep.finish != "completed":
                            stop = True
                            break
            finally:
                try:
                    self.gate.release(lease)
                except GateRefused:
                    pass  # already revoked: nothing left to release

        rep.outputs = out
        rep.quantum_p99_ms = round(nearest_rank_p99(rep.quanta_ms), 6)
        if reference is not None and rep.finish == "completed":
            rep.greedy_mismatches = sum(1 for r in requests if list(out[r.lane_id]) != list(reference(r))[:r.max_new])
        if self.trace is not None:
            self.trace.stage(TraceStage.LOCAL_BATCH, wall_ms=int(sum(rep.quanta_ms)), local_tokens_in=sum(len(r.ids) for r in requests),
                             local_tokens_out=sum(len(v) for v in out.values()), model_id=self.model_id, cache_hit=False,
                             verdict="pass" if rep.finish == "completed" and not rep.greedy_mismatches else "fail")
        return rep

    @staticmethod
    def _take(r: Mapping[str, int], out: dict, last: dict, by_id: dict) -> None:
        for l, tok in r.items():
            if len(out[l]) < by_id[l].max_new:
                out[l].append(int(tok))
            last[l] = int(tok)

    # -- qualification --------------------------------------------------------------------------------------
    def qualify_shape(self, shape: BatchShape, requests: Sequence[LaneRequest],
                      reference: Callable[[LaneRequest], Sequence[int]]) -> Qualification:
        reasons: list = []
        try:
            rep = self.run(requests, shape, reference)
        except KVPartitionRefused as e:
            return Qualification(shape, False, (e.reason,))
        except ResidencyRefused as e:
            return Qualification(shape, False, (e.reason,))
        except GateRefused as e:
            return Qualification(shape, False, (f"gate:{e.reason}",))
        if rep.finish != "completed":
            reasons.append(rep.finish)
        if rep.quantum_p99_ms > self.limits.quantum_p99_ms:
            reasons.append("quantum_p99")
        if rep.vram_gb > self.limits.vram_gb:
            reasons.append("vram")
        if rep.greedy_mismatches > self.limits.max_greedy_mismatches:
            reasons.append("greedy_mismatch")
        return Qualification(shape, not reasons, tuple(reasons), rep)
