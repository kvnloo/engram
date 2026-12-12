"""Deterministic 4-stage retirement cascade (Astra 6.3 PR #4). Pure stdlib.

Order is fixed: L1_A_DETERMINISTIC -> L1_C_LOCAL_DEC -> L1_D_LOCAL_VERIFY -> L1_B_FRONTIER_FALLBACK.
A stage that is not wired is skipped; the frontier fallback is the only stage that spends frontier tokens.

Scoping is a hard key, `(task_class, policy_hash, privacy_tier)` (z0_contract.PartitionKey). A request whose
partition differs from the context's is refused before any stage runs (`ScopeRefused`, fail closed), the exact
cache is keyed by partition scope + prompt digest, and a candidate answer tagged with another partition is
discarded, never served. There is no "compatible partition" rule.

Accounting: `retired_frontier_tokens` is an ESTIMATE (request.baseline_frontier_tokens) credited on exactly one
receipt per retired request, the L1-A hit or the L1-D verified pass. z0id owns the real accounting.
Every attempted stage writes one `engram.trace.v1` event whose `payload_sha256` commits to the full receipt and
whose `retry_chain_id` is the chain id, so attribution survives without extending the trace schema.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional, Sequence

from .trace_sink import TraceWriter
from .types import TraceStage
from .z0_contract import PartitionKey, RetirementReceipt, RetirementRequest


class RetireStage(str, Enum):
    L1_A = "L1_A_DETERMINISTIC"
    L1_C = "L1_C_LOCAL_DEC"
    L1_D = "L1_D_LOCAL_VERIFY"
    L1_B = "L1_B_FRONTIER_FALLBACK"


CASCADE = (RetireStage.L1_A, RetireStage.L1_C, RetireStage.L1_D, RetireStage.L1_B)
TRACE_STAGE = {
    RetireStage.L1_A: TraceStage.L1A_EXACT,
    RetireStage.L1_C: TraceStage.LOCAL_BATCH,
    RetireStage.L1_D: TraceStage.VERIFIER,
    RetireStage.L1_B: TraceStage.FRONTIER_FALLBACK,
}


class ScopeRefused(RuntimeError):
    """The request's partition is not the context's partition. Nothing was run, read or cached."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _h(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


class ScopedExactCache:
    """L1-A exact answers, keyed by (partition scope, prompt digest). Only verified answers are stored."""

    def __init__(self) -> None:
        self._d: dict = {}
        self.hits = self.misses = 0

    def put(self, partition: PartitionKey, prompt_sha256: str, answer: Any) -> None:
        self._d[(partition.scope, prompt_sha256)] = (partition, answer)

    def get(self, partition: PartitionKey, prompt_sha256: str) -> Optional[tuple]:
        e = self._d.get((partition.scope, prompt_sha256))
        if e is None or e[0] != partition:  # belt and braces: tag must equal the key's partition
            self.misses += 1
            return None
        self.hits += 1
        return e

    def __len__(self) -> int:
        return len(self._d)


@dataclass(frozen=True)
class Candidate:
    """What a stage callable returns. `partition` tags the origin; a mismatch is discarded (cross-scope leak)."""

    answer: Any
    partition: PartitionKey
    local_tokens: int = 0
    frontier_tokens: int = 0


@dataclass
class RetirementContext:
    """One bound partition and the stage callables. Any stage may be None (skipped)."""

    partition: PartitionKey
    exact_cache: ScopedExactCache = field(default_factory=ScopedExactCache)
    local_decode: Optional[Callable[[RetirementRequest], Optional[Candidate]]] = None
    verify: Optional[Callable[[RetirementRequest, Candidate], bool]] = None
    frontier: Optional[Callable[[RetirementRequest], Candidate]] = None
    model_id: str = ""
    cartridge_set: Sequence[str] = ()
    epoch: int = 0


@dataclass(frozen=True)
class RetirementDecision:
    request_id: str
    receipts: tuple
    answer: Any
    final: RetirementReceipt

    @property
    def retired_frontier_tokens(self) -> int:
        return sum(r.retired_frontier_tokens for r in self.receipts)

    @property
    def frontier_tokens_spent(self) -> int:
        return sum(r.frontier_tokens_spent for r in self.receipts)

    @property
    def net_frontier_tokens(self) -> int:
        return self.retired_frontier_tokens - self.frontier_tokens_spent


def _attempt_id(req: RetirementRequest, stage: RetireStage, parent: Optional[str]) -> str:
    return "at-" + _h(req.request_id, req.attempt_id, stage.value, parent or "")[:24]


def resolve_retirement(req: RetirementRequest, ctx: RetirementContext, trace: Optional[TraceWriter] = None) -> RetirementDecision:
    if req.partition != ctx.partition:
        raise ScopeRefused("partition_mismatch", f"request {req.partition.scope} != context {ctx.partition.scope}")

    receipts: list = []
    parent = req.parent_attempt_id
    notes: list = []

    def emit(stage: RetireStage, outcome: str, *, retired: int = 0, spent: int = 0, local: int = 0,
             reason: str = "", verdict: Optional[str] = None, cache_hit: bool = False, oracle: Optional[str] = None) -> RetirementReceipt:
        nonlocal parent
        aid = _attempt_id(req, stage, parent)
        rc = RetirementReceipt(
            request_id=req.request_id, attempt_id=aid, parent_attempt_id=parent, retry_chain_id=req.retry_chain_id,
            stage=stage.value, outcome=outcome, partition=req.partition, retired_frontier_tokens=retired,
            frontier_tokens_spent=spent, local_tokens=local, basis="estimate", reason=reason)
        if trace is not None:
            trace.stage(
                TRACE_STAGE[stage], local_tokens_out=local, frontier_tokens_out=spent, retry_chain_id=req.retry_chain_id,
                model_id=ctx.model_id, cartridge_set=tuple(ctx.cartridge_set), epoch=ctx.epoch, cache_hit=cache_hit,
                verdict=verdict, oracle_digest=oracle, payload_sha256=rc.sha256())
        receipts.append(rc)
        parent = aid
        return rc

    def accept(c: Optional[Candidate], stage: RetireStage) -> Optional[Candidate]:
        if c is None:
            return None
        if c.partition != req.partition:
            notes.append(f"{stage.value}:cross_scope_candidate_discarded")
            return None
        return c

    def done(answer: Any) -> RetirementDecision:
        return RetirementDecision(req.request_id, tuple(receipts), answer, receipts[-1])

    # A side-effectful request is never replayed from cache nor retired locally: straight to the frontier.
    if not req.side_effectful:
        # L1_A: exact deterministic hit inside the partition
        hit = ctx.exact_cache.get(req.partition, req.prompt_sha256)
        if hit is not None:
            emit(RetireStage.L1_A, "retired", retired=req.baseline_frontier_tokens, cache_hit=True, verdict="pass",
                 reason="exact_hit")
            return done(hit[1])
        # L1_C: local decode, then L1_D: independent local verification
        if ctx.local_decode is not None:
            cand = accept(ctx.local_decode(req), RetireStage.L1_C)
            if cand is not None:
                emit(RetireStage.L1_C, "escalated", local=cand.local_tokens, reason="candidate_produced")
                if ctx.verify is not None:
                    ok = bool(ctx.verify(req, cand))
                    oracle = _h("verify", req.prompt_sha256, repr(cand.answer))
                    if ok:
                        emit(RetireStage.L1_D, "retired", retired=req.baseline_frontier_tokens, verdict="pass", oracle=oracle,
                             reason="verified_local")
                        ctx.exact_cache.put(req.partition, req.prompt_sha256, cand.answer)
                        return done(cand.answer)
                    emit(RetireStage.L1_D, "escalated", verdict="fail", oracle=oracle, reason="verification_failed")
                else:
                    emit(RetireStage.L1_D, "escalated", verdict="unknown", reason="no_verifier")
            elif ctx.local_decode is not None and notes:
                emit(RetireStage.L1_C, "escalated", reason=";".join(notes))
    else:
        notes.append("side_effectful")

    # L1_B: frontier fallback (the only stage that spends frontier tokens)
    if ctx.frontier is None:
        emit(RetireStage.L1_B, "refused", reason=";".join(notes + ["no_frontier"]))
        return done(None)
    fc = ctx.frontier(req)
    if fc.partition != req.partition:
        emit(RetireStage.L1_B, "refused", reason="cross_scope_frontier_discarded")
        return done(None)
    emit(RetireStage.L1_B, "escalated", spent=fc.frontier_tokens, local=fc.local_tokens, reason=";".join(notes) or "fallback")
    return done(fc.answer)
