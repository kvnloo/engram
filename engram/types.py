"""Wire types for engram's Trace Zero receipts. Pure stdlib, frozen, JSON-stable.

A trace is one task executed by one arm. Every stage engram runs (cache probes, local decode,
verifier, frontier fallback) appends one TraceEvent. Events are hash-chained so z0id can reject
tampering, truncation and reordering offline. engram only *reports*; z0id owns accounting.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any, Optional

SCHEMA = "engram.trace.v1"
DOMAIN_GENESIS = "z0id.engram.genesis.v1"
DOMAIN_EVENT = "z0id.engram.event.v1"
DOMAIN_FINAL = "z0id.engram.final.v1"
SHA256_HEX_LEN = 64


class TraceStage(str, Enum):
    L1A_EXACT = "l1a_exact"
    L1C_CHAMPION = "l1c_champion"
    L1D_ROUTER = "l1d_router"
    L1B_PREFIX = "l1b_prefix"
    LOCAL_REFLEX = "local_reflex"
    LOCAL_SPEC = "local_spec"
    LOCAL_BATCH = "local_batch"
    VERIFIER = "verifier"
    FRONTIER_FALLBACK = "frontier_fallback"


LOCAL_STAGES = frozenset({TraceStage.LOCAL_REFLEX, TraceStage.LOCAL_SPEC, TraceStage.LOCAL_BATCH})
STAGE_VALUES = frozenset(s.value for s in TraceStage)
VERDICTS = frozenset({"pass", "fail", "unknown"})


def canonical_json(value: Any) -> bytes:
    """Same canonical form z0id uses: sorted keys, no spaces, UTF-8, no NaN."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def domain_hash(domain: str, value: Any) -> str:
    """sha256 over `domain NUL canonical-json`; distinct domains can never collide."""
    return hashlib.sha256(domain.encode("utf-8") + b"\x00" + canonical_json(value)).hexdigest()


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LEN and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class TraceEvent:
    event_id: str
    trace_id: str
    seq: int
    prev_sha256: str
    stage: TraceStage
    ts_utc: str
    wall_ms: int
    local_tokens_in: int = 0
    local_tokens_out: int = 0
    frontier_tokens_in: int = 0
    frontier_tokens_out: int = 0
    retry_chain_id: Optional[str] = None
    model_id: str = ""
    cartridge_set: tuple[str, ...] = ()  # ordered: [a, b] and [b, a] are different compositions
    epoch: int = 0
    cache_hit: bool = False
    verdict: Optional[str] = None
    oracle_digest: Optional[str] = None
    payload_sha256: Optional[str] = None

    def body(self) -> dict[str, Any]:
        d = asdict(self)
        d["stage"] = self.stage.value
        d["cartridge_set"] = list(self.cartridge_set)
        return d

    @property
    def event_sha256(self) -> str:
        return domain_hash(DOMAIN_EVENT, self.body())

    @classmethod
    def from_body(cls, body: dict[str, Any]) -> "TraceEvent":
        names = {f.name for f in fields(cls)}
        if set(body) != names:
            raise ValueError(f"event keys mismatch: {sorted(set(body) ^ names)}")
        kw = dict(body)
        kw["stage"] = TraceStage(kw["stage"])
        kw["cartridge_set"] = tuple(kw["cartridge_set"])
        return cls(**kw)

    @property
    def frontier_tokens(self) -> int:
        return self.frontier_tokens_in + self.frontier_tokens_out

    @property
    def local_tokens(self) -> int:
        return self.local_tokens_in + self.local_tokens_out


@dataclass(frozen=True)
class TraceBundle:
    trace_id: str
    task_fingerprint: str
    arm: str
    cohort_digest: str
    events: tuple[TraceEvent, ...] = field(default=())
    chain_head_sha256: str = ""
    complete: bool = False

    def frontier_tokens(self) -> int:
        return sum(e.frontier_tokens for e in self.events)

    def local_tokens(self) -> int:
        return sum(e.local_tokens for e in self.events)


def genesis_sha256(trace_id: str, task_fingerprint: str, arm: str, cohort_digest: str) -> str:
    return domain_hash(
        DOMAIN_GENESIS,
        {"trace_id": trace_id, "task_fingerprint": task_fingerprint, "arm": arm, "cohort_digest": cohort_digest},
    )


def final_sha256(trace_id: str, event_count: int, chain_head_sha256: str) -> str:
    return domain_hash(DOMAIN_FINAL, {"trace_id": trace_id, "event_count": event_count, "chain_head_sha256": chain_head_sha256})
