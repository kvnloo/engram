"""Lease-gated, residency-checked, trace-emitting local decode engine.

Every `generate()` goes through, in order: ResidencyManager.admit (fail closed over 18 GiB) -> GateClient lease
(fail closed: no broker / not `grant` / MLX_DSPARK_FORCE_SMALL_M) -> runtime (lazily built only after the grant)
-> lease re-validation each quantum (revoked => stop, finish_reason "preempted") -> one TraceWriter stage that
charges the local tokens actually computed, including failed or preempted attempts.

The runtime is anything with `start(ids)->tok`, `step(tok)->tok` (greedy next token ids), optional
`snapshot()/restore(payload)` and `bind(cartridge_set, epoch)`. `DecAdapter` is the live one; tests use a
deterministic CPU fake. Nothing here imports mlx.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence

from ..gate_client import GateClient, GateRefused, Lease
from ..prefix_cache import HybridState, PrefixStateCache, prefix_hash
from ..residency import ResidencyManager
from ..trace_sink import TraceWriter
from ..types import TraceStage
from .state import Snapshot


class Runtime(Protocol):
    def start(self, ids: Sequence[int]) -> int: ...
    def step(self, tok: int) -> int: ...


def cartridge_key(cartridge_set: Sequence[str], epoch: int) -> str:
    """Cache namespace for a composition. ORDER and epoch are part of identity: [a,b]@1 != [b,a]@1 != [a,b]@2."""
    return hashlib.sha256(json.dumps([list(cartridge_set), int(epoch)], separators=(",", ":")).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class GenerateResult:
    tokens: tuple[int, ...]
    prompt_tokens: int
    prefix_hit_tokens: int
    finish_reason: str  # stop | length | preempted
    cache_key: str
    lease_epoch: int


class MLXEngine:
    def __init__(
        self,
        runtime: "Runtime | Callable[[Lease], Runtime]",
        gate: GateClient,
        residency: ResidencyManager,
        *,
        model_id: str,
        prefix_cache: Optional[PrefixStateCache] = None,
        eos_id: Optional[int] = None,
        quantum_tokens: int = 16,
        expect_gb: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if prefix_cache is not None and prefix_cache.budget > residency.manifest.prefix_cache:
            raise ValueError("prefix cache budget exceeds the manifest's prefix_cache allocation")
        if quantum_tokens < 1:
            raise ValueError("quantum_tokens must be >= 1")
        is_runtime = hasattr(runtime, "start") and hasattr(runtime, "step")
        self._factory = None if is_runtime else runtime
        self._runtime: Optional[Runtime] = runtime if is_runtime else None  # type: ignore[assignment]
        self.gate, self.residency, self.prefix_cache = gate, residency, prefix_cache
        self.model_id, self.eos_id = model_id, eos_id
        self.quantum_tokens, self.expect_gb, self.clock = quantum_tokens, expect_gb, clock

    def _rt(self, lease: Lease) -> Runtime:
        if self._runtime is None:  # weights are built only after the broker granted a lease
            self._runtime = self._factory(lease)  # type: ignore[misc]
        return self._runtime

    def generate(
        self,
        prompt_ids: Sequence[int],
        trace: TraceWriter,
        *,
        max_new_tokens: int,
        cartridge_set: Sequence[str] = (),
        epoch: int = 0,
        retry_chain_id: Optional[str] = None,
        stage: TraceStage = TraceStage.LOCAL_BATCH,
        quantum_ms: int = 0,
    ) -> GenerateResult:
        ids = [int(t) for t in prompt_ids]
        if not ids or max_new_tokens < 1:
            raise ValueError("need a non-empty prompt and max_new_tokens >= 1")
        ckey = cartridge_key(cartridge_set, epoch)
        reservation = self.residency.admit(1, len(ids) + max_new_tokens)  # ResidencyRefused -> nothing else touched
        lease: Optional[Lease] = None
        acquired = False
        out: list[int] = []
        hit = 0
        computed_in = len(ids)
        finish, failed = "length", False
        t0 = self.clock()
        try:
            lease = self.gate.acquire("batch", self.expect_gb, quantum_ms)  # GateRefused -> caller escalates
            acquired = True
            rt = self._rt(lease)
            if hasattr(rt, "bind"):
                rt.bind(tuple(cartridge_set), epoch)
            tok, hit = self._prefill(rt, ids, ckey)
            computed_in = len(ids) - hit
            steps = 0
            while True:
                if self.eos_id is not None and tok == self.eos_id:
                    finish = "stop"
                    break
                out.append(tok)
                if len(out) >= max_new_tokens:
                    finish = "length"
                    break
                steps += 1
                if steps % self.quantum_tokens == 0:
                    try:
                        lease = self.gate.require_live(lease)
                    except GateRefused:
                        finish, lease = "preempted", None  # revoked/expired: never touch the GPU again
                        break
                tok = rt.step(tok)
        except BaseException:
            failed = True
            raise
        finally:
            if lease is not None:
                try:
                    self.gate.release(lease)
                except GateRefused:
                    pass  # already revoked/expired: nothing to give back
            reservation.release()
            if acquired:  # a refused gate computed nothing, so there is nothing to charge
                trace.stage(
                    stage, wall_ms=max(0, int(round((self.clock() - t0) * 1000))), local_tokens_in=computed_in,
                    local_tokens_out=len(out), retry_chain_id=retry_chain_id, model_id=self.model_id,
                    cartridge_set=tuple(cartridge_set), epoch=epoch, cache_hit=hit > 0,
                    verdict="fail" if failed else None,
                    payload_sha256=prefix_hash(out) if out else None,
                )
        return GenerateResult(tuple(out), len(ids), hit, finish, ckey, lease.epoch if lease else -1)

    def _prefill(self, rt: Any, ids: list[int], ckey: str) -> tuple[int, int]:
        pc = self.prefix_cache
        can_snap = pc is not None and hasattr(rt, "snapshot") and hasattr(rt, "restore")
        if can_snap:
            found = pc.get_longest(self.model_id, ckey, ids)
            if found is not None:
                n, st = found
                snap: Snapshot = st.meta["snapshot"]
                rt.restore(snap.payload)
                tok = snap.next_token
                for t in ids[n:]:  # feed the uncached suffix one token at a time
                    tok = rt.step(t)
                return tok, n
        tok = rt.start(ids)
        if can_snap:
            nbytes = self.residency.layout.stream_bytes(len(ids))
            snap = Snapshot(len(ids), nbytes, tok, rt.snapshot(), "")
            pc.put(self.model_id, ckey, ids, HybridState(len(ids), nbytes, meta={"snapshot": snap}))
        return tok, 0
