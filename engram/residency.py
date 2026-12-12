"""Unified-memory residency accounting. Admission is fail-closed: if the manifest cannot prove the whole
resident set fits under the cap, the request is refused (never "try and see" on a shared GPU).

    M_total = W_dense + W_PLE + W_cartridges + sum(KV + Conv) + prefix_cache + spec_rollback + arenas + reserve
    M_total <= cap (18.0 GiB default)

Pure stdlib; layouts are duck-typed: anything with `stream_bytes(context_len) -> int` (the conv + KV bytes of
ONE stream after `context_len` tokens), e.g. engram.mlx.state.HybridStateLayout.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Protocol

GiB = 1024 ** 3
DEFAULT_CAP_BYTES = 18 * GiB


class StreamLayout(Protocol):
    def stream_bytes(self, context_len: int) -> int: ...


class ResidencyRefused(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _gib(x: int) -> float:
    return round(x / GiB, 4)


@dataclass(frozen=True)
class StateLayoutManifest:
    """All sizes in bytes. Defaults: pure-Q4 g64 dense (~1.043 GiB) + Q4 PLE tables (~1.59 GiB)."""

    w_dense: int = int(1.043 * GiB)
    w_ple: int = int(1.59 * GiB)
    w_cartridges: int = 0
    prefix_cache: int = 2 * GiB  # must be >= the PrefixStateCache byte budget
    spec_rollback: int = 512 * 1024 ** 2
    arenas: int = 1 * GiB  # Metal scratch / compile arenas
    reserve: int = 1 * GiB
    cap: int = DEFAULT_CAP_BYTES

    def __post_init__(self) -> None:
        for name in ("w_dense", "w_ple", "w_cartridges", "prefix_cache", "spec_rollback", "arenas", "reserve", "cap"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{name} must be a non-negative int of bytes")
        if self.cap > DEFAULT_CAP_BYTES:
            raise ValueError("cap may not exceed the 18 GiB hard ceiling")

    @property
    def fixed_bytes(self) -> int:
        return self.w_dense + self.w_ple + self.w_cartridges + self.prefix_cache + self.spec_rollback + self.arenas + self.reserve

    @property
    def state_room_bytes(self) -> int:
        """Bytes left for live KV + conv state; negative means the fixed set alone already overflows."""
        return self.cap - self.fixed_bytes

    def with_cartridges(self, nbytes: int) -> "StateLayoutManifest":
        return replace(self, w_cartridges=nbytes)

    def m_total(self, layout: StreamLayout, batch: int, context_len: int) -> int:
        return self.fixed_bytes + self._state(layout, batch, context_len)

    @staticmethod
    def _state(layout: StreamLayout, batch: int, context_len: int) -> int:
        if batch < 1 or context_len < 1:
            raise ValueError("batch and context_len must be >= 1")
        return batch * layout.stream_bytes(context_len)

    def breakdown(self, layout: StreamLayout, batch: int, context_len: int) -> dict:
        state = self._state(layout, batch, context_len)
        return {
            "w_dense_gib": _gib(self.w_dense), "w_ple_gib": _gib(self.w_ple), "w_cartridges_gib": _gib(self.w_cartridges),
            "kv_conv_gib": _gib(state), "prefix_cache_gib": _gib(self.prefix_cache), "spec_rollback_gib": _gib(self.spec_rollback),
            "arenas_gib": _gib(self.arenas), "reserve_gib": _gib(self.reserve), "m_total_gib": _gib(self.fixed_bytes + state),
            "cap_gib": _gib(self.cap), "batch": batch, "context_len": context_len,
        }

    def max_safe_batch(self, layout: StreamLayout, context_len: int, *, already_reserved: int = 0) -> int:
        """Largest B such that M_total <= cap (0 when even one stream does not fit)."""
        per = layout.stream_bytes(context_len)
        if per <= 0:
            raise ValueError("layout reported non-positive stream bytes")
        room = self.state_room_bytes - already_reserved
        return max(0, room // per)

    def check(self, layout: StreamLayout, batch: int, context_len: int, *, already_reserved: int = 0) -> dict:
        state = self._state(layout, batch, context_len)
        if self.fixed_bytes + already_reserved + state > self.cap:
            safe = self.max_safe_batch(layout, context_len, already_reserved=already_reserved)
            raise ResidencyRefused(
                "over_cap", f"B={batch}@{context_len} needs {_gib(self.fixed_bytes + already_reserved + state)} GiB > "
                            f"{_gib(self.cap)} GiB cap; max safe B={safe}")
        return self.breakdown(layout, batch, context_len)


@dataclass
class Reservation:
    """Context manager: holds `nbytes` of state room until released (idempotent)."""

    manager: "ResidencyManager"
    nbytes: int
    batch: int
    context_len: int
    breakdown: dict
    released: bool = False

    def release(self) -> None:
        self.manager._release(self)

    def __enter__(self) -> "Reservation":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class ResidencyManager:
    """Thread-safe admission against a manifest; tracks the live state bytes already promised."""

    def __init__(self, manifest: StateLayoutManifest, layout: StreamLayout):
        self.manifest = manifest
        self.layout = layout
        self._reserved = 0
        self._lock = threading.Lock()
        self.refusals = 0

    @property
    def reserved_bytes(self) -> int:
        return self._reserved

    def max_safe_batch(self, context_len: int) -> int:
        with self._lock:
            return self.manifest.max_safe_batch(self.layout, context_len, already_reserved=self._reserved)

    def admit(self, batch: int, context_len: int) -> Reservation:
        with self._lock:
            try:
                bd = self.manifest.check(self.layout, batch, context_len, already_reserved=self._reserved)
            except ResidencyRefused:
                self.refusals += 1
                raise
            n = batch * self.layout.stream_bytes(context_len)
            self._reserved += n
            return Reservation(self, n, batch, context_len, bd)

    def _release(self, r: Reservation) -> None:
        with self._lock:
            if not r.released:
                r.released = True
                self._reserved -= r.nbytes
