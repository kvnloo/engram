"""Hybrid (ShortConv + GQA attention) per-stream state accounting and the snapshot/restore/fork contract.

No `mlx` import here (or anywhere at module level in this package): CPU CI imports this cleanly.
Conv state is a rolling (K-1)-row summary, valid only at the exact token position it was captured; KV could
be sliced shorter but is snapshotted at the same exact boundary so both halves stay consistent.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Protocol

from ..prefix_cache import BF16, HybridLayout


@dataclass(frozen=True)
class HybridStateLayout:
    """Byte accounting for one stream of a conv+attention hybrid. Wraps `HybridLayout`'s config."""

    layout: HybridLayout

    @property
    def signature(self) -> str:
        return self.layout.signature()

    def conv_bytes(self) -> int:
        lay = self.layout
        n_conv = sum(1 for t in lay.layer_types if t == "conv" or t.startswith("conv+"))
        conv_ch = lay.conv_width_channels if lay.conv_width_channels is not None else lay.hidden_size
        return n_conv * (lay.conv_L_cache - 1) * conv_ch * lay.conv_dtype_bytes

    def kv_bytes(self, context_len: int) -> int:
        lay = self.layout
        per_tok = 2 * lay.num_kv_heads * lay.head_dim * BF16  # K and V: 2*Hkv*Dhead per token per layer
        total = 0
        for t in lay.layer_types:
            if t in ("full_attention", "conv+full_attention"):
                total += per_tok * context_len
            elif t in ("sliding_attention", "conv+sliding_attention"):
                total += per_tok * min(context_len, lay.sliding_window)  # L_eff = min(L, window)
        return total

    def stream_bytes(self, context_len: int) -> int:
        return self.conv_bytes() + self.kv_bytes(context_len)

    def batch_bytes(self, batch: int, context_len: int) -> int:
        return batch * self.stream_bytes(context_len)


@dataclass(frozen=True)
class Snapshot:
    """Exact-boundary state after `n_tokens`. `payload` is runtime-native and opaque to the engine."""

    n_tokens: int
    nbytes: int
    next_token: int  # greedy token the runtime produced right after this boundary
    payload: Any
    layout_sig: str


class StateRuntime(Protocol):
    def snapshot(self) -> Any: ...
    def restore(self, payload: Any) -> None: ...


def fork(snap: Snapshot, n: int = 1) -> list[Snapshot]:
    """n independent copies (speculative branches / beam rollouts must never share mutable state)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return [Snapshot(snap.n_tokens, snap.nbytes, snap.next_token, copy.deepcopy(snap.payload), snap.layout_sig) for _ in range(n)]


LFM3_V13_LAYER_TYPES: tuple[str, ...] = (
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
)


def lfm3_v13_layout() -> HybridStateLayout:
    """PLE-free 24-layer LFM3 hybrid layout (13 ShortConv k=7, 5 sliding w=256, 6 full attn)."""
    return HybridStateLayout(
        HybridLayout(
            layer_types=LFM3_V13_LAYER_TYPES,
            conv_L_cache=7,
            hidden_size=2048,
            num_kv_heads=4,
            head_dim=128,
            sliding_window=256,
        )
    )
