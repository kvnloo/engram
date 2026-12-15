"""Lease-gated adapters for the standalone `kvnloo/lfm3-mlx` backend (PLE-free LFM3 / voltron-1.3-mini).

Neither `mlx` nor `lfm3_mlx` is imported at module level; they are imported ONLY inside `load()`, after verifying
a granted `batch` lease. Set `LFM3_MLX_SRC` if running against an uninstalled local checkout of `lfm3-mlx`.
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Mapping, Optional, Sequence

from ..gate_client import Lease

REQUIRED_BITS = 4
REQUIRED_GS = 64


def lfm3_mlx_src_dir() -> str:
    return os.environ.get("LFM3_MLX_SRC", "")


def _import_lfm3_model(src_dir: Optional[str] = None) -> Any:
    src = src_dir or lfm3_mlx_src_dir()
    if src and src not in sys.path:
        sys.path.insert(0, src)
    try:
        return importlib.import_module("lfm3_mlx.model")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "lfm3_mlx is not installed; install `kvnloo/lfm3-mlx` or set LFM3_MLX_SRC to its checkout"
        ) from exc


def _require_batch_lease(lease: Optional[Lease], label: str) -> None:
    if lease is None or getattr(lease, "role", None) != "batch":
        raise PermissionError(f"{label} requires a granted batch lease")


class Lfm3DecAdapter:
    """Single-stream (B=1) lease-gated adapter delegating to `lfm3_mlx.model.Dec13Adapter`."""

    model_id = "voltron-1.3-mini-lfm3-v13"

    def __init__(self, inner: Any):
        self.inner = inner

    @classmethod
    def load(
        cls,
        lease: Lease,
        *,
        snap_dir: str,
        src_dir: Optional[str] = None,
        bits: int = REQUIRED_BITS,
        gs: int = REQUIRED_GS,
        maxT: int = 1280,
        fuse: Sequence[str] = ("sconv", "attn"),
        q3_w2: bool = False,
    ) -> "Lfm3DecAdapter":
        _require_batch_lease(lease, "Lfm3DecAdapter.load")
        if (bits, gs) != (REQUIRED_BITS, REQUIRED_GS):
            raise ValueError(f"only pure Q4 g64 is supported by default (got bits={bits} gs={gs})")
        if not snap_dir:
            raise ValueError("snap_dir is required")
        mod = _import_lfm3_model(src_dir)
        inner = mod.Dec13Adapter.load(lease, snap_dir=snap_dir, maxT=maxT, fuse=tuple(fuse), bits=bits, gs=gs, q3_w2=q3_w2)
        return cls(inner)

    def start(self, ids: Sequence[int]) -> int:
        return int(self.inner.start(ids))

    def step(self, tok: int) -> int:
        return int(self.inner.step(int(tok)))

    def bind(self, cartridge_set: tuple, epoch: int) -> None:
        self.inner.bind(cartridge_set, epoch)

    def snapshot(self) -> dict:
        return self.inner.snapshot()

    def restore(self, payload: dict) -> None:
        self.inner.restore(payload)


class Lfm3BDecAdapter:
    """Lane-indexed batched (B=1..64) lease-gated adapter delegating to `lfm3_mlx.model.BDec13Adapter`."""

    model_id = "voltron-1.3-mini-lfm3-v13-bdec"

    def __init__(self, inner: Any):
        self.inner = inner

    @classmethod
    def load(
        cls,
        lease: Lease,
        *,
        snap_dir: str,
        src_dir: Optional[str] = None,
        bits: int = REQUIRED_BITS,
        gs: int = REQUIRED_GS,
        maxT: int = 1280,
        fuse: Sequence[str] = ("sconv", "attn"),
        q3_w2: bool = False,
    ) -> "Lfm3BDecAdapter":
        _require_batch_lease(lease, "Lfm3BDecAdapter.load")
        if (bits, gs) != (REQUIRED_BITS, REQUIRED_GS):
            raise ValueError(f"only pure Q4 g64 is supported by default (got bits={bits} gs={gs})")
        if not snap_dir:
            raise ValueError("snap_dir is required")
        mod = _import_lfm3_model(src_dir)
        inner = mod.BDec13Adapter.load(lease, snap_dir=snap_dir, maxT=maxT, fuse=tuple(fuse), bits=bits, gs=gs, q3_w2=q3_w2)
        return cls(inner)

    def start(self, prompts: Mapping[str, Sequence[int]]) -> dict[str, int]:
        return {lane: int(tok) for lane, tok in self.inner.start(prompts).items()}

    def step(self, tokens: Mapping[str, int]) -> dict[str, int]:
        return {lane: int(tok) for lane, tok in self.inner.step(tokens).items()}

    def snapshot(self, lane: str) -> Any:
        return self.inner.snapshot(lane)

    def restore(self, lane: str, payload: Any) -> None:
        self.inner.restore(lane, payload)
