"""Adapter over the compiled pure-Q4 `Dec` engine from voltron_mlx_fast (read-only dependency).

`mlx` and the voltron sources are imported ONLY inside `load()`, which requires a live batch Lease so no weight
ever reaches the GPU without a broker grant. Pure Q4 only (bits=4, gs=64): Q3 is rejected, not silently used.
Snapshot/restore mirror Dec.start's state: (off, kv, conv state, PLE hist, PLE conv state).
Live behaviour is verified by benchmarks/dec_parity.py (guarded); CPU CI exercises the engine through a fake.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Optional, Sequence

from ..gate_client import Lease

REQUIRED_BITS = 4
REQUIRED_GS = 64


def mlx_src_dir() -> str:
    return os.environ.get("ENGRAM_MLX_SRC") or os.environ.get("VOLTRON_MLX_SRC", "")


class DecAdapter:
    model_id = "voltron-lfm3-q4g64-dec"

    def __init__(self, mx: Any, dec: Any, model: Any):
        self.mx, self.dec, self.model = mx, dec, model

    @classmethod
    def load(cls, lease: Lease, *, src_dir: Optional[str] = None, bits: int = REQUIRED_BITS, gs: int = REQUIRED_GS,
             maxT: int = 1280, fuse: Sequence[str] = ()) -> "DecAdapter":
        if lease is None or lease.role != "batch":
            raise PermissionError("DecAdapter.load requires a granted batch lease")
        if (bits, gs) != (REQUIRED_BITS, REQUIRED_GS):
            raise ValueError(f"only pure Q4 g64 is supported (got bits={bits} gs={gs}); Q3 is not allowed")
        src = src_dir or mlx_src_dir()
        if not src:
            raise RuntimeError("set ENGRAM_MLX_SRC to voltron_mlx_fast/src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import mlx.core as mx  # noqa: PLC0415
        import fast  # noqa: PLC0415
        import run_cfg  # noqa: PLC0415

        cfg = run_cfg.parse([f"bits={bits}", f"gs={gs}", f"maxT={maxT}"])
        cfg["maxT"] = maxT
        cfg["fuse"] = ""
        model, ples = run_cfg.build_model(cfg)
        dec = fast.Dec(model, ples, maxT=maxT, fuse=set(fuse))
        return cls(mx, dec, model)

    # -- greedy decode -------------------------------------------------------------------------------------
    def _argmax(self, logits: Any) -> int:
        t = self.mx.argmax(logits[:, -1, :], axis=-1)
        self.mx.eval(t)
        return int(t.item())

    def start(self, ids: Sequence[int]) -> int:
        return self._argmax(self.dec.start(list(ids)))

    def step(self, tok: int) -> int:
        return self._argmax(self.dec.step(self.mx.array([[int(tok)]], dtype=self.mx.int32)))

    def bind(self, cartridge_set: tuple, epoch: int) -> None:
        if cartridge_set:
            raise NotImplementedError("cartridge composition is not wired into Dec yet; refusing rather than ignoring it")

    # -- exact-boundary snapshot / restore -----------------------------------------------------------------
    def snapshot(self) -> dict:
        mx, d = self.mx, self.dec
        n = d.off
        kv = [(mx.array(k[:, :, :n, :]), mx.array(v[:, :, :n, :])) for k, v in d.kv]
        cs = [mx.array(c) for c in d.cs]
        ph = [mx.array(h) for h in d.ph]
        pc = [mx.array(c) for c in d.pc]
        mx.eval([t for pair in kv for t in pair] + cs + ph + pc)
        return {"n": n, "kv": kv, "cs": cs, "ph": ph, "pc": pc}

    def restore(self, payload: dict) -> None:
        mx, d = self.mx, self.dec
        fresh = self.model.new_cache(1)
        kv = []
        for (k, v), i in zip(payload["kv"], d.attn_ids):
            kb, vb = fresh["layers"][i]
            kb[:, :, : payload["n"], :] = k
            vb[:, :, : payload["n"], :] = v
            kv.append((kb, vb))
        d.kv = kv
        d.cs = [mx.array(c) for c in payload["cs"]]
        d.ph = [mx.array(h) for h in payload["ph"]]
        d.pc = [mx.array(c) for c in payload["pc"]]
        d.off = payload["n"]
