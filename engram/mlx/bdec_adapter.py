"""Lane-indexed batch runtime for the scheduler (Astra 6.3 PR #5). No `mlx` import at module level.

`LaneBatchRuntime` adapts per-lane single-stream runtimes (anything with start(ids)->tok / step(tok)->tok, e.g.
DecAdapter or the test fake) to the scheduler's BatchRuntime protocol, so segment-stepping, preemption and parity
are testable on CPU. `BDecAdapter.load` is the live batched-decoder entry point: it requires a granted batch lease
and is intentionally unimplemented here, because the batched Dec API has not been verified against a live build
(no GPU is touched by this change).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from ..gate_client import Lease


class LaneBatchRuntime:
    """One independent runtime per lane; `start`/`step` advance only the lanes they are given."""

    def __init__(self, lane_factory: Callable[[str], Any]):
        self._factory = lane_factory
        self._lanes: dict = {}

    def start(self, prompts: Mapping[str, Sequence[int]]) -> dict:
        out = {}
        for lane, ids in prompts.items():
            rt = self._lanes[lane] = self._factory(lane)
            out[lane] = int(rt.start(list(ids)))
        return out

    def step(self, tokens: Mapping[str, int]) -> dict:
        return {lane: int(self._lanes[lane].step(tok)) for lane, tok in tokens.items()}

    def snapshot(self, lane: str) -> Any:
        return self._lanes[lane].snapshot()

    def restore(self, lane: str, payload: Any) -> None:
        self._lanes[lane].restore(payload)

    def lane(self, lane: str) -> Any:
        return self._lanes[lane]


class BDecAdapter:
    model_id = "voltron-lfm3-q4g64-bdec"

    @classmethod
    def load(cls, lease: Lease, *, snap_dir: str | None = None, **kwargs: Any) -> Any:
        if lease is None or lease.role != "batch":
            raise PermissionError("BDecAdapter.load requires a granted batch lease")
        if snap_dir:
            from .lfm3_adapter import Lfm3BDecAdapter

            return Lfm3BDecAdapter.load(lease, snap_dir=snap_dir, **kwargs)
        raise NotImplementedError("pass snap_dir to load via lfm3-mlx, or qualify legacy batched Dec on hardware behind the gate")
