"""Append-only, hash-chained JSONL trace sink and a strict offline reader.

File layout (one JSON object per line):
    {"kind":"header","schema":"engram.trace.v1","trace_id":..,"task_fingerprint":..,"arm":..,"cohort_digest":..,"genesis_sha256":..}
    {"kind":"event","event":{..TraceEvent body..},"event_sha256":..}        (xN, event.prev_sha256 chains)
    {"kind":"final","trace_id":..,"event_count":N,"chain_head_sha256":..,"complete":true,"final_sha256":..}

A trace is written to `<id>.jsonl.open`; `finalize()` appends the final marker, fsyncs, then renames to
`<id>.jsonl`. A reader that finds no final marker, a broken chain, a bad hash or trailing bytes after the
marker raises TraceIntegrityError. Nothing here certifies savings: z0id re-verifies and accounts independently.
"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol, Sequence

from .types import (
    SCHEMA,
    STAGE_VALUES,
    VERDICTS,
    TraceBundle,
    TraceEvent,
    TraceStage,
    final_sha256,
    genesis_sha256,
    is_sha256_hex,
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_INT_FIELDS = ("wall_ms", "local_tokens_in", "local_tokens_out", "frontier_tokens_in", "frontier_tokens_out", "epoch")


class TraceIntegrityError(ValueError):
    """Raised with a stable machine-readable `reason` code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _line(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


def _check_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"{name} must match {_ID_RE.pattern}")


class TraceWriter:
    """One open trace. Not thread-shared; the sink hands out one writer per trace."""

    def __init__(self, header: dict, write: Callable[[str], None], commit: Callable[[], None], clock: Callable[[], str]):
        self._h = header
        self._write = write
        self._commit = commit
        self._clock = clock
        self._events: list[TraceEvent] = []
        self._prev = header["genesis_sha256"]
        self._done = False
        self._lock = threading.Lock()
        self._write(_line(header))

    @property
    def trace_id(self) -> str:
        return self._h["trace_id"]

    def stage(
        self,
        stage: TraceStage | str,
        *,
        wall_ms: int = 0,
        local_tokens_in: int = 0,
        local_tokens_out: int = 0,
        frontier_tokens_in: int = 0,
        frontier_tokens_out: int = 0,
        retry_chain_id: Optional[str] = None,
        model_id: str = "",
        cartridge_set: Sequence[str] = (),
        epoch: int = 0,
        cache_hit: bool = False,
        verdict: Optional[str] = None,
        oracle_digest: Optional[str] = None,
        payload_sha256: Optional[str] = None,
        ts_utc: Optional[str] = None,
    ) -> TraceEvent:
        st = TraceStage(stage)
        vals = dict(wall_ms=wall_ms, local_tokens_in=local_tokens_in, local_tokens_out=local_tokens_out,
                    frontier_tokens_in=frontier_tokens_in, frontier_tokens_out=frontier_tokens_out, epoch=epoch)
        for k in _INT_FIELDS:
            v = vals[k]
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{k} must be a non-negative int")
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        for name, d in (("oracle_digest", oracle_digest), ("payload_sha256", payload_sha256)):
            if d is not None and not is_sha256_hex(d):
                raise ValueError(f"{name} must be 64 lowercase hex chars")
        if isinstance(cartridge_set, str):
            raise ValueError("cartridge_set must be a sequence of ids, not a string")
        with self._lock:
            if self._done:
                raise RuntimeError("trace already finalized")
            seq = len(self._events)
            ev = TraceEvent(
                event_id=f"{self.trace_id}:{seq}", trace_id=self.trace_id, seq=seq, prev_sha256=self._prev,
                stage=st, ts_utc=ts_utc or self._clock(), retry_chain_id=retry_chain_id, model_id=model_id,
                cartridge_set=tuple(cartridge_set), cache_hit=bool(cache_hit), verdict=verdict,
                oracle_digest=oracle_digest, payload_sha256=payload_sha256, **vals,
            )
            self._write(_line({"kind": "event", "event": ev.body(), "event_sha256": ev.event_sha256}))
            self._events.append(ev)
            self._prev = ev.event_sha256
            return ev

    def finalize(self) -> TraceBundle:
        with self._lock:
            if self._done:
                raise RuntimeError("trace already finalized")
            n = len(self._events)
            self._write(_line({
                "kind": "final", "trace_id": self.trace_id, "event_count": n, "chain_head_sha256": self._prev,
                "complete": True, "final_sha256": final_sha256(self.trace_id, n, self._prev),
            }))
            self._commit()
            self._done = True
            return TraceBundle(self.trace_id, self._h["task_fingerprint"], self._h["arm"], self._h["cohort_digest"],
                               tuple(self._events), self._prev, True)


class TraceSink(Protocol):
    def open(self, trace_id: str, task_fingerprint: str, arm: str, cohort_digest: str) -> TraceWriter: ...


def _header(trace_id: str, task_fingerprint: str, arm: str, cohort_digest: str) -> dict:
    _check_id("trace_id", trace_id)
    _check_id("arm", arm)
    for n, v in (("task_fingerprint", task_fingerprint), ("cohort_digest", cohort_digest)):
        if not is_sha256_hex(v):
            raise ValueError(f"{n} must be 64 lowercase hex chars")
    return {"kind": "header", "schema": SCHEMA, "trace_id": trace_id, "task_fingerprint": task_fingerprint,
            "arm": arm, "cohort_digest": cohort_digest,
            "genesis_sha256": genesis_sha256(trace_id, task_fingerprint, arm, cohort_digest)}


class JsonlTraceSink:
    """Directory sink. Each trace is exclusive-create, fsynced per line, renamed into place on finalize."""

    def __init__(self, root: str, clock: Callable[[], str] = _utc_now):
        self.root = root
        self._clock = clock
        os.makedirs(root, exist_ok=True)

    def path_for(self, trace_id: str) -> str:
        _check_id("trace_id", trace_id)
        return os.path.join(self.root, trace_id + ".jsonl")

    def open(self, trace_id: str, task_fingerprint: str, arm: str, cohort_digest: str) -> TraceWriter:
        header = _header(trace_id, task_fingerprint, arm, cohort_digest)
        final = self.path_for(trace_id)
        tmp = final + ".open"
        if os.path.exists(final):
            raise FileExistsError(final)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        f = os.fdopen(fd, "w", encoding="utf-8")

        def write(s: str) -> None:
            f.write(s)
            f.flush()
            os.fsync(f.fileno())

        def commit() -> None:
            f.close()
            os.replace(tmp, final)

        return TraceWriter(header, write, commit, self._clock)


class MemoryTraceSink:
    """In-memory sink for tests; `lines[trace_id]` holds the exact JSONL a file sink would write."""

    def __init__(self, clock: Callable[[], str] = _utc_now):
        self._clock = clock
        self.lines: dict[str, list[str]] = {}

    def open(self, trace_id: str, task_fingerprint: str, arm: str, cohort_digest: str) -> TraceWriter:
        header = _header(trace_id, task_fingerprint, arm, cohort_digest)
        if trace_id in self.lines:
            raise FileExistsError(trace_id)
        buf: list[str] = []
        self.lines[trace_id] = buf
        return TraceWriter(header, buf.append, lambda: None, self._clock)

    def text(self, trace_id: str) -> str:
        return "".join(self.lines[trace_id])


def parse_bundle(text: str, *, require_complete: bool = True) -> TraceBundle:
    """Strictly verify and parse a trace. With require_complete=False a missing final marker yields
    complete=False instead of raising (tamper and chain errors always raise)."""
    raw = text.split("\n")
    if raw and raw[-1] == "":
        raw.pop()
    else:
        if text:
            raise TraceIntegrityError("truncated_line", "file does not end with newline")
    if not raw:
        raise TraceIntegrityError("empty_trace")
    objs = []
    for i, ln in enumerate(raw):
        try:
            o = json.loads(ln)
        except ValueError as e:
            raise TraceIntegrityError("malformed_line", f"line {i + 1}: {e}") from None
        if not isinstance(o, dict) or ln != _line(o)[:-1]:
            raise TraceIntegrityError("non_canonical_line", f"line {i + 1}")
        objs.append(o)

    h = objs[0]
    hkeys = {"kind", "schema", "trace_id", "task_fingerprint", "arm", "cohort_digest", "genesis_sha256"}
    if h.get("kind") != "header" or set(h) != hkeys or h["schema"] != SCHEMA:
        raise TraceIntegrityError("header_invalid")
    gen = genesis_sha256(h["trace_id"], h["task_fingerprint"], h["arm"], h["cohort_digest"])
    if h["genesis_sha256"] != gen:
        raise TraceIntegrityError("genesis_mismatch")

    events: list[TraceEvent] = []
    prev = gen
    final = None
    for i, o in enumerate(objs[1:], start=1):
        if final is not None:
            raise TraceIntegrityError("data_after_final", f"line {i + 1}")
        kind = o.get("kind")
        if kind == "final":
            final = o
            continue
        if kind != "event" or set(o) != {"kind", "event", "event_sha256"}:
            raise TraceIntegrityError("event_invalid", f"line {i + 1}")
        body = o["event"]
        if not isinstance(body, dict) or body.get("stage") not in STAGE_VALUES:
            raise TraceIntegrityError("event_invalid", f"line {i + 1}")
        try:
            ev = TraceEvent.from_body(body)
        except (ValueError, TypeError, KeyError) as e:
            raise TraceIntegrityError("event_invalid", f"line {i + 1}: {e}") from None
        if ev.trace_id != h["trace_id"]:
            raise TraceIntegrityError("trace_id_mismatch", f"seq {ev.seq}")
        if ev.seq != len(events):
            raise TraceIntegrityError("seq_gap", f"expected {len(events)} got {ev.seq}")
        if ev.prev_sha256 != prev:
            raise TraceIntegrityError("chain_prev_mismatch", f"seq {ev.seq}")
        if ev.event_sha256 != o["event_sha256"]:
            raise TraceIntegrityError("event_hash_mismatch", f"seq {ev.seq}")
        events.append(ev)
        prev = ev.event_sha256

    if final is None:
        if require_complete:
            raise TraceIntegrityError("missing_final", "no final marker (truncated or unfinalized)")
        return TraceBundle(h["trace_id"], h["task_fingerprint"], h["arm"], h["cohort_digest"], tuple(events), prev, False)
    if set(final) != {"kind", "trace_id", "event_count", "chain_head_sha256", "complete", "final_sha256"}:
        raise TraceIntegrityError("final_invalid")
    if final["trace_id"] != h["trace_id"] or final["complete"] is not True:
        raise TraceIntegrityError("final_invalid")
    if final["event_count"] != len(events):
        raise TraceIntegrityError("final_count_mismatch")
    if final["chain_head_sha256"] != prev:
        raise TraceIntegrityError("final_head_mismatch")
    if final["final_sha256"] != final_sha256(h["trace_id"], len(events), prev):
        raise TraceIntegrityError("final_hash_mismatch")
    return TraceBundle(h["trace_id"], h["task_fingerprint"], h["arm"], h["cohort_digest"], tuple(events), prev, True)


def read_bundle(path: str, *, require_complete: bool = True) -> TraceBundle:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return parse_bundle(f.read(), require_complete=require_complete)
