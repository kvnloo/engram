"""L1-A: exact + normalized response cache (SQLite WAL, stdlib only).

Key = sha256 over (model_id, cartridge_id, privacy_tier, normalized_messages, temperature==0, tools_sha256).
Two lookups per request: EXACT (raw messages) then NORMALIZED (whitespace/role-case folded). Only
deterministic (temperature == 0) requests are ever cached. TTL + LRU byte cap enforced on every put.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

TIERS = ("airgap", "standard")
_WS = re.compile(r"\s+")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _content_text(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):  # OpenAI content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return "" if c is None else str(c)


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Fold role case, collapse whitespace, drop empty system turns. Tool-call payloads kept verbatim."""
    out = []
    for m in messages:
        role = str(m.get("role", "")).strip().lower()
        text = _WS.sub(" ", _content_text(m.get("content"))).strip()
        if role == "system" and not text:
            continue
        item: dict = {"role": role, "content": text}
        for k in ("tool_calls", "tool_call_id", "name"):
            if m.get(k) is not None:
                item[k] = m[k]
        out.append(item)
    return out


def raw_messages(messages: list[dict]) -> list[dict]:
    return [
        {
            "role": m.get("role"),
            "content": _content_text(m.get("content")),
            **{k: m[k] for k in ("tool_calls", "tool_call_id", "name") if m.get(k) is not None},
        }
        for m in messages
    ]


def tools_sha256(tools: Optional[list]) -> str:
    return _sha(tools or [])


def make_keys(
    model_id: str,
    cartridge_id: str,
    tier: str,
    messages: list[dict],
    tools: Optional[list],
) -> tuple[str, str]:
    """(exact_key, normalized_key). temp==0 is implied: callers never build keys for temp != 0."""
    base = {"m": model_id, "c": cartridge_id, "t": tier, "z": True, "tools": tools_sha256(tools)}
    return (
        _sha({**base, "msgs": raw_messages(messages), "mode": "exact"}),
        _sha({**base, "msgs": normalize_messages(messages), "mode": "norm"}),
    )


def cacheable(temperature: Optional[float]) -> bool:
    return temperature is not None and float(temperature) == 0.0


class CacheStore:
    def __init__(
        self,
        path: str = ":memory:",
        max_bytes: int = 256 * 1024 * 1024,
        ttl_s: float = 7 * 86400,
        clock: Callable[[], float] = time.time,
    ):
        self.path, self.max_bytes, self.ttl_s, self.clock = path, max_bytes, ttl_s, clock
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(
            """
        CREATE TABLE IF NOT EXISTS entries(
          nkey TEXT PRIMARY KEY, model_id TEXT, cartridge_id TEXT, privacy_tier TEXT NOT NULL,
          response TEXT NOT NULL, bytes INTEGER NOT NULL, tokens_saved INTEGER NOT NULL,
          created REAL NOT NULL, last_used REAL NOT NULL, expires REAL NOT NULL, seq INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS aliases(ekey TEXT PRIMARY KEY, nkey TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS ix_lru ON entries(seq);
        CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value REAL NOT NULL);
        """
        )
        self._lat: deque[float] = deque(maxlen=4096)
        self._seq = int(self._db.execute("SELECT COALESCE(MAX(seq),0) FROM entries").fetchone()[0])

    # -- counters ------------------------------------------------------
    def _bump(self, name: str, by: float = 1.0) -> None:
        self._db.execute(
            "INSERT INTO counters(name,value) VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=value+?",
            (name, by, by),
        )

    def record_latency(self, ms: float) -> None:
        self._lat.append(ms)

    # -- api -----------------------------------------------------------
    def get(self, ekey: str, nkey: str) -> Optional[tuple[dict, str]]:
        """-> (response_dict, 'exact'|'normalized') or None. Counts a hit or a miss."""
        with self._lock:
            now = self.clock()
            row, kind = None, None
            a = self._db.execute("SELECT nkey FROM aliases WHERE ekey=?", (ekey,)).fetchone()
            if a:
                row, kind = self._fetch(a[0], now), "exact"
            if row is None:
                row, kind = self._fetch(nkey, now), "normalized"
            if row is None:
                self._bump("cache_misses")
                return None
            self._seq += 1
            self._db.execute("UPDATE entries SET last_used=?, seq=? WHERE nkey=?", (now, self._seq, row[5]))
            self._bump("cache_hits")
            self._bump("est_frontier_tokens_saved", row[1])
            return json.loads(row[0]), kind

    def _fetch(self, nkey: str, now: float):
        r = self._db.execute(
            "SELECT response,tokens_saved,expires,privacy_tier,bytes,nkey FROM entries WHERE nkey=?",
            (nkey,),
        ).fetchone()
        if r is None:
            return None
        if r[2] <= now:  # TTL expired -> evict lazily
            self._delete(nkey)
            return None
        return r

    def _delete(self, nkey: str) -> None:
        self._db.execute("DELETE FROM entries WHERE nkey=?", (nkey,))
        self._db.execute("DELETE FROM aliases WHERE nkey=?", (nkey,))

    def put(
        self,
        ekey: str,
        nkey: str,
        response: dict,
        *,
        model_id: str,
        cartridge_id: str,
        tier: str,
        tokens_saved: int,
        ttl_s: Optional[float] = None,
    ) -> bool:
        if tier not in TIERS:
            raise ValueError(f"bad privacy tier {tier!r}")
        blob = json.dumps(response, separators=(",", ":"))
        size = len(blob.encode())
        if size > self.max_bytes:
            return False
        with self._lock:
            now = self.clock()
            self._seq += 1
            self._db.execute(
                "INSERT OR REPLACE INTO entries(nkey,model_id,cartridge_id,privacy_tier,response,bytes,tokens_saved,created,last_used,expires,seq)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (nkey, model_id, cartridge_id, tier, blob, size, int(tokens_saved), now, now, now + (ttl_s or self.ttl_s), self._seq),
            )
            self._db.execute("INSERT OR REPLACE INTO aliases(ekey,nkey) VALUES(?,?)", (ekey, nkey))
            self._evict(now)
            return True

    def _evict(self, now: float) -> None:
        for (k,) in self._db.execute("SELECT nkey FROM entries WHERE expires<=?", (now,)).fetchall():
            self._delete(k)
        total = self.total_bytes()
        while total > self.max_bytes:
            r = self._db.execute("SELECT nkey,bytes FROM entries ORDER BY seq ASC LIMIT 1").fetchone()
            if not r:
                break
            self._delete(r[0])
            total -= r[1]
            self._bump("evictions_lru")

    def total_bytes(self) -> int:
        return int(self._db.execute("SELECT COALESCE(SUM(bytes),0) FROM entries").fetchone()[0])

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM entries").fetchone()[0])

    def _counter(self, n: str) -> float:
        r = self._db.execute("SELECT value FROM counters WHERE name=?", (n,)).fetchone()
        return r[0] if r else 0.0

    def note_bypass(self) -> None:
        with self._lock:
            self._bump("cache_bypasses")

    def add_tokens_retired(self, n: int) -> None:
        with self._lock:
            self._bump("est_frontier_tokens_saved", n)

    def stats(self) -> dict:
        with self._lock:
            h, m = self._counter("cache_hits"), self._counter("cache_misses")
            lat = sorted(self._lat)

            def pct(p):
                return round(lat[min(len(lat) - 1, int(p * len(lat)))], 3) if lat else None

            return {
                "cache_hits": int(h),
                "cache_misses": int(m),
                "hit_rate": round(h / (h + m), 4) if h + m else 0.0,
                "cache_bypasses": int(self._counter("cache_bypasses")),
                "est_frontier_tokens_saved": int(self._counter("est_frontier_tokens_saved")),
                "evictions_lru": int(self._counter("evictions_lru")),
                "entries": self.count(),
                "bytes": self.total_bytes(),
                "max_bytes": self.max_bytes,
                "p50_latency_ms": pct(0.50),
                "p95_latency_ms": pct(0.95),
                "latency_samples": len(lat),
            }

    def close(self) -> None:
        self._db.close()
