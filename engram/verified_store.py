"""L1-C: shared verified-outcome cache (champions + graveyard, SQLite WAL, stdlib only).

Separates two high-leverage shared memories across batched SLM rollouts:
  1. `champions`: verifier-certified passing outputs/trajectories keyed by
     (task_signature, cartridge_id, verifier_hash), keeping the highest-scoring incumbent
     and exporting clean verified records for downstream cartridge / RLVR distillation.
  2. `graveyard`: verified-dead (tool, canonical_args) or candidate hashes shared across
     all concurrent workers so batched branches never repeat known failing hypotheses.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


def canonical_action_hash(name: str, payload: Any) -> str:
    body = json.dumps({"n": name, "p": payload}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class ChampionRecord:
    task_signature: str
    cartridge_id: str
    verifier_hash: str
    score: float
    output: Any
    meta: dict
    updated_at: float


@dataclass(frozen=True)
class GraveyardRecord:
    task_signature: str
    cartridge_id: str
    action_hash: str
    reason: str
    hits: int
    updated_at: float


class VerifiedMemoryStore:
    def __init__(self, path: str = ":memory:", clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(
            """
        CREATE TABLE IF NOT EXISTS champions(
          task_signature TEXT NOT NULL,
          cartridge_id TEXT NOT NULL,
          verifier_hash TEXT NOT NULL,
          score REAL NOT NULL,
          output TEXT NOT NULL,
          meta TEXT NOT NULL,
          updated_at REAL NOT NULL,
          PRIMARY KEY (task_signature, cartridge_id, verifier_hash)
        );
        CREATE TABLE IF NOT EXISTS graveyard(
          task_signature TEXT NOT NULL,
          cartridge_id TEXT NOT NULL,
          action_hash TEXT NOT NULL,
          reason TEXT NOT NULL,
          hits INTEGER NOT NULL DEFAULT 1,
          updated_at REAL NOT NULL,
          PRIMARY KEY (task_signature, cartridge_id, action_hash)
        );
        CREATE INDEX IF NOT EXISTS ix_champ_cartridge ON champions(cartridge_id, score DESC);
        """
        )

    # -- champions (strict incumbent promotion) ------------------------
    def promote_champion(
        self,
        task_signature: str,
        cartridge_id: str,
        verifier_hash: str,
        *,
        score: float,
        output: Any,
        meta: Optional[dict] = None,
    ) -> bool:
        """Promote only when strictly better than existing champion (immutable .lkg incumbent)."""
        now = self.clock()
        out_blob = json.dumps(output, separators=(",", ":"), ensure_ascii=False)
        meta_blob = json.dumps(meta or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            row = self._db.execute(
                "SELECT score FROM champions WHERE task_signature=? AND cartridge_id=? AND verifier_hash=?",
                (task_signature, cartridge_id, verifier_hash),
            ).fetchone()
            if row is not None and float(row[0]) >= float(score):
                return False
            self._db.execute(
                "INSERT OR REPLACE INTO champions(task_signature,cartridge_id,verifier_hash,score,output,meta,updated_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (task_signature, cartridge_id, verifier_hash, float(score), out_blob, meta_blob, now),
            )
            return True

    def get_champion(
        self,
        task_signature: str,
        cartridge_id: str,
        verifier_hash: str,
    ) -> Optional[ChampionRecord]:
        with self._lock:
            r = self._db.execute(
                "SELECT task_signature,cartridge_id,verifier_hash,score,output,meta,updated_at"
                " FROM champions WHERE task_signature=? AND cartridge_id=? AND verifier_hash=?",
                (task_signature, cartridge_id, verifier_hash),
            ).fetchone()
            if r is None:
                return None
            return ChampionRecord(r[0], r[1], r[2], float(r[3]), json.loads(r[4]), json.loads(r[5]), float(r[6]))

    def export_champions(self, cartridge_id: Optional[str] = None, min_score: float = 0.0) -> list[ChampionRecord]:
        """Export verifier-certified champions for offline cartridge or RLVR distillation."""
        with self._lock:
            if cartridge_id is None:
                rows = self._db.execute(
                    "SELECT task_signature,cartridge_id,verifier_hash,score,output,meta,updated_at"
                    " FROM champions WHERE score>=? ORDER BY score DESC, updated_at DESC",
                    (float(min_score),),
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT task_signature,cartridge_id,verifier_hash,score,output,meta,updated_at"
                    " FROM champions WHERE cartridge_id=? AND score>=? ORDER BY score DESC, updated_at DESC",
                    (cartridge_id, float(min_score)),
                ).fetchall()
            return [
                ChampionRecord(r[0], r[1], r[2], float(r[3]), json.loads(r[4]), json.loads(r[5]), float(r[6]))
                for r in rows
            ]

    # -- graveyard (shared failed-hypothesis breaker) ------------------
    def bury(
        self,
        task_signature: str,
        cartridge_id: str,
        action_hash: str,
        *,
        reason: str,
    ) -> int:
        now = self.clock()
        with self._lock:
            self._db.execute(
                "INSERT INTO graveyard(task_signature,cartridge_id,action_hash,reason,hits,updated_at)"
                " VALUES(?,?,?,?,1,?)"
                " ON CONFLICT(task_signature,cartridge_id,action_hash)"
                " DO UPDATE SET hits=hits+1, reason=excluded.reason, updated_at=excluded.updated_at",
                (task_signature, cartridge_id, action_hash, reason, now),
            )
            r = self._db.execute(
                "SELECT hits FROM graveyard WHERE task_signature=? AND cartridge_id=? AND action_hash=?",
                (task_signature, cartridge_id, action_hash),
            ).fetchone()
            return int(r[0])

    def is_buried(self, task_signature: str, cartridge_id: str, action_hash: str) -> Optional[GraveyardRecord]:
        with self._lock:
            r = self._db.execute(
                "SELECT task_signature,cartridge_id,action_hash,reason,hits,updated_at"
                " FROM graveyard WHERE task_signature=? AND cartridge_id=? AND action_hash=?",
                (task_signature, cartridge_id, action_hash),
            ).fetchone()
            if r is None:
                return None
            return GraveyardRecord(r[0], r[1], r[2], r[3], int(r[4]), float(r[5]))

    def stats(self) -> dict:
        with self._lock:
            champs = int(self._db.execute("SELECT COUNT(*) FROM champions").fetchone()[0])
            graves = int(self._db.execute("SELECT COUNT(*) FROM graveyard").fetchone()[0])
            blocked = int(self._db.execute("SELECT COALESCE(SUM(hits),0) FROM graveyard").fetchone()[0])
            return {"champions": champs, "graveyard_entries": graves, "graveyard_total_hits": blocked}

    def close(self) -> None:
        self._db.close()
