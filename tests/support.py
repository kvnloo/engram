"""Test fixtures: a fake clock and `MockGateBroker`, a real AF_UNIX JSON-line server that implements the
llm_gate lease contract (the executable reference for engram.gate_client's wire protocol)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import threading
import uuid
from typing import Optional

TTL_S = 5.0
IDLE_S = 0.25


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.t

    def advance(self, dt: float) -> float:
        with self._lock:
            self.t += dt
            return self.t


class MockGateBroker:
    """One outstanding batch lease; batch needs tier ADMIT and 250 ms of interactive idle; interactive
    acquire revokes batch immediately. `grants` is an audit log used to prove zero overlapping permits."""

    def __init__(self, clock: Optional[FakeClock] = None):
        self.clock = clock or FakeClock()
        self.tier = "ADMIT"
        self.mode = "normal"  # normal | garbage | close | wrong_req_id | bad_grant
        self.epoch = 0
        self.lease: Optional[dict] = None
        self.last_interactive = -1e9
        self.grants: list[dict] = []  # {lease_id, role, start, end}
        self.requests = 0
        self._lock = threading.Lock()
        self._dir = tempfile.mkdtemp(prefix="eg")
        self.path = os.path.join(self._dir, "b.sock")
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(self.path)
        self._srv.listen(64)
        self._srv.settimeout(0.05)
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    # -- lifecycle -----------------------------------------------------------------------------------------
    def __enter__(self) -> "MockGateBroker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self, unlink: bool = True) -> None:
        self._stop = True
        try:
            self._srv.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2)
        if unlink:
            shutil.rmtree(self._dir, ignore_errors=True)

    # -- server --------------------------------------------------------------------------------------------
    def _serve(self) -> None:
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2)
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            req = json.loads(buf.split(b"\n", 1)[0])
            with self._lock:
                self.requests += 1
                mode = self.mode
                resp = self._dispatch(req)
            if mode == "close":
                return
            if mode == "garbage":
                conn.sendall(b"not-json\n")
                return
            if mode == "wrong_req_id":
                resp["req_id"] = "someone-else"
            if mode == "bad_grant" and resp["verdict"] == "grant":
                resp["expires_at"] = "soon"
            conn.sendall((json.dumps(resp) + "\n").encode())
        except (OSError, ValueError):
            pass
        finally:
            conn.close()

    def _expire(self, now: float) -> None:
        if self.lease and now >= self.lease["expires_at"]:
            self._end(now)

    def _end(self, now: float) -> None:
        for g in reversed(self.grants):
            if g["lease_id"] == self.lease["lease_id"] and g["end"] is None:
                g["end"] = min(now, self.lease["expires_at"])
                break
        self.lease = None

    def _resp(self, req: dict, ok: bool, verdict: str, reason: str = "", lease: Optional[dict] = None) -> dict:
        lease = lease or {}
        return {
            "v": 1, "ok": ok, "verdict": verdict, "lease_id": lease.get("lease_id"), "epoch": self.epoch,
            "role": lease.get("role"), "pressure_tier": self.tier,
            "expires_at": lease.get("expires_at"), "quantum_ms": float(lease.get("quantum_ms", 0.0)),
            "reason": reason, "req_id": req.get("req_id", ""),
        }

    def _grant(self, req: dict, now: float, role: str) -> dict:
        self.epoch += 1
        lease = {"lease_id": uuid.uuid4().hex, "role": role, "owner_id": req["owner_id"], "expires_at": now + TTL_S,
                 "quantum_ms": float(req.get("quantum_ms") or 0.0)}
        self.lease = lease
        self.grants.append({"lease_id": lease["lease_id"], "role": role, "start": now, "end": None})
        return lease

    def _dispatch(self, req: dict) -> dict:
        now = self.clock()
        self._expire(now)
        if req.get("lease_id") == "":
            return self._resp(req, False, "refuse", "bad request: lease_id must be a 1..64 char string")
        op, role = req.get("op"), req.get("role")
        if op == "ping":
            return self._resp(req, True, "ok", "pong")
        if op == "status":
            return self._resp(req, True, "ok", lease=self.lease)
        if op == "acquire":
            if role == "interactive":
                self.last_interactive = now
                if self.lease:
                    self._end(now)  # batch is revoked the instant interactive arrives
                    self.epoch += 1
                return self._resp(req, True, "grant", lease={"lease_id": uuid.uuid4().hex, "role": "interactive",
                                                             "expires_at": now + TTL_S, "quantum_ms": 0.0})
            if self.tier != "ADMIT":
                return self._resp(req, False, "refuse", f"pressure {self.tier}")
            if now - self.last_interactive < IDLE_S:
                return self._resp(req, False, "wait", "interactive_active")
            if self.lease:
                return self._resp(req, False, "wait", "batch_held")
            return self._resp(req, True, "grant", lease=self._grant(req, now, "batch"))
        cur = self.lease
        if op == "renew":
            if not cur or cur["lease_id"] != req.get("lease_id"):
                return self._resp(req, False, "revoked", "revoked_or_expired")
            if self.tier != "ADMIT" or now - self.last_interactive < IDLE_S:
                self._end(now)
                return self._resp(req, False, "revoked", "pressure_or_interactive")
            cur["expires_at"] = now + TTL_S
            return self._resp(req, True, "grant", lease=cur)
        if op == "release":
            if not cur or cur["lease_id"] != req.get("lease_id"):
                return self._resp(req, False, "refuse", "unknown_lease")
            self._end(now)
            return self._resp(req, True, "ok", "released")
        if op == "revoke":
            if cur and req.get("lease_id") in (None, cur["lease_id"]):
                self._end(now)
                self.epoch += 1
            return self._resp(req, True, "revoked")
        return self._resp(req, False, "refuse", "bad_op")

    # -- audit ---------------------------------------------------------------------------------------------
    def max_overlap(self) -> int:
        """Largest number of batch permits simultaneously live over the whole audit log (must be <= 1)."""
        edges = []
        for g in self.grants:
            if g["role"] != "batch":
                continue
            end = g["end"] if g["end"] is not None else float("inf")
            edges.append((g["start"], 1))
            edges.append((end, -1))
        edges.sort(key=lambda e: (e[0], e[1]))  # closes before opens at the same instant
        cur = best = 0
        for _, d in edges:
            cur += d
            best = max(best, cur)
        return best
