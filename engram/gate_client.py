"""Atomic GPU lease client for home's `llm_gate` broker. Fail closed, always.

Wire protocol: newline-delimited JSON over an AF_UNIX stream socket, one request and one response per
connection. A missing broker, an unreachable broker, a malformed reply or any verdict other than the one
the operation needs is a refusal. A refusal is never permission.

Request  : {"op", "role", "owner_id", "pid", "expect_gb", "quantum_ms", "lease_id", "req_id"}
           op   in acquire | renew | release | revoke | status | ping
           role in interactive | batch
           lease_id is null when unused (non-empty 1..64 char string when present).
Response : {"ok", "verdict", "lease_id", "epoch", "role", "pressure_tier", "expires_at", "quantum_ms",
            "reason", "req_id"}
           verdict in grant | wait | refuse | revoked | ok (home tools/llm_gate_broker.py v1).
           `expires_at` is Unix epoch seconds (`time.time()`) or null for unbounded interactive leases;
           `pressure_tier` is home's ADMIT | HOLD | SHED | EMERGENCY.

Retained lease contract (llm_gate.py): batch TTL 5 s, renew every 2 s, grant only after 250 ms of
interactive idle, one outstanding batch lease, revoked the instant interactive work arrives.
"""
from __future__ import annotations

import json
import os
import socket
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

OPS = ("acquire", "renew", "release", "revoke", "status", "ping")
ROLES = ("interactive", "batch")
TIERS = ("ADMIT", "HOLD", "SHED", "EMERGENCY")
REQUEST_KEYS = ("op", "role", "owner_id", "pid", "expect_gb", "quantum_ms", "lease_id", "req_id")
RESPONSE_KEYS = ("ok", "verdict", "lease_id", "epoch", "role", "pressure_tier", "expires_at", "quantum_ms", "reason", "req_id")
LEASE_TTL_S = 5.0
LEASE_RENEW_S = 2.0
INTERACTIVE_IDLE_MS = 250
FORBIDDEN_ENV = "MLX_DSPARK_FORCE_SMALL_M"
SOCKET_ENV = "LLM_GATE_BROKER_SOCK"
MAX_REPLY_BYTES = 64 * 1024


class GateRefused(RuntimeError):
    """The gate did not grant. `reason` is a stable code; callers must not proceed to the GPU."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Lease:
    lease_id: str
    epoch: int
    role: str
    owner_id: str
    pressure_tier: str
    expires_at: float
    quantum_ms: float

    def live(self, now: float) -> bool:
        return now < self.expires_at


def default_socket_path(env: Mapping[str, str] = os.environ) -> str:
    return env.get(SOCKET_ENV) or os.path.expanduser("~/.local/state/llm-gate/broker.sock")


def forbidden_config(env: Mapping[str, str] = os.environ) -> Optional[str]:
    """Reason string when the environment carries a configuration the gate forbids, else None."""
    if FORBIDDEN_ENV in env:
        return f"{FORBIDDEN_ENV} is set"
    return None


class GateClient:
    def __init__(
        self,
        socket_path: Optional[str] = None,
        owner_id: Optional[str] = None,
        *,
        pid: Optional[int] = None,
        timeout_s: float = 0.5,
        env: Mapping[str, str] = os.environ,
        clock: Callable[[], float] = time.time,
    ):
        self.env = env
        self.socket_path = socket_path or default_socket_path(env)
        self.pid = os.getpid() if pid is None else pid
        self.owner_id = owner_id or f"engram-{self.pid}"
        self.timeout_s = timeout_s
        self.clock = clock

    # -- transport -----------------------------------------------------------------------------------------
    def _call(self, op: str, *, role: str = "batch", expect_gb: float = 0.0, quantum_ms: float = 0.0, lease_id: Optional[str] = None) -> dict:
        bad = forbidden_config(self.env)
        if bad:
            raise GateRefused("forbidden_config", bad)  # refused before any I/O, long before a GPU import
        if op not in OPS or role not in ROLES:
            raise ValueError(f"bad op/role: {op}/{role}")
        req = {"op": op, "role": role, "owner_id": self.owner_id, "pid": self.pid, "expect_gb": float(expect_gb),
               "quantum_ms": float(quantum_ms), "lease_id": lease_id or None, "req_id": uuid.uuid4().hex}
        payload = (json.dumps(req, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if not os.path.exists(self.socket_path):
            raise GateRefused("broker_absent", self.socket_path)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(self.timeout_s)
            s.connect(self.socket_path)
            s.sendall(payload)
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    raise GateRefused("broker_closed", "connection closed before reply")
                buf += chunk
                if len(buf) > MAX_REPLY_BYTES:
                    raise GateRefused("reply_too_large")
        except GateRefused:
            raise
        except (OSError, socket.timeout) as e:
            raise GateRefused("broker_unreachable", type(e).__name__) from None
        finally:
            s.close()
        try:
            resp = json.loads(buf.split(b"\n", 1)[0])
        except ValueError:
            raise GateRefused("reply_malformed", "not json") from None
        if not isinstance(resp, dict) or any(k not in resp for k in RESPONSE_KEYS):
            raise GateRefused("reply_malformed", "missing keys")
        if resp["req_id"] != req["req_id"]:
            raise GateRefused("reply_mismatch", "req_id")
        return resp

    @staticmethod
    def _refuse(resp: dict, what: str) -> GateRefused:
        return GateRefused(str(resp.get("verdict") or "denied"), f"{what}: {resp.get('reason')}")

    def _lease(self, resp: dict, role: str, owner_id: str) -> Lease:
        exp_raw = resp["expires_at"]
        exp_ok = (isinstance(exp_raw, (int, float)) and not isinstance(exp_raw, bool)) or (role == "interactive" and exp_raw is None)
        q_raw = resp["quantum_ms"]
        q_ok = isinstance(q_raw, (int, float)) and not isinstance(q_raw, bool)
        ok = (
            resp["ok"] is True and resp["verdict"] == "grant" and resp["role"] == role
            and isinstance(resp["lease_id"], str) and resp["lease_id"]
            and isinstance(resp["epoch"], int) and not isinstance(resp["epoch"], bool)
            and exp_ok and q_ok and resp["pressure_tier"] in TIERS
        )
        if not ok:
            raise GateRefused("grant_malformed", json.dumps({k: resp.get(k) for k in ("ok", "verdict", "role")}))
        if role == "batch" and resp["pressure_tier"] != "ADMIT":
            raise GateRefused("pressure_not_admit", resp["pressure_tier"])  # batch only ever runs under ADMIT
        expires_at = float("inf") if exp_raw is None else float(exp_raw)
        lease = Lease(resp["lease_id"], resp["epoch"], role, owner_id, resp["pressure_tier"], expires_at, float(q_raw))
        if not lease.live(self.clock()):
            raise GateRefused("grant_already_expired")
        return lease

    # -- operations ----------------------------------------------------------------------------------------
    def ping(self) -> bool:
        try:
            r = self._call("ping")
        except GateRefused:
            return False
        return r["ok"] is True and r["verdict"] == "ok"

    def status(self) -> dict:
        r = self._call("status")
        if r["ok"] is not True or r["verdict"] != "ok":
            raise self._refuse(r, "status")
        return r

    def acquire(self, role: str, expect_gb: float, quantum_ms: float = 0.0) -> Lease:
        r = self._call("acquire", role=role, expect_gb=expect_gb, quantum_ms=quantum_ms)
        if r["ok"] is not True or r["verdict"] != "grant":
            raise self._refuse(r, f"acquire {role}")
        return self._lease(r, role, self.owner_id)

    def renew(self, lease: Lease, quantum_ms: float = 0.0) -> Lease:
        """Re-validate with the broker immediately before a dispatch. A revoked lease is never renewed."""
        r = self._call("renew", role=lease.role, quantum_ms=quantum_ms, lease_id=lease.lease_id)
        if r["ok"] is not True or r["verdict"] != "grant" or r["lease_id"] != lease.lease_id:
            raise self._refuse(r, "renew")
        if r["epoch"] < lease.epoch:
            raise GateRefused("epoch_regressed")
        return self._lease(r, lease.role, lease.owner_id)

    def release(self, lease: Lease) -> None:
        r = self._call("release", role=lease.role, lease_id=lease.lease_id)
        if r["ok"] is not True or r["verdict"] != "ok":
            raise self._refuse(r, "release")

    def revoke(self, role: str = "batch", lease_id: Optional[str] = None) -> None:
        """Ask the broker to revoke batch lease(s): interactive work arrived, or the owner is shedding."""
        r = self._call("revoke", role=role, lease_id=lease_id)
        if r["ok"] is not True or r["verdict"] not in ("revoked", "ok"):
            raise self._refuse(r, "revoke")

    def require_live(self, lease: Lease) -> Lease:
        """Local TTL check plus broker round-trip; the dispatch gate every quantum must pass."""
        if not lease.live(self.clock()):
            raise GateRefused("lease_expired")
        return self.renew(lease)
