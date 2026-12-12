"""Integration contract between engram and z0intelligence. Pure stdlib, frozen, versioned JSON.

z0intelligence consumes this module (or just the JSON) without importing the rest of engram, so it imports nothing
from the package. Three shapes cross the boundary:

    PartitionKey        (task_class, policy_hash, privacy_tier): the hard cache/reuse scope. Equality is the only
                        reuse rule; there is no "compatible" or "wider" scope.
    RetirementRequest   the envelope z0intelligence sends: what to try to retire, under which partition.
    RetirementReceipt   one decision per cascade stage attempt, chained by retry_chain_id / parent_attempt_id.

`retired_frontier_tokens` is an ESTIMATE engram reports (basis="estimate"); z0id owns accounting and re-verifies.
JSON round-trip is strict: unknown version, missing or extra keys, wrong types and bad ids are refused.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

CONTRACT_VERSION = "engram.z0_contract.v1"
PRIVACY_TIERS = ("public", "team", "private", "sensitive")
STAGES = ("L1_A_DETERMINISTIC", "L1_C_LOCAL_DEC", "L1_D_LOCAL_VERIFY", "L1_B_FRONTIER_FALLBACK")
OUTCOMES = ("retired", "escalated", "refused")
BASES = ("estimate", "accounted")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """The payload violates the contract. `reason` is a stable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _id(name: str, v: Any, *, optional: bool = False) -> Optional[str]:
    if v is None and optional:
        return None
    if not isinstance(v, str) or not _ID_RE.match(v):
        raise ContractError("bad_id", name)
    return v


def _hex(name: str, v: Any) -> str:
    if not isinstance(v, str) or not _HEX64.match(v):
        raise ContractError("bad_digest", name)
    return v


def _nonneg(name: str, v: Any) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ContractError("bad_int", name)
    return v


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class PartitionKey:
    task_class: str
    policy_hash: str
    privacy_tier: str

    def __post_init__(self) -> None:
        _id("task_class", self.task_class)
        _hex("policy_hash", self.policy_hash)
        if self.privacy_tier not in PRIVACY_TIERS:
            raise ContractError("bad_privacy_tier", str(self.privacy_tier))

    @property
    def scope(self) -> str:
        """Opaque namespace string for caches. Distinct partitions never share one (sha256, domain-separated)."""
        return hashlib.sha256(b"engram.partition.v1\x00" + _canon(self.to_dict()).encode()).hexdigest()[:32]

    def to_dict(self) -> dict:
        return {"task_class": self.task_class, "policy_hash": self.policy_hash, "privacy_tier": self.privacy_tier}

    @classmethod
    def from_dict(cls, d: Mapping) -> "PartitionKey":
        _exact_keys(d, ("task_class", "policy_hash", "privacy_tier"))
        return cls(d["task_class"], d["policy_hash"], d["privacy_tier"])


def _exact_keys(d: Any, keys: tuple) -> None:
    if not isinstance(d, Mapping) or set(d) != set(keys):
        extra = sorted(set(d) ^ set(keys)) if isinstance(d, Mapping) else "not an object"
        raise ContractError("keys_mismatch", str(extra))


@dataclass(frozen=True)
class RetirementRequest:
    """What z0intelligence asks engram to try to retire. Carries digests, never raw prompts."""

    request_id: str
    partition: PartitionKey
    prompt_sha256: str
    attempt_id: str
    retry_chain_id: str
    baseline_frontier_tokens: int  # what a frontier call would have cost (an estimate supplied by the caller)
    parent_attempt_id: Optional[str] = None
    side_effectful: bool = False  # side-effectful operations are never replayed from cache or retired locally
    model_id: str = ""
    cartridge_set: tuple = ()
    epoch: int = 0

    def __post_init__(self) -> None:
        _id("request_id", self.request_id)
        _id("attempt_id", self.attempt_id)
        _id("retry_chain_id", self.retry_chain_id)
        _id("parent_attempt_id", self.parent_attempt_id, optional=True)
        _hex("prompt_sha256", self.prompt_sha256)
        _nonneg("baseline_frontier_tokens", self.baseline_frontier_tokens)
        _nonneg("epoch", self.epoch)
        if not isinstance(self.partition, PartitionKey):
            raise ContractError("bad_partition")
        if isinstance(self.cartridge_set, str) or not all(isinstance(c, str) for c in self.cartridge_set):
            raise ContractError("bad_cartridge_set")
        if not isinstance(self.side_effectful, bool):
            raise ContractError("bad_bool", "side_effectful")

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["partition"] = self.partition.to_dict()
        d["cartridge_set"] = list(self.cartridge_set)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "RetirementRequest":
        _exact_keys(d, tuple(f.name for f in fields(cls)))
        kw = dict(d)
        kw["partition"] = PartitionKey.from_dict(kw["partition"])
        if not isinstance(kw["cartridge_set"], list):
            raise ContractError("bad_cartridge_set")
        kw["cartridge_set"] = tuple(kw["cartridge_set"])
        return cls(**kw)


@dataclass(frozen=True)
class RetirementReceipt:
    """One stage attempt. `parent_attempt_id` links it to the previous attempt in the same retry chain."""

    request_id: str
    attempt_id: str
    parent_attempt_id: Optional[str]
    retry_chain_id: str
    stage: str
    outcome: str
    partition: PartitionKey
    retired_frontier_tokens: int  # estimate; counted on exactly one receipt per retired request
    frontier_tokens_spent: int  # real frontier tokens this attempt consumed (fallback only)
    local_tokens: int
    basis: str = "estimate"
    reason: str = ""

    def __post_init__(self) -> None:
        for n in ("request_id", "attempt_id", "retry_chain_id"):
            _id(n, getattr(self, n))
        _id("parent_attempt_id", self.parent_attempt_id, optional=True)
        if self.stage not in STAGES:
            raise ContractError("bad_stage", str(self.stage))
        if self.outcome not in OUTCOMES:
            raise ContractError("bad_outcome", str(self.outcome))
        if self.basis not in BASES:
            raise ContractError("bad_basis", str(self.basis))
        for n in ("retired_frontier_tokens", "frontier_tokens_spent", "local_tokens"):
            _nonneg(n, getattr(self, n))
        if self.outcome != "retired" and self.retired_frontier_tokens:
            raise ContractError("retired_without_retirement")
        if not isinstance(self.partition, PartitionKey) or not isinstance(self.reason, str):
            raise ContractError("bad_field")

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["partition"] = self.partition.to_dict()
        return d

    def sha256(self) -> str:
        """Digest a trace event commits to (payload_sha256), so a receipt cannot be edited after the fact."""
        return hashlib.sha256(b"engram.retirement_receipt.v1\x00" + _canon(self.to_dict()).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: Mapping) -> "RetirementReceipt":
        _exact_keys(d, tuple(f.name for f in fields(cls)))
        kw = dict(d)
        kw["partition"] = PartitionKey.from_dict(kw["partition"])
        return cls(**kw)


_KINDS = {"request": RetirementRequest, "receipt": RetirementReceipt}


def to_json(obj: "RetirementRequest | RetirementReceipt") -> str:
    kind = "request" if isinstance(obj, RetirementRequest) else "receipt"
    return _canon({"v": CONTRACT_VERSION, "kind": kind, "body": obj.to_dict()})


def from_json(text: str) -> "RetirementRequest | RetirementReceipt":
    try:
        o = json.loads(text)
    except ValueError:
        raise ContractError("malformed_json") from None
    if not isinstance(o, dict) or set(o) != {"v", "kind", "body"}:
        raise ContractError("envelope_invalid")
    if o["v"] != CONTRACT_VERSION:
        raise ContractError("unsupported_version", str(o["v"]))
    cls = _KINDS.get(o["kind"])
    if cls is None:
        raise ContractError("unknown_kind", str(o["kind"]))
    return cls.from_dict(o["body"])
