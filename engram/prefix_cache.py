"""L1-B: prefix state cache for conv+attention hybrids (ShortConv rolling state + sliding/full Attn KV).

Hybrid state invariants (e.g., LFM3 / Voltron / LFM2):
  * conv layers keep a (K-1)-row rolling state [B, K-1, D] (K = conv_L_cache = 7 -> 6 rows)
  * full_attention keeps KV for every prefix token; sliding_attention only needs the last `sliding_window` tokens
  * conv state is a *rolling* summary: it is only valid at the exact token position it was captured at, so a
    prefix snapshot can be reused ONLY when the new prompt starts with exactly that prefix (keyed by exact
    token-id hash; KV could be sliced shorter, conv state cannot).
Eviction is LRU against a byte budget (default 2.0 GiB).
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Sequence

GiB = 1024 ** 3
BF16 = 2


@dataclass(frozen=True)
class HybridLayout:
    hidden_size: int = 2048
    layer_types: tuple = (
        "conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
        "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
        "full_attention", "conv",
    )
    num_kv_heads: int = 4
    head_dim: int = 128
    sliding_window: int = 256
    conv_L_cache: int = 7

    @classmethod
    def from_config(cls, cfg: dict) -> "HybridLayout":
        return cls(
            cfg["hidden_size"],
            tuple(cfg["layer_types"]),
            cfg["num_key_value_heads"],
            cfg["head_dim"],
            cfg["sliding_window"],
            cfg["conv_L_cache"],
        )

    @classmethod
    def from_file(cls, path: str) -> "HybridLayout":
        with open(path) as f:
            return cls.from_config(json.load(f))

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps(
                [self.hidden_size, self.layer_types, self.num_kv_heads, self.head_dim, self.sliding_window, self.conv_L_cache]
            ).encode()
        ).hexdigest()[:16]

    def state_bytes(self, n_tokens: int, batch: int = 1) -> int:
        """bf16 bytes of a snapshot after prefilling n_tokens (trimmed, not the preallocated maxT buffer)."""
        conv = (self.conv_L_cache - 1) * self.hidden_size * BF16
        per_tok = 2 * self.num_kv_heads * self.head_dim * BF16  # K and V
        total = 0
        for t in self.layer_types:
            if t == "conv":
                total += conv
            elif t == "sliding_attention":
                total += per_tok * min(n_tokens, self.sliding_window)
            else:
                total += per_tok * n_tokens
        return total * batch


@dataclass
class HybridState:
    """Snapshot of a prefilled prefix. `conv`/`kv` hold backend-native arrays (mx/torch tensors live, None in mock)."""
    n_tokens: int
    nbytes: int
    conv: dict = field(default_factory=dict)  # layer_idx -> [B, K-1, D]
    kv: dict = field(default_factory=dict)    # layer_idx -> (k [B, KV, T, hd], v [B, KV, T, hd])
    meta: dict = field(default_factory=dict)


def prefix_hash(token_ids: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(b"".join(int(t).to_bytes(4, "little", signed=False) for t in token_ids))
    return h.hexdigest()


class PrefixStateCache:
    def __init__(self, layout: Optional[HybridLayout] = None, budget_bytes: int = int(2.0 * GiB)):
        self.layout = layout or HybridLayout()
        self.budget = budget_bytes
        self._od: "OrderedDict[tuple, HybridState]" = OrderedDict()
        self._lens: dict[tuple, set[int]] = {}  # namespace -> registered prefix lengths
        self._lock = threading.RLock()
        self.bytes = 0
        self.hits = self.misses = self.evictions = self.rejected = 0

    def _ns(self, model_id: str, cartridge_id: str, scope: str = "") -> tuple:
        # layout signature in the key: a snapshot from another layer plan can never alias. `scope` is the opaque
        # policy/privacy partition (engram.z0_contract.PartitionKey.scope); distinct scopes never share entries.
        return (model_id, cartridge_id, self.layout.signature(), scope)

    def put(self, model_id: str, cartridge_id: str, token_ids: Sequence[int], state: HybridState, *, scope: str = "") -> bool:
        if state.nbytes > self.budget:
            self.rejected += 1
            return False
        ns = self._ns(model_id, cartridge_id, scope)
        key = ns + (len(token_ids), prefix_hash(token_ids))
        with self._lock:
            if key in self._od:
                self.bytes -= self._od.pop(key).nbytes
            self._od[key] = state
            self.bytes += state.nbytes
            self._lens.setdefault(ns, set()).add(len(token_ids))
            while self.bytes > self.budget and self._od:
                k, old = self._od.popitem(last=False)
                self.bytes -= old.nbytes
                self.evictions += 1
                lens = self._lens.get(k[:-2])
                if lens is not None and not any(kk[:-2] == k[:-2] and kk[-2] == k[-2] for kk in self._od):
                    lens.discard(k[-2])
            return True

    def get_longest(self, model_id: str, cartridge_id: str, token_ids: Sequence[int], *, scope: str = "") -> Optional[tuple[int, HybridState]]:
        """Longest cached prefix of token_ids (exact boundary) inside `scope`. -> (prefix_len, state) or None."""
        ns = self._ns(model_id, cartridge_id, scope)
        with self._lock:
            for n in sorted((x for x in self._lens.get(ns, ()) if x <= len(token_ids)), reverse=True):
                key = ns + (n, prefix_hash(token_ids[:n]))
                st = self._od.get(key)
                if st is not None:
                    self._od.move_to_end(key)
                    self.hits += 1
                    return n, st
            self.misses += 1
            return None

    def fork(self, state: HybridState, n: int = 1, *, residency=None, context_len: Optional[int] = None) -> "ForkSet":
        """n isolated children of `state` (see `fork_state`). With `residency` (an engram.residency.ResidencyManager)
        the children's bytes are admitted first and refused fail-closed if they would not fit."""
        if residency is not None and n * state.nbytes > self.budget:
            raise ForkParityError("fork_over_budget", f"{n} children x {state.nbytes} B > cache budget {self.budget} B")
        res = residency.admit(n, context_len if context_len is not None else max(1, state.n_tokens)) if residency else None
        try:
            kids = fork_state(state, n)
        except BaseException:
            if res is not None:
                res.release()
            raise
        return ForkSet(state, kids, res)

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._od),
                "bytes": self.bytes,
                "budget_bytes": self.budget,
                "utilization": round(self.bytes / self.budget, 4) if self.budget else 0.0,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "rejected_oversize": self.rejected,
                "layout_sig": self.layout.signature(),
            }


class ForkParityError(RuntimeError):
    """A fork child's conv+KV digest differs from the parent's, or a child mutated the parent."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _feed(h, obj) -> None:
    """Deterministic, type-tagged digest of backend-native state (dict/list/bytes/array-likes)."""
    if isinstance(obj, dict):
        h.update(b"d%d:" % len(obj))
        for k in sorted(obj, key=repr):
            h.update(repr(k).encode())
            _feed(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(b"l%d:" % len(obj))
        for x in obj:
            _feed(h, x)
    elif isinstance(obj, (bytes, bytearray)):
        h.update(b"b%d:" % len(obj))
        h.update(bytes(obj))
    elif hasattr(obj, "tobytes"):
        h.update(b"a:" + repr(getattr(obj, "shape", ())).encode() + obj.tobytes())
    elif hasattr(obj, "tolist"):
        h.update(b"t:" + repr(obj.tolist()).encode())
    else:
        h.update(b"r:" + repr(obj).encode())


def state_digest(state: HybridState) -> str:
    """sha256 over (n_tokens, conv, kv). `meta` is excluded: it is bookkeeping, not model state."""
    h = hashlib.sha256()
    h.update(b"engram.hybrid_state.v1\x00%d\x00" % state.n_tokens)
    _feed(h, state.conv)
    _feed(h, state.kv)
    return h.hexdigest()


def fork_state(state: HybridState, n: int = 1) -> list:
    """n deep-copied children. Verifies every child's digest equals the parent's (parity) and that the parent was
    not touched. Children share no mutable storage with the parent or each other."""
    if n < 1:
        raise ValueError("n must be >= 1")
    before = state_digest(state)
    kids = [HybridState(state.n_tokens, state.nbytes, copy.deepcopy(state.conv), copy.deepcopy(state.kv), copy.deepcopy(state.meta))
            for _ in range(n)]
    for i, k in enumerate(kids):
        if state_digest(k) != before:
            raise ForkParityError("child_digest_mismatch", f"child {i}")
    if state_digest(state) != before:
        raise ForkParityError("parent_mutated", "during fork")
    return kids


@dataclass
class ForkSet:
    """Children of one parent. `verify()` proves isolation after the children were used; release frees residency."""

    parent: HybridState
    children: list
    reservation: object = None
    _parent_digest: str = ""

    def __post_init__(self) -> None:
        self._parent_digest = state_digest(self.parent)

    def verify(self) -> None:
        if state_digest(self.parent) != self._parent_digest:
            raise ForkParityError("parent_mutated", "a child wrote through to the parent")

    def release(self) -> None:
        if self.reservation is not None:
            self.reservation.release()

    def __enter__(self) -> "ForkSet":
        return self

    def __exit__(self, *exc) -> None:
        try:
            if exc[0] is None:
                self.verify()
        finally:
            self.release()
