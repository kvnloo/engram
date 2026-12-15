"""L1-B: prefix state cache for conv+attention hybrids (ShortConv rolling state + sliding/full Attn KV).

Hybrid state invariants (e.g., LFM3 / Voltron / LFM2):
  * conv layers keep a (K-1)-row rolling state [B, K-1, D] (K = conv_L_cache = 7 -> 6 rows)
  * full_attention keeps KV for every prefix token; sliding_attention only needs the last `sliding_window` tokens
  * conv state is a *rolling* summary: it is only valid at the exact token position it was captured at, so a
    prefix snapshot can be reused ONLY when the new prompt starts with exactly that prefix (keyed by exact
    token-id hash; KV could be sliced shorter, conv state cannot).
Eviction is LRU against a byte budget (default 2.0 GiB); opt-in FlashStates/EvolvingInfra policies are below.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

GiB = 1024 ** 3
BF16 = 2
STOCK_LOOP_PASSES = 3  # stock Inkling-2-Mini K=3 (48 visits); its signature carries no loop tag (backward compatible)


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
    conv_dtype_bytes: int = BF16
    conv_width_channels: Optional[int] = None
    # Looped models (Inkling-2): the unrolled visit count depends on K, so K and the gear are part of cache identity.
    loop_num_passes: Optional[int] = None
    loop_gear: Optional[str] = None

    @property
    def total_visits(self) -> int:
        return len(self.layer_types)

    @classmethod
    def from_config(cls, cfg: dict) -> "HybridLayout":
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        if str(tc.get("model_type", "")).startswith("inkling2") or (
            "layer_types" not in tc and "local_layer_ids" in tc
        ):
            return cls.from_inkling2_config(cfg)
        return cls(
            tc["hidden_size"],
            tuple(tc["layer_types"]),
            tc["num_key_value_heads"],
            tc["head_dim"],
            tc["sliding_window"],
            tc["conv_L_cache"],
        )

    @classmethod
    def from_inkling2_config(
        cls, cfg: dict, *, loop_num_passes: Optional[int] = None, loop_gear: Optional[str] = None
    ) -> "HybridLayout":
        """Build visit-level HybridLayout from Thinking Machines Inkling-2 config.json (or text_config).

        Unrolls ``loop_config`` (``core_start``, ``core_end``, ``num_passes``) over ``num_hidden_layers``
        so each visit tracks BOTH its 4 fp32 ShortConv rolling states ``(kv, kv, hidden, hidden)`` and
        its sliding or full attention KV cache.

        ``loop_num_passes`` / ``loop_gear`` override the config's ``num_passes`` / ``gear`` (e.g. K=6 Adaptive-Harmonic,
        varloop K=1..5). They are recorded on the layout and folded into ``signature()`` so prefix caches built at
        different loop depths can never collide (48 visits at K=3 vs 84 at K=6).
        """
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        n_layers = int(tc["num_hidden_layers"])
        hidden = int(tc["hidden_size"])
        n_kv = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        sliding = int(tc.get("sliding_window_size") or tc.get("sliding_window") or 1024)
        local_ids = {int(i) for i in tc.get("local_layer_ids") or ()}
        loop = tc.get("loop_config") or {}
        passes = loop_num_passes if loop_num_passes is not None else (
            int(loop["num_passes"]) if loop and "num_passes" in loop else None
        )
        if passes is not None and passes < 1:
            raise ValueError(f"loop num_passes must be >= 1, got {passes}")
        gear = loop_gear if loop_gear is not None else (loop.get("gear") or loop.get("loop_gear") or None)
        gear = str(gear) if gear is not None else None
        if loop and passes is not None and passes > 1:
            cs = int(loop["core_start"])
            ce = int(loop["core_end"])
            if not (0 <= cs <= ce <= n_layers):
                raise ValueError(f"invalid loop_config bounds ({cs}, {ce}) for {n_layers} layers")
            visits = list(range(cs)) + list(range(cs, ce)) * passes + list(range(ce, n_layers))
        else:
            visits = list(range(n_layers))
        layer_types = tuple(
            "conv+sliding_attention" if idx in local_ids else "conv+full_attention"
            for idx in visits
        )
        conv_l = int(tc.get("conv_L_cache") or tc.get("conv_kernel_size") or 4)
        conv_channels = 2 * (n_kv * head_dim) + 2 * hidden
        return cls(
            hidden_size=hidden,
            layer_types=layer_types,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            sliding_window=sliding,
            conv_L_cache=conv_l,
            conv_dtype_bytes=4,
            conv_width_channels=conv_channels,
            loop_num_passes=passes,
            loop_gear=gear,
        )

    @classmethod
    def from_file(cls, path: str) -> "HybridLayout":
        with open(path) as f:
            return cls.from_config(json.load(f))

    def signature(self) -> str:
        payload = [
            self.hidden_size, self.layer_types, self.num_kv_heads,
            self.head_dim, self.sliding_window, self.conv_L_cache,
        ]
        if self.conv_dtype_bytes != BF16 or self.conv_width_channels is not None:
            payload.extend([self.conv_dtype_bytes, self.conv_width_channels])
        if self.loop_gear is not None or self.loop_num_passes not in (None, STOCK_LOOP_PASSES):
            payload.append(["loop", self.loop_num_passes, self.loop_gear, self.total_visits])
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]

    def state_bytes(self, n_tokens: int, batch: int = 1) -> int:
        """Bytes of a snapshot after prefilling n_tokens (trimmed, not the preallocated maxT buffer)."""
        conv_ch = self.conv_width_channels if self.conv_width_channels is not None else self.hidden_size
        conv = (self.conv_L_cache - 1) * conv_ch * self.conv_dtype_bytes
        per_tok = 2 * self.num_kv_heads * self.head_dim * BF16  # K and V
        total = 0
        for t in self.layer_types:
            if t == "conv":
                total += conv
            elif t == "sliding_attention":
                total += per_tok * min(n_tokens, self.sliding_window)
            elif t == "conv+sliding_attention":
                total += conv + per_tok * min(n_tokens, self.sliding_window)
            elif t == "conv+full_attention":
                total += conv + per_tok * n_tokens
            else:
                total += per_tok * n_tokens
        return total * batch


INKLING2_MINI_LAYOUT = HybridLayout.from_inkling2_config(
    {
        "model_type": "inkling2_loop_text",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window_size": 1024,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
    }
)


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


@dataclass(frozen=True)
class PrefillCostModel:
    """Seconds to prefill tokens (a, b] given the state at `a` (FlashStates `hybrid_checkpoint/cost.py`):
    linear term + attention-quadratic term. Defaults are the FlashStates fit; re-fit per hardware."""
    per_token: float = 1.862e-5
    per_token_per_100k: float = 3.33e-6

    def __post_init__(self) -> None:
        for name in ("per_token", "per_token_per_100k"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")

    def seconds(self, a: int, b: int) -> float:
        if b <= a:
            return 0.0
        return (b - a) * self.per_token + self.per_token_per_100k * (b * b - a * a) / 2e5


_DEAD, _INNER, _LEAF = 0, 1, 2  # eviction tiers: lowest evicted first


class _Meta:
    """Per-entry lineage/eviction bookkeeping (not model state)."""
    __slots__ = ("n", "parent", "children", "session_id", "shared", "last_used", "dead", "stamp", "seq")

    def __init__(self, n: int, parent: Optional[tuple], session_id: Optional[str], now: float, stamp: float, seq: int):
        self.n, self.parent, self.children = n, parent, set()
        self.session_id, self.shared = session_id, False
        self.last_used, self.dead, self.stamp, self.seq = now, False, stamp, seq


class PrefixStateCache:
    """Exact-boundary prefix state cache, byte-budgeted. Defaults (`eviction="lru"`, `leaf_last=False`,
    `frontier_checkpoint=True`) are the original plain LRU.

    FlashStates-style options (all fail closed; scopes never share entries, bytes never exceed the budget):
      * `frontier_checkpoint=False` refuses states at token counts that are not a multiple of `block_size`.
      * `eviction="gds"` evicts the lowest `stamp + gain/size` (unit Greedy-Dual-Size): `gain` is the prefill time the
        entry saves over its deepest live cached ancestor, `size` its KiB. Inflation clock `L` rises on evictions of
        leaf-tier entries only (never dead/inner ones).
      * `leaf_last=True` evicts dead, then inner (non-branch interior / idle leaf) entries, then active leaves and
        shared branch points.
      * EvolvingInfra agent hooks: `session_id` ownership, `mark_dead`, `evict_session`, `on_compaction`.
    """

    def __init__(self, layout: Optional[HybridLayout] = None, budget_bytes: int = int(2.0 * GiB), *,
                 eviction: str = "lru", cost_model: Optional[PrefillCostModel] = None, leaf_last: bool = False,
                 leaf_idle_seconds: float = 60.0, frontier_checkpoint: bool = True, block_size: int = 64,
                 clock: Optional[Callable[[], float]] = None):
        if eviction not in ("lru", "gds"):
            raise ValueError(f"eviction must be 'lru' or 'gds', got {eviction!r}")
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
            raise ValueError("block_size must be an int >= 1")
        if not isinstance(leaf_idle_seconds, (int, float)) or not math.isfinite(leaf_idle_seconds) or leaf_idle_seconds < 0:
            raise ValueError("leaf_idle_seconds must be finite and >= 0")
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be >= 0")
        self.layout = layout or HybridLayout()
        self.budget = budget_bytes
        self.eviction, self.leaf_last, self.frontier_checkpoint = eviction, bool(leaf_last), bool(frontier_checkpoint)
        self.leaf_idle_seconds, self.block_size = float(leaf_idle_seconds), block_size
        self.cost_model = cost_model or PrefillCostModel()
        self._clock = clock or time.monotonic
        self._od: "OrderedDict[tuple, HybridState]" = OrderedDict()
        self._meta: dict[tuple, _Meta] = {}
        self._lens: dict[tuple, set[int]] = {}  # namespace -> registered prefix lengths
        self._len_count: dict[tuple, int] = {}  # (namespace, length) -> live entries
        self._lock = threading.RLock()
        self._seq = 0
        self._L = 0.0  # GDS inflation clock
        self.bytes = 0
        self.hits = self.misses = self.evictions = self.rejected = 0
        self.dead_evictions = self.inner_evictions = self.leaf_evictions = 0
        self.compaction_evictions = self.session_evictions = self.unaligned_skipped = 0

    def _ns(self, model_id: str, cartridge_id: str, scope: str = "") -> tuple:
        # layout signature in the key: a snapshot from another layer plan can never alias. `scope` is the opaque
        # policy/privacy partition (engram.z0_contract.PartitionKey.scope); distinct scopes never share entries.
        return (model_id, cartridge_id, self.layout.signature(), scope)

    # ------------------------------------------------------------------ internals
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _live_children(self, m: _Meta) -> list:
        return [c for c in m.children if c in self._meta and not self._meta[c].dead]

    def _fallback_tokens(self, m: _Meta) -> int:
        p = m.parent
        while p is not None:
            pm = self._meta.get(p)
            if pm is None:
                return 0
            if not pm.dead:
                return pm.n
            p = pm.parent
        return 0

    def _tier(self, m: _Meta, now: float) -> int:
        if m.dead:
            return _DEAD
        live = len(self._live_children(m))
        if live == 1 or (live == 0 and (now - m.last_used) > self.leaf_idle_seconds):
            return _INNER
        return _LEAF

    def _gds_score(self, key: tuple, m: _Meta) -> float:
        n = m.n
        fb = self._fallback_tokens(m)
        gain = 0.0 if (m.dead or n <= fb) else self.cost_model.seconds(fb, n)
        size = max(1.0, self._od[key].nbytes / 1024.0)
        return m.stamp + gain / size

    def _victim(self) -> tuple:
        if self.eviction == "lru" and not self.leaf_last:
            return next(iter(self._od))
        now = self._clock()
        best, best_k = None, None
        for pos, key in enumerate(self._od):
            m = self._meta[key]
            tier = self._tier(m, now) if self.leaf_last else (_DEAD if m.dead else _LEAF)
            if self.eviction == "gds":
                rank = (tier, self._gds_score(key, m), m.seq)
            else:
                rank = (tier, pos)
            if best is None or rank < best:
                best, best_k = rank, key
        return best_k

    def _remove(self, key: tuple) -> _Meta:
        st = self._od.pop(key)
        m = self._meta.pop(key)
        self.bytes -= st.nbytes
        ns, n = key[:-2], key[-2]
        c = self._len_count.get((ns, n), 0) - 1
        if c <= 0:
            self._len_count.pop((ns, n), None)
            lens = self._lens.get(ns)
            if lens is not None:
                lens.discard(n)
        else:
            self._len_count[(ns, n)] = c
        pm = self._meta.get(m.parent) if m.parent is not None else None
        if pm is not None:
            pm.children.discard(key)
        for ck in m.children:  # surviving children inherit the evicted entry's ancestor
            cm = self._meta.get(ck)
            if cm is None:
                continue
            cm.parent = m.parent if pm is not None else None
            if pm is not None:
                pm.children.add(ck)
        return m

    def _evict_one(self) -> None:
        key = self._victim()
        m = self._meta[key]
        now = self._clock()
        tier = self._tier(m, now) if self.leaf_last else (_DEAD if m.dead else _LEAF)
        score = self._gds_score(key, m) if self.eviction == "gds" else 0.0
        self._remove(key)
        self.evictions += 1
        if tier == _DEAD:
            self.dead_evictions += 1
        elif tier == _INNER:
            self.inner_evictions += 1
        else:
            self.leaf_evictions += 1
            if self.eviction == "gds":
                self._L = max(self._L, score)

    def _session_victims(self, ns_ok: Callable[[tuple], bool], session_id: str, keep: Optional[Sequence[int]]) -> list:
        cand = {k for k, m in self._meta.items()
                if ns_ok(k) and m.session_id == session_id and not m.shared}
        if keep is not None:
            klen = len(keep)
            cand = {k for k in cand if not (self._meta[k].n <= klen and k[-1] == prefix_hash(keep[:self._meta[k].n]))}
        changed = True
        while changed:  # an entry that is an ancestor of a surviving live entry is a shared branch point: keep it
            changed = False
            for k in list(cand):
                if any(c not in cand for c in self._live_children(self._meta[k])):
                    cand.discard(k)
                    changed = True
        return sorted(cand, key=lambda k: -self._meta[k].n)

    def _retire(self, keys: list, immediate: bool, counter: str) -> int:
        for k in keys:
            if immediate:
                self._remove(k)
                setattr(self, counter, getattr(self, counter) + 1)
            else:
                self._meta[k].dead = True
        return len(keys)

    # ------------------------------------------------------------------ public API
    def put(self, model_id: str, cartridge_id: str, token_ids: Sequence[int], state: HybridState, *, scope: str = "",
            session_id: Optional[str] = None) -> bool:
        n = len(token_ids)
        if not self.frontier_checkpoint and n > 0 and n % self.block_size != 0:
            self.unaligned_skipped += 1
            return False
        if state.nbytes > self.budget:
            self.rejected += 1
            return False
        ns = self._ns(model_id, cartridge_id, scope)
        key = ns + (n, prefix_hash(token_ids))
        with self._lock:
            now = self._clock()
            old = self._meta.get(key)
            if old is not None:
                self.bytes -= self._od.pop(key).nbytes
                m = old
                if session_id is not None:
                    if m.session_id is None:
                        m.session_id = session_id
                    elif m.session_id != session_id:
                        m.shared = True
                m.dead = False
            else:
                parent = None
                for ln in sorted((x for x in self._lens.get(ns, ()) if x < n), reverse=True):
                    pk = ns + (ln, prefix_hash(token_ids[:ln]))
                    if pk in self._od:
                        parent = pk
                        break
                m = _Meta(n, parent, session_id, now, self._L, self._next_seq())
                self._meta[key] = m
                if parent is not None:
                    self._meta[parent].children.add(key)
                self._lens.setdefault(ns, set()).add(n)
                self._len_count[(ns, n)] = self._len_count.get((ns, n), 0) + 1
            m.last_used, m.stamp, m.seq = now, self._L, self._next_seq()
            self._od[key] = state
            self.bytes += state.nbytes
            while self.bytes > self.budget and self._od:
                self._evict_one()
            return key in self._od

    def get_longest(self, model_id: str, cartridge_id: str, token_ids: Sequence[int], *, scope: str = "") -> Optional[tuple[int, HybridState]]:
        """Longest cached prefix of token_ids (exact boundary) inside `scope`. -> (prefix_len, state) or None."""
        ns = self._ns(model_id, cartridge_id, scope)
        with self._lock:
            for n in sorted((x for x in self._lens.get(ns, ()) if x <= len(token_ids)), reverse=True):
                key = ns + (n, prefix_hash(token_ids[:n]))
                st = self._od.get(key)
                if st is not None:
                    self._od.move_to_end(key)
                    m = self._meta[key]
                    m.last_used, m.stamp, m.seq, m.dead = self._clock(), self._L, self._next_seq(), False
                    self.hits += 1
                    return n, st
            self.misses += 1
            return None

    def mark_dead(self, model_id: str, cartridge_id: str, token_ids: Sequence[int], *, scope: str = "") -> bool:
        """Flag an entry as never-reused: it is evicted before anything live. False if it is not cached."""
        key = self._ns(model_id, cartridge_id, scope) + (len(token_ids), prefix_hash(token_ids))
        with self._lock:
            m = self._meta.get(key)
            if m is None:
                return False
            m.dead = True
            return True

    def evict_session(self, session_id: str, *, scope: str = "", immediate: bool = True) -> int:
        """Drop (or, with immediate=False, mark dead) entries owned only by `session_id` inside `scope`, except
        branch points that a surviving entry (another session / shared prefix) still extends."""
        with self._lock:
            keys = self._session_victims(lambda k: k[3] == scope, session_id, None)
            return self._retire(keys, immediate, "session_evictions")

    def on_compaction(self, session_id: str, keep_token_ids: Optional[Sequence[int]] = None, *, model_id: str = "",
                      cartridge_id: str = "", scope: str = "", immediate: bool = True) -> int:
        """Context compaction rewrote `session_id`'s history: its pre-compaction states are dead. Prefixes of
        `keep_token_ids` and branch points shared with other sessions survive."""
        ns = self._ns(model_id, cartridge_id, scope)
        with self._lock:
            keys = self._session_victims(lambda k: k[:4] == ns, session_id, keep_token_ids)
            return self._retire(keys, immediate, "compaction_evictions")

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
                "eviction": self.eviction,
                "leaf_last": self.leaf_last,
                "frontier_checkpoint": self.frontier_checkpoint,
                "dead_evictions": self.dead_evictions,
                "inner_evictions": self.inner_evictions,
                "leaf_evictions": self.leaf_evictions,
                "compaction_evictions": self.compaction_evictions,
                "session_evictions": self.session_evictions,
                "unaligned_skipped": self.unaligned_skipped,
                "gds_clock_L": self._L,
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
