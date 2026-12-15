"""Lease-gated Weight-KB hot-swap / revocation adapter.

Two layers:

* :class:`WeightKBAdapter` (alias :class:`WeightKBMLXAdapter`) is pure stdlib. It owns the contract: SHA-256 verification
  before any parse (fail closed), atom cache, fixed-rank slot composition, ``v1 -> v2`` swap, EXACT revocation (the revoked
  atom's contribution is zeroed out of every buffer and its cached tensors are evicted) and ``clear``. It drives any
  :class:`AtomBufferTarget`. :class:`CPUBufferTarget` is the deterministic CPU stand-in used by tests.
* :func:`attach_weight_kb` / :func:`load_mlx_runtime` build the live MLX target. They call ``require_gpu_free()`` (or accept
  an explicit granted ``Lease``) BEFORE any ``import mlx`` / ``import lfm3_mlx``. Importing this module never imports either.

The trunk is never modified: a ``LoRAQuantLinear`` keeps the original module and adds ``(x @ lora_A.T) @ lora_B.T`` from
fixed-shape bf16 buffers ``[max_rank, d_in]`` / ``[d_out, max_rank]`` (zero buffers == base model).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from ..gate_client import Lease, forbidden_config
from ..gpu_guard import GPUBusy, require_gpu_free
from ..weight_kb import schema as S
from ..weight_kb.registry import compose_factors
from ..weight_kb.schema import Matrix

DEFAULT_MODULES = S.DEFAULT_MODULES
LFM3_MLX_ENV = "LFM3_MLX_DIR"


class IntegrityError(ValueError):
    """An atom failed SHA-256 verification (or its file is missing/malformed). Nothing is activated."""


def target_key(canon: str) -> str:
    """``layers.4.feed_forward.w1`` -> ``4.feed_forward.w1`` (the buffer key)."""
    li, mod = S.split_canon(canon)
    return f"{li}.{mod}"


# ----------------------------------------------------------------------------------------------- target protocol
@runtime_checkable
class AtomBufferTarget(Protocol):
    """Where composed LoRA factors land: one fixed-capacity (A, B) buffer pair per wrapped linear."""

    max_rank: int

    def keys(self) -> Sequence[str]: ...
    def dims(self, key: str) -> Tuple[int, int]: ...  # (d_in, d_out)
    def set_lora(self, key: str, A: Matrix, B: Matrix) -> None: ...  # A [max_rank, d_in], B [d_out, max_rank]
    def zero(self, key: str) -> None: ...
    def flush(self) -> None: ...


class CPUBufferTarget:
    """Deterministic CPU buffer target (tests / dry runs). Same fixed-shape, zero-initialised contract as the MLX target."""

    def __init__(self, dims: Mapping[str, Tuple[int, int]], max_rank: int = 32):
        self.max_rank = int(max_rank)
        self._dims = dict(dims)
        self.A: Dict[str, Matrix] = {}
        self.B: Dict[str, Matrix] = {}
        self.flushes = 0
        for k in self._dims:
            self.zero(k)

    def keys(self) -> List[str]:
        return list(self._dims)

    def dims(self, key: str) -> Tuple[int, int]:
        return self._dims[key]

    def set_lora(self, key: str, A: Matrix, B: Matrix) -> None:
        d_in, d_out = self._dims[key]
        if A.shape != (self.max_rank, d_in) or B.shape != (d_out, self.max_rank):
            raise ValueError(f"{key}: buffer shape mismatch A{A.shape} B{B.shape}")
        self.A[key], self.B[key] = A, B

    def zero(self, key: str) -> None:
        d_in, d_out = self._dims[key]
        self.A[key], self.B[key] = Matrix(self.max_rank, d_in), Matrix(d_out, self.max_rank)

    def flush(self) -> None:
        self.flushes += 1

    def all_zero(self) -> bool:
        return all(m.is_zero() for m in (*self.A.values(), *self.B.values()))

    def snapshot(self) -> Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]:
        return {k: (tuple(self.A[k].data), tuple(self.B[k].data)) for k in self._dims}


# ----------------------------------------------------------------------------------------------- adapter
class WeightKBAdapter:
    """Registry-driven atom cache + fixed-slot activation over an :class:`AtomBufferTarget`."""

    def __init__(self, target: AtomBufferTarget, kb_dir: Optional[str] = None, *, registry: Optional[dict] = None,
                 verify_sha: bool = True, preload: bool = False):
        self.target, self.kb_dir, self.verify_sha = target, kb_dir, verify_sha
        if registry is None and kb_dir:
            with open(os.path.join(kb_dir, S.REGISTRY_FILE), encoding="utf-8") as f:
                registry = json.load(f)
        self.registry: dict = registry or {"schema": S.SCHEMA, "atoms": []}
        if self.registry["atoms"]:
            S.validate_registry(self.registry)
        self.atoms: Dict[str, dict] = {a["atom_id"]: a for a in self.registry["atoms"]}
        self.cache: Dict[str, Dict[str, Tuple[Matrix, Matrix]]] = {}
        self.active: List[Tuple[str, float]] = []
        if preload:
            for aid, a in self.atoms.items():
                if a.get("status") == "active":
                    self.load_atom(aid)

    # ------------------------------------------------------------------ atoms
    def load_atom(self, atom_id: str) -> Dict[str, Tuple[Matrix, Matrix]]:
        """Verify SHA-256 against the registry BEFORE parsing; any mismatch/missing file raises IntegrityError."""
        if atom_id in self.cache:
            return self.cache[atom_id]
        a = self.atoms.get(atom_id)
        if a is None:
            raise KeyError(f"unknown atom {atom_id!r}")
        if a.get("status") != "active":
            raise ValueError(f"atom {atom_id} is {a.get('status')}")
        if not self.kb_dir:
            raise KeyError(f"atom {atom_id} is not registered in memory and no kb_dir is set")
        path = os.path.join(self.kb_dir, a["adapter_file"])
        if self.verify_sha:
            want = a.get("adapter_sha256")
            if not want or not os.path.exists(path) or S.sha256_file(path) != want:
                raise IntegrityError(f"sha256 mismatch for atom {atom_id}")
        try:
            factors = S.load_atom(path)
        except (S.SchemaError, OSError) as e:
            raise IntegrityError(f"atom {atom_id}: {e}") from e
        out = self._bind(atom_id, factors)
        self.cache[atom_id] = out
        return out

    def register_atom(self, atom_id: str, factors: S.Factors, meta: Optional[dict] = None) -> None:
        """Insert an in-memory atom (tests, sleep tooling). Tensors are rounded to bf16 like a stored atom."""
        S.check_factors(factors)
        self.cache[atom_id] = self._bind(atom_id, {n: (A.bf16(), B.bf16()) for n, (A, B) in factors.items()})
        self.atoms.setdefault(atom_id, {"atom_id": atom_id, "status": "active", **(meta or {})})

    def _bind(self, atom_id: str, factors: S.Factors) -> Dict[str, Tuple[Matrix, Matrix]]:
        have = set(self.target.keys())
        out: Dict[str, Tuple[Matrix, Matrix]] = {}
        for n, (A, B) in factors.items():
            key = target_key(n)
            if key not in have:
                raise KeyError(f"atom {atom_id} targets {key} which is not wrapped in this model")
            d_in, d_out = self.target.dims(key)
            if A.cols != d_in or B.rows != d_out:
                raise ValueError(f"atom {atom_id} {key}: dims A{A.shape} B{B.shape} != (d_in={d_in}, d_out={d_out})")
            out[key] = (A, B)
        return out

    # ------------------------------------------------------------------ slots
    def _apply(self) -> None:
        per_mod: Dict[str, List[Tuple[Matrix, Matrix]]] = {}
        for aid, w in self.active:
            for key, (A, B) in self.cache[aid].items():
                per_mod.setdefault(key, []).append((A, B if w == 1.0 else B.scaled(w).bf16()))
        cap = self.target.max_rank
        for key, parts in per_mod.items():
            r = sum(A.rows for A, _ in parts)
            if r > cap:
                raise ValueError(f"active atoms need rank {r} > max_rank {cap} at {key}")
        for key in self.target.keys():
            parts = per_mod.get(key)
            if not parts:
                self.target.zero(key)
                continue
            comp = compose_factors([{key: p} for p in parts], cap)
            A, B = comp[key]
            self.target.set_lora(key, A, B)
        self.target.flush()

    @staticmethod
    def _timed(fn: Callable[[], None]) -> float:
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1e3

    def activate(self, atom_ids: Sequence[str], weights: Optional[Sequence[float]] = None) -> float:
        ids = list(atom_ids)
        ws = [float(w) for w in weights] if weights is not None else [1.0] * len(ids)
        if len(ws) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("weights/atom_ids mismatch or duplicate atom ids")
        for aid in ids:  # verify + load everything first: a bad atom leaves the current slots untouched
            self.load_atom(aid)
        prev = self.active

        def go() -> None:
            self.active = list(zip(ids, ws))
            try:
                self._apply()
            except BaseException:
                self.active = prev
                raise
        return self._timed(go)

    def swap_atoms(self, old: Union[str, Sequence[str]], new: Union[str, Sequence[str]]) -> float:
        """Replace ``old`` by ``new`` (position-wise, keeping the old slot weight), e.g. ``v1 -> v2``. New atoms are
        verified before any buffer changes."""
        olds = [old] if isinstance(old, str) else list(old)
        news = [new] if isinstance(new, str) else list(new)
        if len(olds) != len(news):
            raise ValueError("swap_atoms needs the same number of old and new atoms")
        for n in news:
            self.load_atom(n)
        cur = list(self.active)
        mapping = dict(zip(olds, news))
        weights = dict(cur)
        nxt = [((mapping[a], w) if a in mapping else (a, w)) for a, w in cur]
        nxt += [(n, weights.get(o, 1.0)) for o, n in mapping.items() if o not in weights]
        seen: set = set()
        nxt = [(a, w) for a, w in nxt if not (a in seen or seen.add(a))]

        def go() -> None:
            self.active = nxt
            try:
                self._apply()
            except BaseException:
                self.active = cur
                raise
            for o in olds:
                self.cache.pop(o, None)
        return self._timed(go)

    def revoke_atoms(self, atom_ids: Union[str, Sequence[str]]) -> float:
        """Exact unlearning: drop from the active slots, mark revoked, evict cached tensors, rebuild (zero) the buffers."""
        ids = [atom_ids] if isinstance(atom_ids, str) else list(atom_ids)

        def go() -> None:
            self.active = [(a, w) for a, w in self.active if a not in ids]
            for aid in ids:
                if aid in self.atoms:
                    self.atoms[aid]["status"] = "revoked"
                self.cache.pop(aid, None)
            self._apply()
        return self._timed(go)

    def clear_atoms(self) -> float:
        def go() -> None:
            self.active = []
            for key in self.target.keys():
                self.target.zero(key)
            self.target.flush()
        return self._timed(go)

    @property
    def active_ids(self) -> List[str]:
        return [a for a, _ in self.active]


WeightKBMLXAdapter = WeightKBAdapter  # the live MLX adapter is this class driving an MLXBufferTarget


# ----------------------------------------------------------------------------------------------- lease gate
def _require_lease(lease: Optional[Lease]) -> Lease:
    """A granted lease or GPUBusy. Runs before any mlx / lfm3_mlx import."""
    if lease is None:
        return require_gpu_free()
    if not isinstance(lease, Lease):
        raise GPUBusy("lease must be an engram.gate_client.Lease")
    why = forbidden_config()
    if why:
        raise GPUBusy(f"forbidden configuration: {why}")
    return lease


class MLXRuntime:
    """Handle to the lazily imported MLX modules and the classes built on them."""

    def __init__(self, mx: Any, nn: Any):
        self.mx, self.nn = mx, nn
        self.LoRAQuantLinear = _define_lora_quant_linear(mx, nn)


_RUNTIME: Optional[MLXRuntime] = None


def load_mlx_runtime(lease: Optional[Lease] = None, lfm3_mlx_dir: Optional[str] = None) -> MLXRuntime:
    """Gate FIRST (``require_gpu_free()`` or an explicit Lease), then import mlx. ``lfm3_mlx_dir`` / ``LFM3_MLX_DIR`` is
    only added to ``sys.path`` when it is an existing directory."""
    global _RUNTIME
    _require_lease(lease)
    if _RUNTIME is None:
        d = lfm3_mlx_dir or os.environ.get(LFM3_MLX_ENV)
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
        import mlx.core as mx  # noqa: PLC0415
        import mlx.nn as nn  # noqa: PLC0415
        _RUNTIME = MLXRuntime(mx, nn)
    return _RUNTIME


def _define_lora_quant_linear(mx: Any, nn: Any):
    def _dims(base) -> Tuple[int, int]:
        if isinstance(base, nn.QuantizedLinear):
            return base.scales.shape[1] * base.group_size, base.weight.shape[0]
        d_out, d_in = base.weight.shape
        return d_in, d_out

    class LoRAQuantLinear(nn.Module):
        """y = base(x) + (x @ lora_A.T) @ lora_B.T with fixed-capacity zero-initialised buffers (== base when zero)."""

        def __init__(self, base, max_rank: int = 32):
            super().__init__()
            self.base = base
            self.max_rank = max_rank
            self.d_in, self.d_out = _dims(base)
            self.zero()

        def set_lora(self, A, B) -> None:
            self.lora_A, self.lora_B = A, B

        def zero(self) -> None:
            self.lora_A = mx.zeros((self.max_rank, self.d_in), dtype=mx.bfloat16)
            self.lora_B = mx.zeros((self.d_out, self.max_rank), dtype=mx.bfloat16)

        def __call__(self, x):
            return self.base(x) + (x @ self.lora_A.T) @ self.lora_B.T

    return LoRAQuantLinear


def __getattr__(name: str):
    if name == "LoRAQuantLinear":  # gated: touching the class means touching mlx
        return load_mlx_runtime().LoRAQuantLinear
    raise AttributeError(name)


def _get(model: Any, path: str):
    obj = model
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _set(model: Any, path: str, new: Any) -> None:
    parent, name = path.rsplit(".", 1)
    setattr(_get(model, parent), name, new)


class MLXBufferTarget:
    """:class:`AtomBufferTarget` over a model whose target linears are wrapped in ``LoRAQuantLinear``."""

    def __init__(self, rt: MLXRuntime, model: Any, *, max_rank: int = 32, modules: Sequence[str] = DEFAULT_MODULES):
        self.rt, self.model, self.max_rank = rt, model, int(max_rank)
        self.layers: Dict[str, Any] = {}
        cls = rt.LoRAQuantLinear
        for li, layer in enumerate(model.layers):
            for mod in sorted(set(modules)):
                try:
                    base = _get(layer, mod)
                except (AttributeError, IndexError, KeyError):
                    continue
                if isinstance(base, cls):
                    w = base
                elif isinstance(base, (rt.nn.Linear, rt.nn.QuantizedLinear)):
                    w = cls(base, self.max_rank)
                    _set(layer, f"{mod}", w)
                else:
                    continue
                self.layers[f"{li}.{mod}"] = w
        rt.mx.eval(model.parameters())

    def keys(self) -> List[str]:
        return list(self.layers)

    def dims(self, key: str) -> Tuple[int, int]:
        lin = self.layers[key]
        return lin.d_in, lin.d_out

    def set_lora(self, key: str, A: Matrix, B: Matrix) -> None:
        mx = self.rt.mx
        self.layers[key].set_lora(mx.array(A.data, dtype=mx.float32).reshape(A.shape).astype(mx.bfloat16),
                                  mx.array(B.data, dtype=mx.float32).reshape(B.shape).astype(mx.bfloat16))

    def zero(self, key: str) -> None:
        self.layers[key].zero()

    def flush(self) -> None:
        self.rt.mx.eval([t for lin in self.layers.values() for t in (lin.lora_A, lin.lora_B)])


def attach_weight_kb(model: Any, kb_dir: str, *, lease: Optional[Lease] = None, lfm3_mlx_dir: Optional[str] = None,
                     max_rank: int = 32, modules: Sequence[str] = DEFAULT_MODULES, verify_sha: bool = True,
                     preload: bool = True) -> WeightKBAdapter:
    """Wrap ``model``'s target linears and return the hot-swap adapter. Refuses (GPUBusy) before importing mlx unless a
    broker lease is granted (``require_gpu_free()``) or an explicit ``Lease`` is passed."""
    rt = load_mlx_runtime(lease, lfm3_mlx_dir)
    return WeightKBAdapter(MLXBufferTarget(rt, model, max_rank=max_rank, modules=modules), kb_dir,
                           verify_sha=verify_sha, preload=preload)


def weight_kb_decoder(model: Any, *, lease: Optional[Lease] = None, lfm3_mlx_dir: Optional[str] = None, B: int = 1,
                      fuse: Sequence[str] = ("sconv", "attn")):
    """Build a ``Dec13`` whose compiled step re-reads the model state, so swapping LoRA buffers is a pure data update
    (no recompilation). Gated like :func:`attach_weight_kb`; ``lfm3_mlx`` is imported only after the gate."""
    rt = load_mlx_runtime(lease, lfm3_mlx_dir)
    from lfm3_mlx.model import Dec13  # noqa: PLC0415

    class WeightKBDec13(Dec13):
        def __init__(self, m: Any, B: int, fuse: Sequence[str]):
            super().__init__(m, B=B, fuse=tuple(fuse))
            self.step_c = rt.mx.compile(self._step, inputs=m.state, outputs=m.state)

    return WeightKBDec13(model, B, fuse)
