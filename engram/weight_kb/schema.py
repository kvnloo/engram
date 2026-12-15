"""Weight-KB v1 schema: atom file contract, registry record contract and a standalone pure-stdlib safetensors codec.

Atom file ``atoms/<atom_id>.safetensors`` (bf16)::

    model.layers.<L>.feed_forward.<w1|w2|w3>.lora_A   [r, d_in]   (already right-multiplied by the projector: A~ = A P_j)
    model.layers.<L>.feed_forward.<w1|w2|w3>.lora_B   [d_out, r]  (LoRA scale alpha/r baked in)

Semantics: ``dW = B @ A``; ``y = base(x) + (x @ A.T) @ B.T``. Default layers 4..21, rank 8 -> ~8.4 MB per atom at
hidden 2048 / intermediate 7680.

Tensors are held as :class:`Matrix` (row-major python floats). numpy is only ever imported lazily, inside bulk
bf16 conversion, and only when it is already installed; results are bit-identical to the stdlib path.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "weight_kb/v1"
REGISTRY_FILE = "weight_kb_registry.json"
ATOM_DIR = "atoms"
DEFAULT_LAYERS: Tuple[int, ...] = tuple(range(4, 22))
DEFAULT_MODULES: Tuple[str, ...] = ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3")
DEFAULT_RANK = 8
STATUSES = ("active", "revoked", "consolidated")
KEY_PREFIX = "model."

REQUIRED_FIELDS = ("atom_id", "topic_id", "version", "status", "supersedes", "rank", "target_layers", "target_modules", "adapter_file",
                   "adapter_sha256", "adapter_bytes", "dossier_file", "dossier_sha256", "keywords", "summary", "provenance",
                   "subspace_signature", "canary_receipt")

_NUMPY_MIN_ELEMS = 4096


class SchemaError(ValueError):
    pass


# --------------------------------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------------------------------
def canon_name(layer: int, module: str) -> str:
    """``(4, "feed_forward.w1")`` -> ``layers.4.feed_forward.w1``."""
    return f"layers.{int(layer)}.{module}"


def split_canon(name: str) -> Tuple[int, str]:
    try:
        head, li, mod = name.split(".", 2)
        if head != "layers":
            raise ValueError
        return int(li), mod
    except ValueError:
        raise SchemaError(f"not a canonical target name: {name!r}") from None


def atom_key(name: str, part: str) -> str:
    """``layers.4.feed_forward.w1``, ``A`` -> ``model.layers.4.feed_forward.w1.lora_A``."""
    if part not in ("A", "B"):
        raise SchemaError(part)
    return f"{KEY_PREFIX}{name}.lora_{part}"


def parse_atom_key(key: str) -> Tuple[str, str]:
    """``model.layers.4.feed_forward.w1.lora_A`` -> (``layers.4.feed_forward.w1``, ``A``)."""
    if not key.startswith(KEY_PREFIX) or not (key.endswith(".lora_A") or key.endswith(".lora_B")):
        raise SchemaError(f"not an atom key: {key!r}")
    return key[len(KEY_PREFIX):-len(".lora_A")], key[-1]


def module_group(module: str) -> str:
    """Input-activation group of a target module: w1/w3 read ``mlp_in``, w2 reads ``down_in``."""
    m = module.split(".")[-1]
    if m in ("w1", "w3"):
        return "mlp_in"
    if m == "w2":
        return "down_in"
    raise SchemaError(f"unsupported target module {module!r}")


def module_dims(module: str, hidden: int, inter: int) -> Tuple[int, int]:
    """-> (d_out, d_in)."""
    return (hidden, inter) if module.split(".")[-1] == "w2" else (inter, hidden)


def target_names(layers: Sequence[int] = DEFAULT_LAYERS, modules: Sequence[str] = DEFAULT_MODULES) -> List[str]:
    return [canon_name(li, m) for li in layers for m in modules]


def expected_atom_bytes(hidden: int = 2048, inter: int = 7680, rank: int = DEFAULT_RANK, layers: Sequence[int] = DEFAULT_LAYERS,
                        modules: Sequence[str] = DEFAULT_MODULES) -> int:
    n = 0
    for _ in layers:
        for m in modules:
            o, i = module_dims(m, hidden, inter)
            n += rank * i + o * rank
    return 2 * n


# --------------------------------------------------------------------------------------------------
# Matrix + bf16
# --------------------------------------------------------------------------------------------------
class Matrix:
    """Dense row-major float matrix (pure python). ``data`` has ``rows * cols`` floats."""

    __slots__ = ("rows", "cols", "data")

    def __init__(self, rows: int, cols: int, data: Optional[Sequence[float]] = None):
        self.rows, self.cols = int(rows), int(cols)
        if data is None:
            data = [0.0] * (self.rows * self.cols)
        if len(data) != self.rows * self.cols:
            raise SchemaError(f"matrix data length {len(data)} != {self.rows}x{self.cols}")
        self.data: List[float] = [float(x) for x in data]

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[float]]) -> "Matrix":
        r = len(rows)
        c = len(rows[0]) if r else 0
        if any(len(x) != c for x in rows):
            raise SchemaError("ragged rows")
        return cls(r, c, [v for row in rows for v in row])

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.rows, self.cols)

    def tolist(self) -> List[List[float]]:
        return [self.data[i * self.cols:(i + 1) * self.cols] for i in range(self.rows)]

    def is_zero(self) -> bool:
        return all(x == 0.0 for x in self.data)

    def bf16(self) -> "Matrix":
        """Round-trip through bf16 (what a stored atom will hold)."""
        return Matrix(self.rows, self.cols, bf16_decode(bf16_encode(self.data)))

    def scaled(self, w: float) -> "Matrix":
        return Matrix(self.rows, self.cols, [x * w for x in self.data])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Matrix) and self.shape == other.shape and self.data == other.data

    def __repr__(self) -> str:
        return f"Matrix({self.rows}x{self.cols})"

    __hash__ = None  # type: ignore[assignment]


def _numpy():
    """numpy if it is already installed, else None. Imported lazily and only for bulk conversion."""
    try:
        import numpy  # noqa: PLC0415
        return numpy
    except Exception:
        return None


def _f32_to_bf16_bits(x: float) -> int:
    try:
        u = struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        u = 0x7F800000 if x > 0 else 0xFF800000
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF):
        return 0x7FC0  # canonical quiet NaN
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16_encode(values: Sequence[float]) -> bytes:
    """floats -> little-endian bf16 bytes (round-to-nearest-even)."""
    n = len(values)
    if n >= _NUMPY_MIN_ELEMS and (np := _numpy()) is not None:
        a = np.asarray(values, dtype=np.float32)
        u = a.view(np.uint32)
        r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        nan = np.isnan(a)
        if nan.any():
            r[nan] = 0x7FC0
        return r.tobytes()
    return struct.pack(f"<{n}H", *[_f32_to_bf16_bits(x) for x in values])


def bf16_decode(raw: bytes) -> List[float]:
    n = len(raw) // 2
    if len(raw) != 2 * n:
        raise SchemaError("odd bf16 byte length")
    if n >= _NUMPY_MIN_ELEMS and (np := _numpy()) is not None:
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
        return u.view(np.float32).astype(np.float64).tolist()
    halves = struct.unpack(f"<{n}H", raw)
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *[h << 16 for h in halves])))


def _f16_decode(raw: bytes) -> List[float]:
    return list(struct.unpack(f"<{len(raw) // 2}e", raw))


_ITEM = {"BF16": 2, "F16": 2, "F32": 4}


# --------------------------------------------------------------------------------------------------
# safetensors (standalone; byte-compatible with the reference writer)
# --------------------------------------------------------------------------------------------------
def write_safetensors(path: str, tensors: Dict[str, Matrix], metadata: Optional[Dict[str, str]] = None) -> None:
    """Atomic (tmp + fsync + os.replace) safetensors writer; BF16 2-D tensors, keys sorted, 8-byte aligned header."""
    hdr: Dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    blobs = []
    for k in sorted(tensors):
        m = tensors[k]
        if not isinstance(m, Matrix):
            raise SchemaError(f"{k}: expected Matrix, got {type(m).__name__}")
        b = bf16_encode(m.data)
        hdr[k] = {"dtype": "BF16", "shape": [m.rows, m.cols], "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for b in blobs:
                f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_safetensors_header(path: str) -> Tuple[Dict[str, Any], int]:
    """-> (header dict incl. optional ``__metadata__``, absolute offset where tensor data starts). Validates bounds."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SchemaError("truncated safetensors file")
        n = struct.unpack("<Q", raw)[0]
        if n > size - 8 or n > (1 << 30):
            raise SchemaError("safetensors header length out of range")
        try:
            hdr = json.loads(f.read(n))
        except ValueError as e:
            raise SchemaError(f"bad safetensors header: {e}") from None
    if not isinstance(hdr, dict):
        raise SchemaError("safetensors header is not an object")
    data_start = 8 + n
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        try:
            s, e = v["data_offsets"]
            if not (0 <= s <= e and data_start + e <= size):
                raise ValueError
            if v["dtype"] not in _ITEM:
                raise SchemaError(f"{k}: unsupported dtype {v['dtype']!r}")
            if len(v["shape"]) != 2 or (e - s) != _ITEM[v["dtype"]] * v["shape"][0] * v["shape"][1]:
                raise ValueError
        except SchemaError:
            raise
        except (KeyError, TypeError, ValueError):
            raise SchemaError(f"{k}: malformed tensor entry") from None
    return hdr, data_start


def read_safetensors(path: str) -> Tuple[Dict[str, Matrix], Dict[str, str], Dict[str, str]]:
    """-> (tensors, metadata, dtypes). BF16/F16/F32 2-D tensors decode to :class:`Matrix`."""
    hdr, start = read_safetensors_header(path)
    meta = hdr.pop("__metadata__", {}) or {}
    out: Dict[str, Matrix] = {}
    dts: Dict[str, str] = {}
    with open(path, "rb") as f:
        for k, v in hdr.items():
            s, e = v["data_offsets"]
            f.seek(start + s)
            raw = f.read(e - s)
            r, c = v["shape"]
            if v["dtype"] == "BF16":
                vals = bf16_decode(raw)
            elif v["dtype"] == "F16":
                vals = _f16_decode(raw)
            else:
                vals = list(struct.unpack(f"<{len(raw) // 4}f", raw))
            out[k] = Matrix(r, c, vals)
            dts[k] = v["dtype"]
    return out, meta, dts


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------
# atoms
# --------------------------------------------------------------------------------------------------
Factors = Dict[str, Tuple[Matrix, Matrix]]      # canon name -> (A [r, d_in], B [d_out, r])


def check_factors(factors: Factors) -> int:
    """Validate shapes/ranks/finiteness; -> rank (all linears must share it)."""
    if not factors:
        raise SchemaError("empty atom")
    ranks = set()
    for n, (A, B) in factors.items():
        _, mod = split_canon(n)
        module_group(mod)
        if not isinstance(A, Matrix) or not isinstance(B, Matrix) or A.rows != B.cols:
            raise SchemaError(f"{n}: bad factor shapes")
        ranks.add(A.rows)
        if not all(math.isfinite(x) for x in A.data) or not all(math.isfinite(x) for x in B.data):
            raise SchemaError(f"{n}: non-finite factor")
    if len(ranks) != 1:
        raise SchemaError(f"mixed ranks {sorted(ranks)}")
    return ranks.pop()


def save_atom(path: str, factors: Factors, metadata: Optional[Dict[str, Any]] = None) -> Tuple[str, int]:
    """Write an atom file (bf16). -> (sha256, bytes)."""
    check_factors(factors)
    T: Dict[str, Matrix] = {}
    for n, (A, B) in factors.items():
        T[atom_key(n, "A")] = A
        T[atom_key(n, "B")] = B
    meta = {"schema": SCHEMA, "semantics": "dW=B@A; y=base(x)+(x@A.T)@B.T; A pre-multiplied by P_j; B carries alpha/r"}
    meta.update({k: (json.dumps(v) if not isinstance(v, str) else v) for k, v in (metadata or {}).items()})
    write_safetensors(path, T, meta)
    return sha256_file(path), os.path.getsize(path)


def load_atom(path: str) -> Factors:
    T, _, dts = read_safetensors(path)
    parts: Dict[str, Dict[str, Matrix]] = {}
    for k, v in T.items():
        n, p = parse_atom_key(k)
        if dts[k] != "BF16":
            raise SchemaError(f"{k}: atom tensors must be bf16 (got {dts[k]})")
        parts.setdefault(n, {})[p] = v
    out: Factors = {}
    for n, d in parts.items():
        if set(d) != {"A", "B"}:
            raise SchemaError(f"{n}: missing lora_A or lora_B")
        out[n] = (d["A"], d["B"])
    check_factors(out)
    return out


# --------------------------------------------------------------------------------------------------
# registry records
# --------------------------------------------------------------------------------------------------
def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_atom_record(atom_id: str, topic_id: str, version: int, *, rank: int, target_layers: Sequence[int], target_modules: Sequence[str],
                    keywords: Sequence[str] = (), summary: str = "", dossier_file: Optional[str] = None, dossier_sha256: Optional[str] = None,
                    sources: Sequence[str] = (), ttl_days: Optional[int] = None, supersedes: Optional[str] = None,
                    gamma: float = 0.0, beta: float = 0.0, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rec = {
        "atom_id": atom_id, "topic_id": topic_id, "version": int(version), "status": "active", "supersedes": supersedes,
        "rank": int(rank), "target_layers": [int(x) for x in target_layers], "target_modules": list(target_modules),
        "adapter_file": f"{ATOM_DIR}/{atom_id}.safetensors", "adapter_sha256": None, "adapter_bytes": None,
        "dossier_file": dossier_file, "dossier_sha256": dossier_sha256, "keywords": list(keywords), "summary": summary,
        "provenance": {"sources": list(sources), "updated_at": now_iso(), "ttl_days": ttl_days},
        "subspace_signature": {"gamma": float(gamma), "beta": float(beta), "base_hessian_leakage": None, "pairwise_overlap": {}},
        "canary_receipt": None,
    }
    if extra:
        rec.update(extra)
    return rec


def validate_atom_record(rec: Dict[str, Any]) -> None:
    miss = [k for k in REQUIRED_FIELDS if k not in rec]
    if miss:
        raise SchemaError(f"atom record missing {miss}")
    if rec["status"] not in STATUSES:
        raise SchemaError(f"bad status {rec['status']!r}")
    if not isinstance(rec["version"], int) or isinstance(rec["version"], bool):
        raise SchemaError("version must be int")
    for k in ("sources", "updated_at", "ttl_days"):
        if k not in rec["provenance"]:
            raise SchemaError(f"provenance.{k} missing")
    for k in ("gamma", "beta", "base_hessian_leakage", "pairwise_overlap"):
        if k not in rec["subspace_signature"]:
            raise SchemaError(f"subspace_signature.{k} missing")
    af = rec["adapter_file"]
    if not isinstance(af, str) or not af.startswith(ATOM_DIR + "/") or ".." in af.split("/") or os.path.isabs(af):
        raise SchemaError("adapter_file must live under atoms/")


def validate_registry(doc: Dict[str, Any]) -> None:
    if doc.get("schema") != SCHEMA:
        raise SchemaError(f"registry schema {doc.get('schema')!r} != {SCHEMA}")
    atoms = doc.get("atoms")
    if not isinstance(atoms, list):
        raise SchemaError("registry atoms must be a list")
    for a in atoms:
        if not isinstance(a, dict) or "atom_id" not in a:
            raise SchemaError("atom record missing atom_id")
    ids = [a["atom_id"] for a in atoms]
    if len(ids) != len(set(ids)):
        raise SchemaError("duplicate atom ids")
    for a in atoms:
        validate_atom_record(a)
        if a["supersedes"] is not None and a["supersedes"] not in ids:
            raise SchemaError(f"{a['atom_id']} supersedes unknown atom {a['supersedes']}")
