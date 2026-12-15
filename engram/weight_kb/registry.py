"""Weight-KB registry (``weight_kb/v1``): atomic add / compose / swap / revoke / consolidate, SHA-256 verification, collision matrix.

Layout of a KB directory::

    <kb_dir>/weight_kb_registry.json          {"schema": "weight_kb/v1", "generation": N, "atoms": [...]}
    <kb_dir>/atoms/<atom_id>.safetensors      bf16 LoRA factors (schema.save_atom contract)
    <kb_dir>/dossiers/...                     optional dossier text + corpus_chunks.json (router input)

Every mutation rewrites the manifest with tmp + fsync + os.replace, so readers only ever see a complete manifest.
"Active" = status == "active" and not superseded by another active atom. Pure stdlib; numpy is used for the collision
matrix only when it happens to be installed and the matrices are large.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import schema as S
from .schema import Matrix


class RegistryError(RuntimeError):
    pass


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_json(path: str, doc: Dict[str, Any]) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    _fsync_dir(d)


def _gram_sq(A: Matrix, B: Matrix) -> float:
    """||A @ B.T||_F^2 for A [ra, d], B [rb, d]."""
    if A.rows * B.rows * A.cols >= 200_000:
        try:
            import numpy as np  # noqa: PLC0415 (optional accelerator)
            a = np.asarray(A.data, dtype=np.float64).reshape(A.rows, A.cols)
            b = np.asarray(B.data, dtype=np.float64).reshape(B.rows, B.cols)
            return float(np.sum((a @ b.T) ** 2))
        except ImportError:
            pass
    total = 0.0
    bd, d = B.data, A.cols
    for i in range(A.rows):
        ra = A.data[i * d:(i + 1) * d]
        for j in range(B.rows):
            rb = bd[j * d:(j + 1) * d]
            total += math.fsum(x * y for x, y in zip(ra, rb)) ** 2
    return total


def overlap_score(Fa: S.Factors, Fb: S.Factors) -> float:
    """Normalised subspace collision: sqrt(sum_l ||A_a A_b^T||_F^2) / sqrt(sum_l ||A_a||^2 ||A_b||^2) over shared linears
    (0 = orthogonal read directions, 1 = identical)."""
    num = den = 0.0
    for n in sorted(set(Fa) & set(Fb)):
        A, B = Fa[n][0], Fb[n][0]
        if A.cols != B.cols:
            continue
        num += _gram_sq(A, B)
        den += math.fsum(x * x for x in A.data) * math.fsum(x * x for x in B.data)
    return math.sqrt(num / den) if den > 0 else 0.0


def compose_factors(per: List[S.Factors], r_max: Optional[int]) -> S.Factors:
    names = sorted(set().union(*[set(f) for f in per])) if per else []
    out: S.Factors = {}
    for n in names:
        As: List[Matrix] = []
        Bs: List[Matrix] = []
        for f in per:
            if n in f:
                As.append(f[n][0])
                Bs.append(f[n][1])
        d_in, d_out = As[0].cols, Bs[0].rows
        if any(a.cols != d_in for a in As) or any(b.rows != d_out for b in Bs):
            raise RegistryError(f"{n}: atoms disagree on d_in/d_out")
        r = sum(a.rows for a in As)
        adata = [x for a in As for x in a.data]
        bdata: List[float] = []
        for i in range(d_out):  # hstack of B_i: row i of each, concatenated
            for b in Bs:
                bdata.extend(b.data[i * b.cols:(i + 1) * b.cols])
        if r_max is not None:
            if r > r_max:
                raise RegistryError(f"{n}: composed rank {r} > r_max {r_max}")
            adata.extend([0.0] * ((r_max - r) * d_in))
            padded: List[float] = []
            for i in range(d_out):
                padded.extend(bdata[i * r:(i + 1) * r])
                padded.extend([0.0] * (r_max - r))
            bdata, r = padded, r_max
        out[n] = (Matrix(r, d_in, adata), Matrix(d_out, r, bdata))
    return out


class WeightKBRegistry:
    def __init__(self, root: str, create: bool = True):
        self.root = os.path.abspath(root)
        self.path = os.path.join(self.root, S.REGISTRY_FILE)
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.doc = json.load(f)
            S.validate_registry(self.doc)
        elif create:
            os.makedirs(os.path.join(self.root, S.ATOM_DIR), exist_ok=True)
            self.doc = {"schema": S.SCHEMA, "generation": 0, "atoms": []}
            self._save()
        else:
            raise RegistryError(f"no registry at {self.path}")

    # ---------------------------------------------------------------- persistence
    def _save(self) -> None:
        """Validate a candidate copy first; only a valid manifest is published (and only then is the in-memory generation bumped)."""
        cand = copy.deepcopy(self.doc)
        cand["generation"] = int(cand.get("generation", 0)) + 1
        S.validate_registry(cand)
        _atomic_json(self.path, cand)
        self.doc["generation"] = cand["generation"]

    def reload(self) -> "WeightKBRegistry":
        return WeightKBRegistry(self.root, create=False)

    def copy_to(self, dst: str) -> "WeightKBRegistry":
        """Scratch copy (what-if revoke experiments)."""
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(self.root, dst)
        return WeightKBRegistry(dst, create=False)

    # ---------------------------------------------------------------- queries
    @property
    def atoms(self) -> List[Dict[str, Any]]:
        return self.doc["atoms"]

    def get(self, atom_id: str) -> Dict[str, Any]:
        for a in self.atoms:
            if a["atom_id"] == atom_id:
                return a
        raise RegistryError(f"unknown atom {atom_id!r}")

    def has(self, atom_id: str) -> bool:
        return any(a["atom_id"] == atom_id for a in self.atoms)

    def active_atoms(self) -> List[Dict[str, Any]]:
        live = {a["atom_id"] for a in self.atoms if a["status"] == "active"}
        superseded = {a["supersedes"] for a in self.atoms if a["atom_id"] in live and a["supersedes"]}
        return [a for a in self.atoms if a["atom_id"] in live and a["atom_id"] not in superseded]

    def active_for_topic(self, topic_id: str) -> Optional[Dict[str, Any]]:
        xs = [a for a in self.active_atoms() if a["topic_id"] == topic_id]
        if len(xs) > 1:
            raise RegistryError(f"topic {topic_id} has {len(xs)} active atoms")
        return xs[0] if xs else None

    def adapter_path(self, atom_id: str) -> str:
        return os.path.join(self.root, self.get(atom_id)["adapter_file"])

    # ---------------------------------------------------------------- verification
    def verify(self, atom_id: Optional[str] = None) -> Dict[str, bool]:
        """SHA-256 check of adapter (and dossier when recorded). -> {atom_id: ok}; never raises."""
        out = {}
        for a in self.atoms if atom_id is None else [self.get(atom_id)]:
            ok = True
            p = os.path.join(self.root, a["adapter_file"])
            if a["status"] == "active" or os.path.exists(p):
                ok = os.path.exists(p) and a["adapter_sha256"] is not None and S.sha256_file(p) == a["adapter_sha256"]
            if ok and a.get("dossier_file") and a.get("dossier_sha256"):
                dp = os.path.join(self.root, a["dossier_file"])
                ok = os.path.exists(dp) and S.sha256_file(dp) == a["dossier_sha256"]
            out[a["atom_id"]] = bool(ok)
        return out

    def load(self, atom_id: str, verify: bool = True) -> S.Factors:
        """Load factors; with ``verify`` (default) a missing file or SHA-256 mismatch fails closed."""
        a = self.get(atom_id)
        p = os.path.join(self.root, a["adapter_file"])
        if verify:
            if not os.path.exists(p) or S.sha256_file(p) != a["adapter_sha256"]:
                raise RegistryError(f"sha256 mismatch for {atom_id}")
        return S.load_atom(p)

    # ---------------------------------------------------------------- mutations
    def _stamp_dossier(self, rec: Dict[str, Any]) -> None:
        if rec.get("dossier_file") and not rec.get("dossier_sha256"):
            dp = os.path.join(self.root, rec["dossier_file"])
            if os.path.exists(dp):
                rec["dossier_sha256"] = S.sha256_file(dp)

    def add_atom(self, record: Dict[str, Any], factors: S.Factors, *, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write the atom file then publish the record (file first, manifest second => crash-safe)."""
        rec = copy.deepcopy(record)
        if self.has(rec["atom_id"]):
            raise RegistryError(f"atom {rec['atom_id']} already registered")
        if rec.get("supersedes") and not self.has(rec["supersedes"]):
            raise RegistryError(f"supersedes unknown atom {rec['supersedes']}")
        if rec["status"] == "active" and not rec.get("supersedes") and self.active_for_topic(rec["topic_id"]) is not None:
            raise RegistryError(f"topic {rec['topic_id']} already has an active atom; use swap()")
        rank = S.check_factors(factors)
        if rank != rec["rank"]:
            raise RegistryError(f"record rank {rec['rank']} != factor rank {rank}")
        S.validate_atom_record({**rec, "adapter_sha256": "0", "adapter_bytes": 0})
        path = os.path.join(self.root, rec["adapter_file"])
        sha, nbytes = S.save_atom(path, factors, metadata={"atom_id": rec["atom_id"], "topic_id": rec["topic_id"],
                                                             "version": rec["version"], **(metadata or {})})
        rec["adapter_sha256"], rec["adapter_bytes"] = sha, nbytes
        self._stamp_dossier(rec)
        self.doc["atoms"].append(rec)
        try:
            self._save()
        except BaseException:
            self.doc["atoms"].pop()
            raise
        return rec

    def update_record(self, atom_id: str, **fields) -> Dict[str, Any]:
        a = self.get(atom_id)
        for k, v in fields.items():
            if k in ("subspace_signature", "provenance") and isinstance(v, dict):
                a[k].update(v)
            else:
                a[k] = v
        self._save()
        return a

    def revoke(self, atom_id: str, reason: str = "") -> Dict[str, Any]:
        a = self.get(atom_id)
        if a["status"] == "revoked":
            raise RegistryError(f"{atom_id} already revoked")
        a["status"] = "revoked"
        a["provenance"]["updated_at"] = S.now_iso()
        a["provenance"]["revoked_reason"] = reason
        self._save()
        return a

    def swap(self, old_id: str, record: Dict[str, Any], factors: S.Factors, **kw) -> Dict[str, Any]:
        """v1 -> v2: register the new atom with supersedes=old and revoke old in ONE manifest write."""
        old = self.get(old_id)
        if old["status"] != "active":
            raise RegistryError(f"cannot swap from non-active atom {old_id}")
        rec = copy.deepcopy(record)
        rec["supersedes"] = old_id
        if rec["topic_id"] != old["topic_id"]:
            raise RegistryError("swap must keep topic_id")
        if rec["version"] <= old["version"]:
            raise RegistryError("swap must increase version")
        if self.has(rec["atom_id"]):
            raise RegistryError(f"atom {rec['atom_id']} already registered")
        rank = S.check_factors(factors)
        if rank != rec["rank"]:
            raise RegistryError(f"record rank {rec['rank']} != factor rank {rank}")
        S.validate_atom_record({**rec, "adapter_sha256": "0", "adapter_bytes": 0})
        sha, nbytes = S.save_atom(os.path.join(self.root, rec["adapter_file"]), factors,
                                  metadata={"atom_id": rec["atom_id"], "topic_id": rec["topic_id"], "version": rec["version"],
                                            "supersedes": old_id, **kw.get("metadata", {})})
        rec["adapter_sha256"], rec["adapter_bytes"] = sha, nbytes
        self._stamp_dossier(rec)
        before = copy.deepcopy(old)
        old["status"] = "revoked"
        old["provenance"]["updated_at"] = S.now_iso()
        old["provenance"]["revoked_reason"] = f"superseded by {rec['atom_id']}"
        self.doc["atoms"].append(rec)
        try:
            self._save()
        except BaseException:
            self.doc["atoms"].pop()
            old.clear()
            old.update(before)
            raise
        return rec

    def consolidate(self, atom_ids: Sequence[str], sleep_artifact: str) -> None:
        """Mark atoms as folded into a dense checkpoint (status consolidated; they stop routing)."""
        for i in atom_ids:
            if self.get(i)["status"] != "active":
                raise RegistryError(f"{i} not active")
        for i in atom_ids:
            a = self.get(i)
            a["status"] = "consolidated"
            a["provenance"]["updated_at"] = S.now_iso()
            a["provenance"]["consolidated_into"] = sleep_artifact
        self._save()

    # ---------------------------------------------------------------- composition
    def compose(self, atom_ids: Optional[Sequence[str]] = None, *, r_max: Optional[int] = None, verify: bool = True) -> S.Factors:
        """Concatenate atoms into one block-LoRA: A = vstack(A_i), B = hstack(B_i) so B@A = sum_i B_i A_i.
        ``r_max`` zero-pads to a fixed rank (static shapes for hot swaps)."""
        ids = [a["atom_id"] for a in self.active_atoms()] if atom_ids is None else list(atom_ids)
        return compose_factors([self.load(i, verify=verify) for i in ids], r_max)

    def collision_matrix(self, atom_ids: Optional[Sequence[str]] = None, write: bool = True) -> Tuple[List[str], List[List[float]]]:
        ids = [a["atom_id"] for a in self.active_atoms()] if atom_ids is None else list(atom_ids)
        F = {i: self.load(i) for i in ids}
        n = len(ids)
        M = [[1.0 if a == b else 0.0 for b in range(n)] for a in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                M[a][b] = M[b][a] = overlap_score(F[ids[a]], F[ids[b]])
        if write:
            for a, i in enumerate(ids):
                self.get(i)["subspace_signature"]["pairwise_overlap"] = {ids[b]: round(M[a][b], 6) for b in range(n) if b != a}
            self._save()
        return ids, M


# ------------------------------------------------------------------------ functional API
RegistryLike = Union[WeightKBRegistry, str]


def _reg(r: RegistryLike) -> WeightKBRegistry:
    return r if isinstance(r, WeightKBRegistry) else load_registry(r)


def init_registry(root: str) -> WeightKBRegistry:
    """Create (or open) a KB directory."""
    return WeightKBRegistry(root, create=True)


def load_registry(root: str) -> WeightKBRegistry:
    return WeightKBRegistry(root, create=False)


def add_atom(reg: RegistryLike, record: Dict[str, Any], factors: S.Factors, **kw) -> Dict[str, Any]:
    return _reg(reg).add_atom(record, factors, **kw)


def swap_atom(reg: RegistryLike, old_id: str, record: Dict[str, Any], factors: S.Factors, **kw) -> Dict[str, Any]:
    return _reg(reg).swap(old_id, record, factors, **kw)


def revoke_atom(reg: RegistryLike, atom_id: str, reason: str = "") -> Dict[str, Any]:
    return _reg(reg).revoke(atom_id, reason)


def consolidate_atoms(reg: RegistryLike, atom_ids: Sequence[str], sleep_artifact: str) -> None:
    _reg(reg).consolidate(atom_ids, sleep_artifact)


def compose_atoms(reg: RegistryLike, atom_ids: Optional[Sequence[str]] = None, **kw) -> S.Factors:
    return _reg(reg).compose(atom_ids, **kw)


def active_atoms(reg: RegistryLike) -> List[Dict[str, Any]]:
    return _reg(reg).active_atoms()


def verify_atom(reg: RegistryLike, atom_id: str) -> bool:
    return _reg(reg).verify(atom_id)[atom_id]


def verify_registry(reg: RegistryLike) -> Dict[str, bool]:
    return _reg(reg).verify()


def collision_matrix(reg: RegistryLike, atom_ids: Optional[Sequence[str]] = None, write: bool = True):
    return _reg(reg).collision_matrix(atom_ids, write=write)
