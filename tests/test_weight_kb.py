"""Weight-KB core (pure stdlib): schema, bf16 safetensors, atomic registry, router, import/hygiene guards."""
from __future__ import annotations

import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

from engram.weight_kb import registry as R
from engram.weight_kb import router as RT
from engram.weight_kb import schema as S
from engram.weight_kb.schema import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HID, INTER = 8, 12
LAYERS = (4, 5)


def rand_matrix(rng: random.Random, r: int, c: int) -> Matrix:
    return Matrix(r, c, [rng.uniform(-1, 1) for _ in range(r * c)]).bf16()


def rand_factors(rng: random.Random, rank: int = 2, layers=LAYERS) -> S.Factors:
    F = {}
    for li in layers:
        for m in S.DEFAULT_MODULES:
            d_out, d_in = S.module_dims(m, HID, INTER)
            F[S.canon_name(li, m)] = (rand_matrix(rng, rank, d_in), rand_matrix(rng, d_out, rank))
    return F


def rec(atom_id, topic, version=1, rank=2, keywords=None, summary=None):
    return S.new_atom_record(atom_id, topic, version, rank=rank, target_layers=list(LAYERS), target_modules=list(S.DEFAULT_MODULES),
                             keywords=keywords or [topic], summary=summary or f"{topic} v{version}", sources=["unit-test"])


class TmpCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = t.name
        self.rng = random.Random(0)


class SchemaTests(TmpCase):
    def test_names_and_sizes(self):
        n = S.canon_name(4, "feed_forward.w1")
        self.assertEqual(n, "layers.4.feed_forward.w1")
        self.assertEqual(S.split_canon(n), (4, "feed_forward.w1"))
        k = S.atom_key(n, "A")
        self.assertEqual(k, "model.layers.4.feed_forward.w1.lora_A")
        self.assertEqual(S.parse_atom_key(k), (n, "A"))
        with self.assertRaises(S.SchemaError):
            S.parse_atom_key("model.layers.4.w1.weight")
        with self.assertRaises(S.SchemaError):
            S.atom_key(n, "C")
        self.assertEqual(S.module_group("feed_forward.w1"), "mlp_in")
        self.assertEqual(S.module_group("feed_forward.w2"), "down_in")
        with self.assertRaises(S.SchemaError):
            S.module_group("attn.q")
        self.assertEqual(S.module_dims("feed_forward.w2", 2048, 7680), (2048, 7680))
        self.assertEqual(len(S.target_names()), 18 * 3)
        self.assertEqual(S.expected_atom_bytes(), 2 * 18 * 3 * 8 * (2048 + 7680))

    def test_record_validation(self):
        r = rec("a", "t")
        S.validate_atom_record(r)
        bad = dict(r)
        del bad["summary"]
        with self.assertRaises(S.SchemaError):
            S.validate_atom_record(bad)
        for patch in ({"status": "zombie"}, {"version": "1"}, {"adapter_file": "elsewhere/a.safetensors"},
                      {"adapter_file": "atoms/../../x.safetensors"}):
            with self.assertRaises(S.SchemaError, msg=str(patch)):
                S.validate_atom_record({**r, **patch})
        S.validate_registry({"schema": S.SCHEMA, "atoms": [r]})
        with self.assertRaises(S.SchemaError):
            S.validate_registry({"schema": "other", "atoms": []})
        with self.assertRaises(S.SchemaError):
            S.validate_registry({"schema": S.SCHEMA, "atoms": [r, dict(r)]})
        with self.assertRaises(S.SchemaError):
            S.validate_registry({"schema": S.SCHEMA, "atoms": [{**r, "supersedes": "ghost"}]})

    def test_bf16_codec_is_round_to_nearest_even(self):
        vals = [0.0, 1.0, -2.5, 3.14159265, 1e-3, 65504.0, 1.00390625, 1.01171875]
        out = S.bf16_decode(S.bf16_encode(vals))
        self.assertEqual(out[:3], [0.0, 1.0, -2.5])
        self.assertAlmostEqual(out[3], 3.140625)
        # exact tie 1 + 2^-8 rounds to even (1.0); 1 + 3*2^-8 rounds up to 1 + 2^-6
        self.assertEqual(out[6], 1.0)
        self.assertEqual(out[7], 1.015625)
        self.assertEqual(S.bf16_decode(S.bf16_encode(out)), out)  # idempotent
        inf = S.bf16_decode(S.bf16_encode([float("inf"), 1e39]))
        self.assertEqual(inf, [float("inf"), float("inf")])
        self.assertNotEqual(S.bf16_decode(S.bf16_encode([float("nan")]))[0], S.bf16_decode(S.bf16_encode([float("nan")]))[0])

    def test_numpy_fast_path_matches_stdlib_when_installed(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        rng = random.Random(3)
        vals = [rng.uniform(-100, 100) for _ in range(S._NUMPY_MIN_ELEMS + 5)] + [float("nan"), float("inf")]
        fast = S.bf16_encode(vals)
        saved, S._NUMPY_MIN_ELEMS = S._NUMPY_MIN_ELEMS, 10 ** 12
        try:
            slow = S.bf16_encode(vals)
            self.assertEqual(fast, slow)
            slow_dec = S.bf16_decode(slow)
        finally:
            S._NUMPY_MIN_ELEMS = saved
        fast_dec = S.bf16_decode(fast)
        self.assertEqual(repr(fast_dec), repr(slow_dec))

    def test_safetensors_bf16_roundtrip_and_header(self):
        p = os.path.join(self.tmp, "t.safetensors")
        T = {"model.b": rand_matrix(self.rng, 3, 5), "model.a": rand_matrix(self.rng, 2, 4)}
        S.write_safetensors(p, T, {"k": "v"})
        got, meta, dts = S.read_safetensors(p)
        self.assertEqual(meta, {"k": "v"})
        self.assertEqual(got, T)  # bf16-exact
        self.assertEqual(set(dts.values()), {"BF16"})
        hdr, start = S.read_safetensors_header(p)
        self.assertEqual(start % 8, 0)
        self.assertEqual(hdr["model.a"]["shape"], [2, 4])
        self.assertEqual(hdr["model.a"]["dtype"], "BF16")
        self.assertEqual(os.path.getsize(p), start + 2 * (3 * 5 + 2 * 4))
        # byte layout is the public safetensors one: u64 LE header length, JSON, tensors sorted by key
        with open(p, "rb") as f:
            raw = f.read()
        n = struct.unpack("<Q", raw[:8])[0]
        self.assertEqual(json.loads(raw[8:8 + n])["model.a"]["data_offsets"], [0, 16])
        self.assertEqual([f for f in os.listdir(self.tmp) if ".tmp." in f], [])

    def test_safetensors_rejects_corrupt_files(self):
        p = os.path.join(self.tmp, "t.safetensors")
        S.write_safetensors(p, {"x": rand_matrix(self.rng, 2, 2)})
        with open(p, "rb") as f:
            raw = f.read()
        for name, blob in (("trunc", raw[:-3]), ("short", raw[:5]), ("hugehdr", struct.pack("<Q", 10 ** 9) + raw[8:])):
            q = os.path.join(self.tmp, name)
            with open(q, "wb") as f:
                f.write(blob)
            with self.assertRaises(S.SchemaError, msg=name):
                S.read_safetensors(q)

    def test_atom_roundtrip_and_validation(self):
        p = os.path.join(self.tmp, "atoms", "a.safetensors")
        F = rand_factors(self.rng)
        sha, nbytes = S.save_atom(p, F, {"atom_id": "a"})
        self.assertEqual(sha, S.sha256_file(p))
        self.assertEqual(nbytes, os.path.getsize(p))
        self.assertEqual(S.load_atom(p), F)
        self.assertEqual(S.save_atom(p, F, {"atom_id": "a"})[0], sha)  # deterministic bytes
        bad = dict(F)
        n = S.canon_name(4, "feed_forward.w1")
        A, B = bad[n]
        bad[n] = (A, Matrix(B.rows, B.cols + 1))
        with self.assertRaises(S.SchemaError):
            S.check_factors(bad)
        bad[n] = (Matrix(1, A.cols), Matrix(B.rows, 1))
        with self.assertRaises(S.SchemaError):  # mixed ranks
            S.check_factors(bad)
        bad[n] = (Matrix(A.rows, A.cols, [float("nan")] * (A.rows * A.cols)), B)
        with self.assertRaises(S.SchemaError):
            S.check_factors(bad)
        with self.assertRaises(S.SchemaError):
            S.check_factors({})


class RegistryTests(TmpCase):
    def make(self):
        return R.init_registry(os.path.join(self.tmp, "kb"))

    def test_add_verify_and_manifest_is_atomic(self):
        reg = self.make()
        F = rand_factors(self.rng)
        r = reg.add_atom(rec("a1", "alpha"), F)
        self.assertEqual(r["adapter_sha256"], S.sha256_file(reg.adapter_path("a1")))
        self.assertEqual(reg.doc["generation"], 2)
        self.assertEqual(R.load_registry(reg.root).doc, reg.doc)
        self.assertEqual(R.verify_registry(reg), {"a1": True})
        self.assertTrue(R.verify_atom(reg.root, "a1"))
        self.assertEqual([f for f in os.listdir(reg.root) if ".tmp." in f], [])
        with self.assertRaises(R.RegistryError):
            reg.add_atom(rec("a1", "alpha"), F)  # duplicate id
        with self.assertRaises(R.RegistryError):
            reg.add_atom(rec("a2", "alpha"), F)  # second active atom on the topic: must use swap
        with self.assertRaises(R.RegistryError):
            reg.add_atom(rec("a3", "beta", rank=3), F)  # rank mismatch
        self.assertEqual([a["atom_id"] for a in reg.atoms], ["a1"])

    def test_failed_save_does_not_publish(self):
        reg = self.make()
        reg.add_atom(rec("a1", "alpha"), rand_factors(self.rng))
        gen = reg.doc["generation"]
        with open(reg.path, encoding="utf-8") as f:
            before = f.read()
        orig = R._atomic_json

        def boom(*a, **k):
            raise OSError("disk full")
        R._atomic_json = boom
        try:
            with self.assertRaises(OSError):
                reg.add_atom(rec("b1", "beta"), rand_factors(self.rng))
            with self.assertRaises(OSError):
                reg.swap("a1", rec("a2", "alpha", 2), rand_factors(self.rng))
        finally:
            R._atomic_json = orig
        self.assertEqual(reg.doc["generation"], gen)
        self.assertEqual([a["atom_id"] for a in reg.atoms], ["a1"])
        self.assertEqual(reg.get("a1")["status"], "active")
        with open(reg.path, encoding="utf-8") as f:
            after = f.read()
        self.assertEqual(after, before)

    def test_swap_v1_to_v2_is_one_manifest_write(self):
        reg = self.make()
        reg.add_atom(rec("a1", "alpha"), rand_factors(self.rng))
        gen = reg.doc["generation"]
        new = reg.swap("a1", rec("a2", "alpha", 2), rand_factors(self.rng))
        self.assertEqual(reg.doc["generation"], gen + 1)
        self.assertEqual(new["supersedes"], "a1")
        self.assertEqual(reg.get("a1")["status"], "revoked")
        self.assertEqual([a["atom_id"] for a in R.active_atoms(reg)], ["a2"])
        self.assertEqual(reg.get("a1")["provenance"]["revoked_reason"], "superseded by a2")
        with self.assertRaises(R.RegistryError):
            reg.swap("a1", rec("a3", "alpha", 3), rand_factors(self.rng))  # old no longer active
        with self.assertRaises(R.RegistryError):
            reg.swap("a2", rec("a3", "alpha", 2), rand_factors(self.rng))  # version must increase
        with self.assertRaises(R.RegistryError):
            reg.swap("a2", rec("a3", "other", 3), rand_factors(self.rng))  # topic must match

    def test_compose_is_block_lora_and_pads_to_r_max(self):
        reg = self.make()
        F1, F2 = rand_factors(self.rng), rand_factors(self.rng, rank=3)
        reg.add_atom(rec("a1", "alpha"), F1)
        reg.add_atom(rec("b1", "beta", rank=3), F2)
        comp = R.compose_atoms(reg)
        n = S.canon_name(4, "feed_forward.w1")
        A, B = comp[n]
        self.assertEqual((A.shape, B.shape), ((5, HID), (INTER, 5)))
        # B@A == B1@A1 + B2@A2
        def mm(B_, A_):
            return [[sum(B_.data[i * B_.cols + k] * A_.data[k * A_.cols + j] for k in range(B_.cols)) for j in range(A_.cols)] for i in range(B_.rows)]
        got = mm(B, A)
        w1, w2 = mm(F1[n][1], F1[n][0]), mm(F2[n][1], F2[n][0])
        for i in range(INTER):
            for j in range(HID):
                self.assertAlmostEqual(got[i][j], w1[i][j] + w2[i][j], places=9)
        padded = R.compose_atoms(reg, ["a1", "b1"], r_max=8)[n]
        self.assertEqual((padded[0].shape, padded[1].shape), ((8, HID), (INTER, 8)))
        self.assertTrue(all(x == 0 for x in padded[0].data[5 * HID:]))
        self.assertEqual(mm(padded[1], padded[0]), got)
        with self.assertRaises(R.RegistryError):
            reg.compose(["a1", "b1"], r_max=4)

    def test_revoke_and_consolidate_stop_activity(self):
        reg = self.make()
        for i, t in enumerate(("alpha", "beta", "gamma")):
            reg.add_atom(rec(f"x{i}", t), rand_factors(self.rng))
        reg.revoke("x0", "bad source")
        self.assertEqual(reg.get("x0")["provenance"]["revoked_reason"], "bad source")
        with self.assertRaises(R.RegistryError):
            reg.revoke("x0")
        reg.consolidate(["x1"], "dense_ckpt_1")
        self.assertEqual(reg.get("x1")["status"], "consolidated")
        self.assertEqual([a["atom_id"] for a in reg.active_atoms()], ["x2"])
        with self.assertRaises(R.RegistryError):
            R.consolidate_atoms(reg, ["x0"], "nope")
        self.assertEqual(R.load_registry(reg.root).get("x1")["provenance"]["consolidated_into"], "dense_ckpt_1")

    def test_sha256_tamper_fails_closed(self):
        reg = self.make()
        reg.add_atom(rec("a1", "alpha"), rand_factors(self.rng))
        reg.add_atom(rec("b1", "beta"), rand_factors(self.rng))
        p = reg.adapter_path("a1")
        with open(p, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        self.assertEqual(reg.verify(), {"a1": False, "b1": True})
        self.assertFalse(R.verify_atom(reg, "a1"))
        with self.assertRaises(R.RegistryError):
            reg.load("a1")
        with self.assertRaises(R.RegistryError):
            reg.compose(["b1", "a1"])
        with self.assertRaises(R.RegistryError):
            reg.collision_matrix(write=False)
        os.unlink(p)
        self.assertFalse(reg.verify("a1")["a1"])
        with self.assertRaises(R.RegistryError):
            reg.load("a1")

    def test_collision_matrix(self):
        reg = self.make()
        F = rand_factors(self.rng)
        reg.add_atom(rec("a1", "alpha"), F)
        reg.add_atom(rec("a2", "beta"), F)  # identical read space
        # orthogonal read space: A rows on disjoint input columns
        G = {}
        for n, (A, B) in F.items():
            half = A.cols // 2
            G[n] = (Matrix(A.rows, A.cols, [0.0 if (i % A.cols) < half else v for i, v in enumerate(A.data)]), B)
        F1 = {n: (Matrix(A.rows, A.cols, [v if (i % A.cols) < A.cols // 2 else 0.0 for i, v in enumerate(A.data)]), B) for n, (A, B) in F.items()}
        reg.add_atom(rec("a3", "gamma"), F1)
        reg.add_atom(rec("a4", "delta"), G)
        ids, M = reg.collision_matrix()
        self.assertEqual(ids, ["a1", "a2", "a3", "a4"])
        self.assertGreater(M[0][1], 0.5)  # identical read space (normalised: 1.0 only for rank 1)
        self.assertGreater(M[0][1], M[0][2])
        self.assertEqual(M[2][3], 0.0)
        self.assertEqual(M[0][1], M[1][0])
        self.assertEqual(R.load_registry(reg.root).get("a1")["subspace_signature"]["pairwise_overlap"]["a2"], round(M[0][1], 6))

    def test_collision_numpy_path_agrees_when_installed(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        A, B = rand_matrix(self.rng, 6, 40), rand_matrix(self.rng, 5, 40)
        stdlib = R._gram_sq(A, B)
        big = R._gram_sq(Matrix(6, 40, A.data), Matrix(5, 40, B.data))
        self.assertAlmostEqual(stdlib, big, places=9)


class RouterTests(TmpCase):
    def build(self):
        reg = R.init_registry(os.path.join(self.tmp, "kb"))
        reg.add_atom(rec("tpu1", "tpu", keywords=["tpu", "xla compiler", "systolic array"], summary="Cloud TPU systolic matrix units"),
                     rand_factors(self.rng))
        reg.add_atom(rec("lora1", "lora", keywords=["lora", "low rank adapter", "rank decomposition"], summary="low rank adapter weights"),
                     rand_factors(self.rng))
        return reg

    def test_ranking_and_abstention(self):
        reg = self.build()
        r = RT.WeightRAGRouter(reg.doc)
        self.assertEqual(r.route("how does the xla compiler map onto a tpu systolic array")[0][0], "tpu1")
        self.assertEqual(r.route("what is a low rank adapter decomposition")[0][0], "lora1")
        top2 = r.route("tpu systolic array vs low rank adapter", top_k=2, min_score=0.0)
        self.assertEqual(len(top2), 2)
        self.assertGreaterEqual(top2[0][1], top2[1][1])
        for s in (s for _, s in top2):
            self.assertTrue(0.0 <= s <= 1.0 + 1e-9)
        self.assertEqual(r.route("solve the integral of x squared over zero to one"), [])  # abstain: out of domain
        self.assertEqual(r.route(""), [])
        self.assertEqual(RT.WeightRAGRouter(reg.root).route("tpu xla compiler systolic")[0][0], "tpu1")  # KB dir path

    def test_inactive_and_superseded_atoms_are_never_selected(self):
        reg = self.build()
        q = "tpu xla compiler systolic array"
        self.assertEqual(RT.WeightRAGRouter(reg.doc).route(q)[0][0], "tpu1")
        reg.swap("tpu1", rec("tpu2", "tpu", 2, keywords=["tpu", "xla compiler", "systolic array"], summary="Cloud TPU v2 notes"),
                 rand_factors(self.rng))
        r = RT.WeightRAGRouter(reg.doc)
        self.assertFalse(r.is_active("tpu1"))
        self.assertEqual(r.route(q, top_k=5, min_score=0.0)[0][0], "tpu2")
        self.assertNotIn("tpu1", [a for a, _ in r.route(q, top_k=5, min_score=0.0)])
        # superseded-but-still-"active" status (stale manifest) is excluded too
        stale = json.loads(json.dumps(reg.doc))
        for a in stale["atoms"]:
            a["status"] = "active"
        self.assertNotIn("tpu1", [a for a, _ in RT.WeightRAGRouter(stale).route(q, top_k=5, min_score=0.0)])
        reg.revoke("tpu2")
        self.assertEqual(RT.WeightRAGRouter(reg.doc).route(q), [])
        reg.consolidate(["lora1"], "ckpt")
        self.assertEqual(RT.WeightRAGRouter(reg.doc).route("low rank adapter", top_k=5, min_score=0.0), [])
        r.set_status("tpu2", "revoked")
        self.assertEqual(r.route(q, min_score=0.0), [])

    def test_corpus_chunks_and_text_retriever_use_active_version_only(self):
        reg = self.build()
        chunks = [{"chunk_id": "c1", "topic_id": "tpu", "version": 1, "text": "tpu v1 uses a legacy systolic scheduler", "keywords": []},
                  {"chunk_id": "c2", "topic_id": "tpu", "version": 2, "text": "tpu v2 uses a streaming systolic scheduler", "keywords": []},
                  {"chunk_id": "c3", "topic_id": "lora", "version": 1, "text": "lora adapters add low rank deltas", "keywords": []},
                  {"chunk_id": "c4", "topic_id": "orphan", "version": 1, "text": "unregistered topic text systolic", "keywords": []}]
        reg.swap("tpu1", rec("tpu2", "tpu", 2, keywords=["tpu"], summary="tpu"), rand_factors(self.rng))
        t = RT.TextRAGRetriever(chunks, reg.doc)
        self.assertEqual({c["chunk_id"] for c in t.chunks}, {"c2", "c3"})
        hits = t.retrieve("streaming systolic scheduler", k=3)
        self.assertEqual(hits[0]["chunk_id"], "c2")
        self.assertIn("[c2]", RT.TextRAGRetriever.format_context(hits))
        self.assertEqual(len(RT.TextRAGRetriever(chunks).chunks), 4)  # no registry => no filtering
        with open(os.path.join(reg.root, "c.json"), "w", encoding="utf-8") as f:
            json.dump(chunks, f)
        self.assertEqual(len(RT.TextRAGRetriever(os.path.join(reg.root, "c.json"), reg.path).chunks), 2)
        r = RT.WeightRAGRouter(reg.doc, chunks)
        self.assertEqual(r.route("streaming scheduler tpu", min_score=0.0)[0][0], "tpu2")


class GuardTests(unittest.TestCase):
    def run_py(self, code: str) -> str:
        env = {k: v for k, v in os.environ.items() if k not in ("ENGRAM_ALLOW_GPU", "L1_ALLOW_GPU")}
        env["PYTHONPATH"] = ROOT
        p = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, %r)\n" % ROOT + code], capture_output=True, text=True, cwd=ROOT, env=env, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.strip()

    def test_importing_weight_kb_pulls_no_third_party_modules(self):
        out = self.run_py(
            "import sys, importlib\n"
            "import engram.weight_kb, engram.weight_kb.schema, engram.weight_kb.registry, engram.weight_kb.router\n"
            "bad = [m for m in ('mlx','numpy','ml_dtypes','torch','safetensors','transformers','lfm3_mlx','jax') if m in sys.modules]\n"
            "print(bad)")
        self.assertEqual(out, "[]")

    def test_registry_ops_do_not_import_numpy_on_small_atoms(self):
        out = self.run_py(
            "import sys, tempfile, random\n"
            "from engram.weight_kb import registry as R, schema as S\n"
            "d = tempfile.mkdtemp(); reg = R.init_registry(d)\n"
            "F = {S.canon_name(4,'feed_forward.w1'): (S.Matrix(2,4,[.5]*8), S.Matrix(3,2,[.25]*6))}\n"
            "reg.add_atom(S.new_atom_record('a','t',1,rank=2,target_layers=[4],target_modules=['feed_forward.w1']), F)\n"
            "reg.compose(); reg.collision_matrix(write=False)\n"
            "print('numpy' in sys.modules)")
        self.assertEqual(out, "False")

    def test_hygiene_scan_of_new_and_modified_files(self):
        files = ["engram/weight_kb/__init__.py", "engram/weight_kb/schema.py", "engram/weight_kb/registry.py", "engram/weight_kb/router.py",
                 "engram/mlx/weight_kb.py", "tests/test_weight_kb.py", "tests/test_weight_kb_mlx.py", "AGENTS.md", "README.md"]
        banned = [re.compile(p, re.I) for p in (
            "/" + "Users" + "/", "/" + "mnt" + "/", "sand" + "box" + "/",
            "api[_-]?key", "secret[_-]?key", "passw" + "or" + "d", "BEGIN [A-Z ]*PRIVATE KEY", r"\bsk-[A-Za-z0-9]{16,}", r"ghp_[A-Za-z0-9]{20,}",
)]
        ple = re.compile(r"\bPL" + "E" + r"\b")  # code/tests only: docs may mention the pre-existing cartridge term
        for rel in files:
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for pat in banned + ([] if rel.endswith(".md") else [ple]):
                m = pat.search(text)
                self.assertIsNone(m, f"{rel}: hygiene violation {pat.pattern!r} at {m and text[max(0, m.start() - 30):m.end() + 30]!r}")


if __name__ == "__main__":
    unittest.main()
