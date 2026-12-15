"""Lease-gated Weight-KB adapter: lazy imports, GPUBusy gate, hot-swap / v1->v2 / exact revocation / SHA fail-closed on CPU."""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from engram import GPUBusy
from engram.gate_client import Lease
from engram.mlx import weight_kb as W
from engram.weight_kb import registry as R
from engram.weight_kb import schema as S
from engram.weight_kb.schema import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HID, INTER, MAXR = 8, 12, 6
LAYERS = (4, 5)
CLEAN = {k: v for k, v in os.environ.items() if k not in ("ENGRAM_ALLOW_GPU", "L1_ALLOW_GPU", "LFM3_MLX_DIR")}


def factors(rng: random.Random, rank: int = 2) -> S.Factors:
    F = {}
    for li in LAYERS:
        for m in S.DEFAULT_MODULES:
            d_out, d_in = S.module_dims(m, HID, INTER)
            F[S.canon_name(li, m)] = (Matrix(rank, d_in, [rng.uniform(-1, 1) for _ in range(rank * d_in)]).bf16(),
                                      Matrix(d_out, rank, [rng.uniform(-1, 1) for _ in range(d_out * rank)]).bf16())
    return F


def rec(aid, topic, version=1, rank=2):
    return S.new_atom_record(aid, topic, version, rank=rank, target_layers=list(LAYERS), target_modules=list(S.DEFAULT_MODULES),
                             keywords=[topic], summary=topic, sources=["unit-test"])


def cpu_target() -> W.CPUBufferTarget:
    dims = {}
    for li in LAYERS:
        for m in S.DEFAULT_MODULES:
            d_out, d_in = S.module_dims(m, HID, INTER)
            dims[f"{li}.{m}"] = (d_in, d_out)
    return W.CPUBufferTarget(dims, max_rank=MAXR)


class ImportGate(unittest.TestCase):
    def test_import_does_not_import_mlx(self):
        code = ("import sys; sys.path.insert(0, %r)\nimport engram.mlx.weight_kb\n"
                "print([m for m in ('mlx','lfm3_mlx','numpy','torch') if m in sys.modules])" % ROOT)
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=ROOT, env=dict(CLEAN), timeout=60)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, "[]"), p.stderr)

    def test_live_load_without_opt_in_raises_gpubusy_before_any_import(self):
        before = {m for m in sys.modules if m.split(".")[0] in ("mlx", "lfm3_mlx")}
        with mock.patch.dict(os.environ, CLEAN, clear=True):
            with self.assertRaises(GPUBusy):
                W.load_mlx_runtime()
            with self.assertRaises(GPUBusy):
                W.attach_weight_kb(object(), "/nonexistent-kb")
            with self.assertRaises(GPUBusy):
                W.weight_kb_decoder(object())
            with self.assertRaises(GPUBusy):
                W.LoRAQuantLinear  # noqa: B018 - gated lazy attribute
            with self.assertRaises(GPUBusy):
                W.load_mlx_runtime(lease="not-a-lease")
        self.assertEqual({m for m in sys.modules if m.split(".")[0] in ("mlx", "lfm3_mlx")}, before)

    def test_explicit_lease_still_checked_against_forbidden_config(self):
        lease = Lease("l1", 1, "batch", "me", "green", 1e18, 1000.0)
        env = dict(CLEAN, MLX_DSPARK_FORCE_SMALL_M="1")
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(W, "forbidden_config", return_value="forced small M"):
                with self.assertRaises(GPUBusy):
                    W.load_mlx_runtime(lease)


class AdapterCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.rng = random.Random(1)
        self.reg = R.init_registry(os.path.join(t.name, "kb"))
        self.F = {"a1": factors(self.rng), "a2": factors(self.rng), "b1": factors(self.rng, rank=3)}
        self.reg.add_atom(rec("a1", "alpha"), self.F["a1"])
        self.reg.add_atom(rec("b1", "beta", rank=3), self.F["b1"])
        self.target = cpu_target()
        self.ad = W.WeightKBAdapter(self.target, self.reg.root)

    def delta(self, key, parts):
        """dW = sum_i w_i * B_i @ A_i for a buffer key, computed independently of the adapter."""
        li, mod = key.split(".", 1)
        n = S.canon_name(int(li), mod)
        d_in, d_out = self.target.dims(key)
        out = [[0.0] * d_in for _ in range(d_out)]
        for F, w in parts:
            A, B = F[n]
            for i in range(d_out):
                for j in range(d_in):
                    out[i][j] += w * sum(B.data[i * B.cols + k] * A.data[k * A.cols + j] for k in range(A.rows))
        return out

    def buffer_delta(self, key):
        A, B = self.target.A[key], self.target.B[key]
        d_in, d_out = self.target.dims(key)
        return [[sum(B.data[i * B.cols + k] * A.data[k * A.cols + j] for k in range(A.rows)) for j in range(d_in)] for i in range(d_out)]

    def assertDelta(self, parts):
        for key in self.target.keys():
            want, got = self.delta(key, parts), self.buffer_delta(key)
            for wr, gr in zip(want, got):
                for w, g in zip(wr, gr):
                    self.assertAlmostEqual(w, g, places=4, msg=key)  # bf16 rounding of scaled B is the only slack


class HotSwapTests(AdapterCase):
    def test_initial_buffers_are_zero_and_fixed_shape(self):
        self.assertTrue(self.target.all_zero())
        self.assertEqual(self.target.A["4.feed_forward.w1"].shape, (MAXR, HID))

    def test_activate_composes_and_keeps_buffer_shape(self):
        self.ad.activate(["a1", "b1"])
        self.assertEqual(self.ad.active_ids, ["a1", "b1"])
        self.assertEqual(self.target.A["4.feed_forward.w1"].shape, (MAXR, HID))
        self.assertDelta([(self.F["a1"], 1.0), (self.F["b1"], 1.0)])
        self.ad.activate(["a1"], [0.5])
        self.assertDelta([(self.F["a1"], 0.5)])
        with self.assertRaises(ValueError):
            self.ad.activate(["a1", "a1"])

    def test_rank_overflow_leaves_previous_slots_untouched(self):
        self.ad.activate(["a1"])
        snap, active = self.target.snapshot(), self.ad.active_ids
        small = W.WeightKBAdapter(cpu_target(), self.reg.root)
        small.target.max_rank = 4
        small.activate(["a1"])
        with self.assertRaises(ValueError):
            small.activate(["a1", "b1"])  # 2 + 3 > 4
        self.assertEqual(small.active_ids, ["a1"])
        self.assertEqual((self.target.snapshot(), self.ad.active_ids), (snap, active))

    def test_v1_to_v2_update_hot_swaps_without_touching_other_slot(self):
        self.ad.activate(["a1", "b1"], [1.0, 0.5])
        self.reg.swap("a1", rec("a2", "alpha", 2), self.F["a2"])
        self.ad.registry = R.load_registry(self.reg.root).doc
        self.ad.atoms = {a["atom_id"]: a for a in self.ad.registry["atoms"]}
        flushes = self.target.flushes
        ms = self.ad.swap_atoms("a1", "a2")
        self.assertGreaterEqual(ms, 0.0)
        self.assertEqual(self.ad.active_ids, ["a2", "b1"])
        self.assertEqual(self.target.flushes, flushes + 1)  # one data update
        self.assertEqual(self.target.A["4.feed_forward.w1"].shape, (MAXR, HID))
        self.assertDelta([(self.F["a2"], 1.0), (self.F["b1"], 0.5)])
        self.assertNotIn("a1", self.ad.cache)
        with self.assertRaises(ValueError):
            self.ad.load_atom("a1")  # revoked in the registry: cannot be re-activated

    def test_swap_with_unverifiable_new_atom_changes_nothing(self):
        self.ad.activate(["a1"])
        self.reg.swap("a1", rec("a2", "alpha", 2), self.F["a2"])
        self.ad.registry = R.load_registry(self.reg.root).doc
        self.ad.atoms = {a["atom_id"]: a for a in self.ad.registry["atoms"]}
        with open(self.reg.adapter_path("a2"), "r+b") as f:
            f.seek(-1, os.SEEK_END)
            b = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([b[0] ^ 0xFF]))
        snap = self.target.snapshot()
        with self.assertRaises(W.IntegrityError):
            self.ad.swap_atoms("a1", "a2")
        self.assertEqual((self.ad.active_ids, self.target.snapshot()), (["a1"], snap))


class RevocationTests(AdapterCase):
    def test_revoke_zeroes_buffers_exactly_and_evicts_cache(self):
        self.ad.activate(["a1"])
        self.assertFalse(self.target.all_zero())
        self.ad.revoke_atoms("a1")
        self.assertTrue(self.target.all_zero())  # exact zero, not approximately zero
        self.assertEqual(self.ad.active_ids, [])
        self.assertNotIn("a1", self.ad.cache)
        self.assertEqual(self.ad.atoms["a1"]["status"], "revoked")
        with self.assertRaises(ValueError):
            self.ad.activate(["a1"])

    def test_revoke_one_of_two_equals_never_having_loaded_it(self):
        self.ad.activate(["a1", "b1"])
        self.ad.revoke_atoms(["a1"])
        revoked = self.target.snapshot()
        fresh = W.WeightKBAdapter(cpu_target(), self.reg.root)
        fresh.activate(["b1"])
        self.assertEqual(revoked, fresh.target.snapshot())
        self.assertDelta([(self.F["b1"], 1.0)])

    def test_clear_atoms_returns_to_base_model(self):
        self.ad.activate(["a1", "b1"])
        self.ad.clear_atoms()
        self.assertTrue(self.target.all_zero())
        self.assertEqual(self.ad.active_ids, [])


class IntegrityTests(AdapterCase):
    def test_tampered_atom_fails_closed_before_parse(self):
        with open(self.reg.adapter_path("a1"), "r+b") as f:
            f.seek(0)
            f.write(b"\xff" * 8)  # also corrupts the header length: SHA check must fire first
        with mock.patch.object(S, "load_atom", side_effect=AssertionError("parsed before verifying")):
            with self.assertRaises(W.IntegrityError):
                self.ad.load_atom("a1")
            with self.assertRaises(W.IntegrityError):
                self.ad.activate(["a1", "b1"])  # a1 verified first: nothing is parsed
        self.assertTrue(self.target.all_zero())
        self.assertEqual(self.ad.active_ids, [])

    def test_missing_file_and_missing_hash_fail_closed(self):
        os.unlink(self.reg.adapter_path("b1"))
        with self.assertRaises(W.IntegrityError):
            self.ad.load_atom("b1")
        self.ad.atoms["a1"]["adapter_sha256"] = ""
        with self.assertRaises(W.IntegrityError):
            self.ad.load_atom("a1")

    def test_unknown_and_mismatched_atoms_rejected(self):
        with self.assertRaises(KeyError):
            self.ad.load_atom("ghost")
        bad = {n: (A, B) for n, (A, B) in factors(self.rng).items()}
        n = S.canon_name(4, "feed_forward.w1")
        bad[n] = (Matrix(2, HID + 1), bad[n][1])
        with self.assertRaises((ValueError, S.SchemaError)):
            self.ad.register_atom("bad", bad)
            self.ad.activate(["bad"])

    def test_in_memory_atom_roundtrip_matches_stored_atom(self):
        mem = W.WeightKBAdapter(cpu_target())
        mem.register_atom("a1", self.F["a1"])
        mem.activate(["a1"])
        self.ad.activate(["a1"])
        self.assertEqual(mem.target.snapshot(), self.target.snapshot())


if __name__ == "__main__":
    unittest.main()
