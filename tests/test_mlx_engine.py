import subprocess
import sys
import unittest

from engram.gate_client import FORBIDDEN_ENV, GateClient, GateRefused
from engram.mlx import DecAdapter, HybridStateLayout, MLXEngine, cartridge_key
from engram.prefix_cache import HybridLayout, PrefixStateCache
from engram.residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest
from engram.trace_sink import MemoryTraceSink, parse_bundle
from engram.types import TraceStage
from tests.fake_mlx import FakeMLXRuntime, reference_greedy
from tests.support import MockGateBroker

FP, CD = "a" * 64, "b" * 64


class EngineCase(unittest.TestCase):
    def setUp(self):
        self.broker = MockGateBroker()
        self.addCleanup(self.broker.close)
        self.broker.clock.advance(1)
        self.gate = GateClient(self.broker.path, "eng", env={}, clock=self.broker.clock)
        self.layout = HybridStateLayout(HybridLayout())
        self.mgr = ResidencyManager(StateLayoutManifest(), self.layout)
        self.rt = FakeMLXRuntime()
        self.sink = MemoryTraceSink()
        self.n = 0

    def engine(self, **kw):
        kw.setdefault("prefix_cache", PrefixStateCache(self.layout.layout, budget_bytes=GiB))
        return MLXEngine(kw.pop("runtime", self.rt), self.gate, self.mgr, model_id="fake-q4g64", **kw)

    def trace(self):
        self.n += 1
        return self.sink.open(f"t-{self.n}", FP, "treatment", CD)

    def final(self, w, tid=None):
        w.finalize()
        return parse_bundle(self.sink.text(w.trace_id))


class GreedyParityTests(EngineCase):
    def test_matches_reference_greedy_with_and_without_prefix_cache(self):
        ids = list(range(5, 40))
        want = reference_greedy(ids, 24)
        eng = self.engine()
        cold = eng.generate(ids, self.trace(), max_new_tokens=24)
        warm = eng.generate(ids, self.trace(), max_new_tokens=24)  # exact-boundary hit
        ext = eng.generate(ids + [3, 4], self.trace(), max_new_tokens=24)  # partial hit + suffix steps
        self.assertEqual(list(cold.tokens), want)
        self.assertEqual(list(warm.tokens), want)
        self.assertEqual(warm.prefix_hit_tokens, len(ids))
        self.assertEqual(list(ext.tokens), reference_greedy(ids + [3, 4], 24))
        self.assertEqual(ext.prefix_hit_tokens, len(ids))
        self.assertEqual(cold.finish_reason, "length")

    def test_eos_stops_without_emitting_eos(self):
        ids = [1, 2, 3]
        free = reference_greedy(ids, 10)
        eos = free[3]
        res = self.engine(eos_id=eos).generate(ids, self.trace(), max_new_tokens=10)
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(list(res.tokens), reference_greedy(ids, 10, eos=eos))


class CacheKeyTests(EngineCase):
    def test_cartridge_order_and_epoch_never_alias(self):
        keys = {cartridge_key(c, e) for c in ((), ("a",), ("a", "b"), ("b", "a")) for e in (0, 1, 2)}
        self.assertEqual(len(keys), 12)
        ids = list(range(10, 30))
        eng = self.engine()
        ab = eng.generate(ids, self.trace(), max_new_tokens=8, cartridge_set=("a", "b"), epoch=1)
        ba = eng.generate(ids, self.trace(), max_new_tokens=8, cartridge_set=("b", "a"), epoch=1)
        ab2 = eng.generate(ids, self.trace(), max_new_tokens=8, cartridge_set=("a", "b"), epoch=2)
        self.assertEqual((ba.prefix_hit_tokens, ab2.prefix_hit_tokens), (0, 0))  # different composition => miss
        self.assertEqual(list(ba.tokens), reference_greedy(ids, 8, ("b", "a"), 1))
        self.assertEqual(list(ab2.tokens), reference_greedy(ids, 8, ("a", "b"), 2))
        again = eng.generate(ids, self.trace(), max_new_tokens=8, cartridge_set=("a", "b"), epoch=1)
        self.assertEqual(again.prefix_hit_tokens, len(ids))
        self.assertEqual(list(again.tokens), list(ab.tokens))


class TraceEmissionTests(EngineCase):
    def test_trace_charges_computed_tokens_and_is_chain_valid(self):
        ids = list(range(50, 70))
        eng = self.engine()
        w = self.trace()
        eng.generate(ids, w, max_new_tokens=6, cartridge_set=("c1", "c2"), epoch=4, retry_chain_id="rc-1")
        w2 = self.trace()
        eng.generate(ids, w2, max_new_tokens=6, cartridge_set=("c1", "c2"), epoch=4, retry_chain_id="rc-1")
        b1, b2 = self.final(w), self.final(w2)
        e1, e2 = b1.events[0], b2.events[0]
        self.assertEqual((e1.stage, e1.local_tokens_in, e1.local_tokens_out), (TraceStage.LOCAL_BATCH, 20, 6))
        self.assertEqual((e1.cartridge_set, e1.epoch, e1.retry_chain_id, e1.cache_hit), (("c1", "c2"), 4, "rc-1", False))
        self.assertEqual((e2.local_tokens_in, e2.cache_hit), (0, True))  # fully cached prefix computes nothing
        self.assertEqual(e1.payload_sha256, e2.payload_sha256)
        self.assertEqual(e1.model_id, "fake-q4g64")
        self.assertEqual(b1.frontier_tokens(), 0)

    def test_exception_in_runtime_is_charged_as_failed_attempt(self):
        class Boom(FakeMLXRuntime):
            def step(self, tok):
                raise RuntimeError("kernel fault")

        eng = self.engine(runtime=Boom())
        w = self.trace()
        with self.assertRaises(RuntimeError):
            eng.generate([1, 2, 3], w, max_new_tokens=5)
        b = self.final(w)
        self.assertEqual((b.events[0].verdict, b.events[0].local_tokens_in, b.events[0].local_tokens_out), ("fail", 3, 1))
        self.assertIsNone(self.broker.lease)  # lease released even on failure
        self.assertEqual(self.mgr.reserved_bytes, 0)


class GatingTests(EngineCase):
    def test_no_broker_means_no_runtime_no_trace_no_reservation(self):
        built = []
        gate = GateClient("/nonexistent/engram.sock", env={})
        eng = MLXEngine(lambda lease: built.append(lease) or FakeMLXRuntime(), gate, self.mgr, model_id="m")
        w = self.trace()
        with self.assertRaises(GateRefused) as cm:
            eng.generate([1, 2], w, max_new_tokens=3)
        self.assertEqual(cm.exception.reason, "broker_absent")
        self.assertEqual(built, [])
        self.assertEqual(self.mgr.reserved_bytes, 0)
        self.assertEqual(self.final(w).events, ())

    def test_runtime_factory_runs_only_after_grant_and_force_small_m_refuses(self):
        built = []
        eng = self.engine(runtime=lambda lease: built.append(lease.role) or FakeMLXRuntime())
        eng.generate([1, 2, 3], self.trace(), max_new_tokens=2)
        self.assertEqual(built, ["batch"])
        bad = GateClient(self.broker.path, "x", env={FORBIDDEN_ENV: "1"}, clock=self.broker.clock)
        eng2 = MLXEngine(lambda lease: built.append("never") or FakeMLXRuntime(), bad, self.mgr, model_id="m")
        with self.assertRaises(GateRefused) as cm:
            eng2.generate([1, 2, 3], self.trace(), max_new_tokens=2)
        self.assertEqual(cm.exception.reason, "forbidden_config")
        self.assertNotIn("never", built)

    def test_non_admit_pressure_refuses(self):
        for tier in ("HOLD", "SHED", "EMERGENCY"):
            self.broker.tier = tier
            with self.assertRaises(GateRefused):
                self.engine().generate([1, 2, 3], self.trace(), max_new_tokens=2)

    def test_residency_refusal_happens_before_the_gate(self):
        mgr = ResidencyManager(StateLayoutManifest(w_ple=int(17.4 * GiB)), self.layout)
        eng = MLXEngine(self.rt, self.gate, mgr, model_id="m")
        before = self.broker.requests
        with self.assertRaises(ResidencyRefused):
            eng.generate([1, 2, 3], self.trace(), max_new_tokens=2)
        self.assertEqual(self.broker.requests, before)

    def test_mid_flight_revocation_preempts_and_stops_stepping(self):
        broker = self.broker

        class Revoking(FakeMLXRuntime):
            def step(self, tok):
                if self.calls["step"] == 3:
                    broker.lease = None  # interactive work arrived: broker revoked the lease
                return super().step(tok)

        rt = Revoking()
        eng = self.engine(runtime=rt, quantum_tokens=2)
        w = self.trace()
        res = eng.generate([1, 2, 3], w, max_new_tokens=50)
        self.assertEqual(res.finish_reason, "preempted")
        self.assertLess(len(res.tokens), 50)
        self.assertLessEqual(rt.calls["step"], 3 + 2)  # revoked at call 4; seen within one 2-token quantum
        e = self.final(w).events[0]
        self.assertEqual(e.local_tokens_out, len(res.tokens))

    def test_prefix_budget_must_fit_manifest(self):
        with self.assertRaises(ValueError):
            MLXEngine(self.rt, self.gate, self.mgr, model_id="m", prefix_cache=PrefixStateCache(budget_bytes=64 * GiB))


class AdapterGuardTests(unittest.TestCase):
    def test_import_is_mlx_free_and_load_is_guarded(self):
        code = "import sys, engram.mlx; sys.exit(1 if any(m == 'mlx' or m.startswith('mlx.') for m in sys.modules) else 0)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)
        from engram.gate_client import Lease

        batch = Lease("l", 1, "batch", "o", "ADMIT", 1e9, 0)
        with self.assertRaises(PermissionError):
            DecAdapter.load(None)
        with self.assertRaises(PermissionError):
            DecAdapter.load(Lease("l", 1, "interactive", "o", "ADMIT", 1e9, 0))
        with self.assertRaises(ValueError):
            DecAdapter.load(batch, bits=3, gs=64)
        with self.assertRaises(ValueError):
            DecAdapter.load(batch, bits=4, gs=32)
        with self.assertRaises(NotImplementedError):
            DecAdapter(None, None, None).bind(("a",), 0)


if __name__ == "__main__":
    unittest.main()
