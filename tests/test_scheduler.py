import unittest

from engram.gate_client import GateClient
from engram.mlx.bdec_adapter import LaneBatchRuntime
from engram.mlx.state import HybridStateLayout
from engram.prefix_cache import HybridLayout
from engram.residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest
from engram.scheduler import (BatchShape, KVPartitionRefused, LaneRequest, Scheduler, SchedulerLimits, choose_shape,
                              nearest_rank_p99)
from engram.trace_sink import MemoryTraceSink, parse_bundle
from tests.support import FakeClock, MockGateBroker


class _Lane:
    def __init__(self, clock, ms, lane):
        self.clock, self.ms, self.lane, self.n, self.d = clock, ms, lane, 0, 0

    def start(self, ids):
        self.d, self.n = sum(ids), 0
        return self.d % 50

    def step(self, tok):
        self.n += 1
        return (self.d + self.n * 7) % 50


class _Timed(LaneBatchRuntime):
    """Advances a sim clock per microquantum; `hook(q)` runs inside quantum q (to model arrivals)."""

    def __init__(self, clock, ms=1.0, hook=None):
        super().__init__(lambda l: _Lane(clock, ms, l))
        self.clock, self.ms, self.hook, self.q = clock, ms, hook, 0

    def _tick(self):
        self.q += 1
        self.clock.t += (self.ms(self.q) if callable(self.ms) else self.ms) / 1000.0
        if self.hook:
            self.hook(self.q)

    def start(self, p):
        self._tick()
        return super().start(p)

    def step(self, t):
        self._tick()
        return super().step(t)


def ref(r):
    d = sum(r.ids)
    return [d % 50] + [(d + n * 7) % 50 for n in range(1, r.max_new)]


def reqs(n, ctx=16, new=4):
    return [LaneRequest(f"l{i}", tuple(range(i, i + ctx)), new, "math") for i in range(n)]


class SchedBase(unittest.TestCase):
    def setUp(self):
        self.broker = MockGateBroker()
        self.addCleanup(self.broker.close)
        self.broker.clock.advance(1)
        self.gate = GateClient(self.broker.path, "eng", env={}, clock=self.broker.clock)
        self.layout = HybridStateLayout(HybridLayout())
        self.res = ResidencyManager(StateLayoutManifest(), self.layout)
        self.sim = FakeClock(0.0)

    def sched(self, rt, **kw):
        return Scheduler(rt, self.gate, self.res, kv_layout=self.layout, clock=self.sim, **kw)


class RunTests(SchedBase):
    def test_ladder(self):
        self.assertEqual([choose_shape(n).width for n in (1, 2, 3, 5, 9, 16)], [1, 2, 4, 8, 16, 16])
        self.assertEqual(choose_shape(40), BatchShape(64, 4))
        for bad in ((3, 1), (16, 2), (64, 1), (32, 1)):
            with self.assertRaises(ValueError):
                BatchShape(*bad)

    def test_completes_with_greedy_parity_and_live_lease_every_quantum(self):
        s = self.sched(_Timed(self.sim, 1.0))
        before = self.broker.requests
        rep = s.run(reqs(4), reference=ref)
        self.assertEqual((rep.finish, rep.greedy_mismatches), ("completed", 0))
        self.assertLessEqual(rep.quantum_p99_ms, 3.5)
        self.assertEqual(rep.lease_checks, rep.quanta)
        self.assertGreaterEqual(self.broker.requests - before, rep.quanta + 2)  # acquire + per-quantum + release
        self.assertLessEqual(self.broker.max_overlap(), 1)
        self.assertIsNone(self.broker.lease)  # released

    def test_mismatch_is_counted(self):
        rep = self.sched(_Timed(self.sim)).run(reqs(2), reference=lambda r: [-1] * r.max_new)
        self.assertEqual(rep.greedy_mismatches, 2)

    def test_quantum_overrun_ends_run(self):
        rep = self.sched(_Timed(self.sim, lambda q: 4.5 if q == 2 else 1.0)).run(reqs(2), reference=ref)
        self.assertEqual(rep.finish, "quantum_overrun")
        self.assertEqual(rep.quanta, 2)

    def test_p99_math(self):
        self.assertEqual(nearest_rank_p99([1.0] * 99 + [9.0]), 1.0)
        self.assertEqual(nearest_rank_p99([1.0] * 98 + [9.0, 9.0]), 9.0)
        self.assertEqual(nearest_rank_p99([]), 0.0)

    def test_trace_event(self):
        sink = MemoryTraceSink()
        w = sink.open("t", "a" * 64, "treatment", "b" * 64)
        self.sched(_Timed(self.sim), trace=w).run(reqs(2), reference=ref)
        w.finalize()
        ev = parse_bundle(sink.text("t")).events
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].verdict, "pass")


class PreemptTests(SchedBase):
    def test_flag_arrival_preempts_within_one_microquantum(self):
        flag = {"on": False}
        rt = _Timed(self.sim, 1.0, hook=lambda q: flag.update(on=True) if q == 3 else None)
        rep = self.sched(rt, interactive_pending=lambda: flag["on"]).run(reqs(4, new=8), reference=ref)
        self.assertEqual((rep.finish, rep.reason), ("preempted", "interactive_pending"))
        self.assertEqual(rep.quanta, 3)  # arrival landed inside quantum 3; no quantum 4 started
        self.assertLessEqual(rep.quanta_after_interactive, 1)
        self.assertEqual(rt.q, 3)

    def test_real_interactive_acquire_revokes_lease_and_run_yields(self):
        arrived = {}

        def hook(q):
            if q == 2:
                arrived["lease"] = GateClient(self.broker.path, "ui", env={}, clock=self.broker.clock).acquire("interactive", 0.0)

        rt = _Timed(self.sim, 1.0, hook=hook)
        rep = self.sched(rt).run(reqs(4, new=8), reference=ref)
        self.assertEqual(rep.finish, "preempted")
        self.assertEqual(rt.q, 2)
        self.assertIn("lease", arrived)
        self.assertLessEqual(self.broker.max_overlap(), 1)

    def test_preempted_run_skips_parity_claim(self):
        rep = self.sched(_Timed(self.sim, hook=lambda q: None), interactive_pending=lambda: True).run(reqs(2), reference=ref)
        self.assertEqual((rep.finish, rep.quanta, rep.greedy_mismatches), ("preempted", 0, 0))


class KVCapTests(SchedBase):
    def test_b64_at_4k_fails_closed_before_gate_or_runtime(self):
        rt = _Timed(self.sim)
        s = self.sched(rt)
        before = self.broker.requests
        with self.assertRaises(KVPartitionRefused) as cm:
            s.run(reqs(64, ctx=4090, new=6), BatchShape(64, 4))
        self.assertEqual(cm.exception.reason, "kv_partition")
        self.assertEqual((rt.q, self.broker.requests, len(self.broker.grants)), (0, before, 0))
        need = s.kv_need(BatchShape(64, 4), 4096)
        self.assertGreater(need, 3 * GiB)  # inferred from HybridStateLayout, ~3.3 GiB

    def test_b64_at_2k_admits_as_four_segments(self):
        rt = _Timed(self.sim, 2.0)
        s = self.sched(rt)
        rep = s.run(reqs(64, ctx=2040, new=2), BatchShape(64, 4), ref)
        self.assertEqual((rep.finish, rep.greedy_mismatches), ("completed", 0))
        self.assertLessEqual(s.kv_need(BatchShape(64, 4), 2048), 3 * GiB)
        self.assertEqual(rt.q, 4 + 4)  # 4 prefill segments + 4 segment-steps (1 decode step)

    def test_vram_cap_enforced(self):
        s = self.sched(_Timed(self.sim), limits=SchedulerLimits(vram_gb=0.5))
        with self.assertRaises(ResidencyRefused):
            s.run(reqs(2))
        self.assertEqual(self.broker.grants, [])

    def test_qualify_shape_reports_reasons(self):
        s = self.sched(_Timed(self.sim, 3.9))
        q = s.qualify_shape(BatchShape(2), reqs(2), ref)
        self.assertFalse(q.ok)
        self.assertIn("quantum_p99", q.reasons)
        q = self.sched(_Timed(self.sim, 1.0)).qualify_shape(BatchShape(64, 4), reqs(64, ctx=4090, new=6), ref)
        self.assertEqual((q.ok, q.reasons), (False, ("kv_partition",)))
        self.assertTrue(self.sched(_Timed(self.sim, 1.0)).qualify_shape(BatchShape(4), reqs(4), ref).ok)
