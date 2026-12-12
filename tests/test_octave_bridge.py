import dataclasses
import tempfile
import unittest

from engram.octave_bridge import (EngramTargetAdapter, OctaveUnavailable, SchedulerParams, _octave, constraints, evaluate)

try:
    _octave()
    HAVE = True
except OctaveUnavailable:
    HAVE = False


class ParamTests(unittest.TestCase):
    def test_roundtrip_and_strict(self):
        p = SchedulerParams(width=16)
        self.assertEqual(SchedulerParams.decode(p.encode()), p)
        for bad in (b'{"nope":1}', b'{"width":3}', b'[]', b'{"width":64,"segments":1}', b'{"context_len":0}'):
            with self.assertRaises((ValueError, TypeError)):
                SchedulerParams.decode(bad)

    def test_import_engram_never_needs_octave(self):
        import subprocess, sys
        out = subprocess.run([sys.executable, "-c", "import sys, engram, engram.octave_bridge; print('octave' in sys.modules)"],
                             capture_output=True, text=True, env={"PATH": ""}, cwd=".")
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


class SimTests(unittest.TestCase):
    def test_wider_is_faster_per_token_and_clean(self):
        a, b = evaluate(SchedulerParams(width=4)), evaluate(SchedulerParams(width=16))
        self.assertTrue(a["ok"] and b["ok"])
        self.assertLess(b["value"], a["value"])
        self.assertEqual(b["metrics"]["greedy_mismatches"], 0.0)
        self.assertEqual(b["metrics"]["certified"], 1.0)
        self.assertLessEqual(b["metrics"]["quantum_p99_ms"], 3.5)

    def test_unsafe_knobs_trip_metrics(self):
        self.assertGreater(evaluate(SchedulerParams(width=16, lossy_kernel=True))["metrics"]["greedy_mismatches"], 0)
        self.assertGreater(evaluate(SchedulerParams(width=16, spike_ms=1.0))["metrics"]["quantum_p99_ms"], 3.5)

    def test_b64_at_4k_refused_in_sim(self):
        r = evaluate(SchedulerParams(width=64, segments=4, context_len=4096))
        self.assertEqual((r["ok"], r["detail"]), (False, "kv_partition"))

    def test_deterministic(self):
        self.assertEqual(evaluate(SchedulerParams(width=8), 3), evaluate(SchedulerParams(width=8), 3))

    def test_no_cross_scope_leak_in_workload(self):
        self.assertEqual(evaluate(SchedulerParams())["metrics"]["certified"], 1.0)


@unittest.skipUnless(HAVE, "octave not importable (set OCTAVE_REPO or PYTHONPATH)")
class RealOctaveTests(unittest.TestCase):
    def run_engine(self, base: SchedulerParams, cand: SchedulerParams):
        import octave
        from octave.archive import FunnelConfig
        wd = tempfile.TemporaryDirectory()
        self.addCleanup(wd.cleanup)
        eng = octave.OctaveEngine(EngramTargetAdapter(), wd.name, funnel=FunnelConfig(n_blocks=12, master_seed=5))
        eng.start(base.encode())
        return eng.step(cand.encode())

    def test_constraints_present(self):
        self.assertGreaterEqual(len(constraints()), 4)

    def test_admits_feasible_faster_config(self):
        r = self.run_engine(SchedulerParams(), SchedulerParams(width=16))
        self.assertTrue(r.promoted, r)
        self.assertEqual(r.verdict, "KEEP")

    def test_rejects_greedy_mismatch(self):
        r = self.run_engine(SchedulerParams(), SchedulerParams(width=16, lossy_kernel=True))
        self.assertFalse(r.promoted)
        self.assertEqual(r.verdict, "REJECT")

    def test_rejects_p99_over_3_5(self):
        r = self.run_engine(SchedulerParams(), SchedulerParams(width=16, spike_ms=1.0))
        self.assertFalse(r.promoted)
        self.assertEqual(r.verdict, "REJECT")

    def test_rejects_kv_partition_breach(self):
        r = self.run_engine(SchedulerParams(), SchedulerParams(width=64, segments=4, context_len=4096))
        self.assertFalse(r.promoted)
        self.assertEqual(r.verdict, "REJECT")
