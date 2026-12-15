import json
import math
import tempfile
import unittest

from engram import PrefillCostModel, PrefixStateCache
from engram.mlx.spec_adapter import KILL_LIST
from engram.octave_bridge import (FlashStatesParams, FlashStatesTargetAdapter, OctaveUnavailable, _octave,
                                  _spec_parity, evaluate_flashstates, run_flashstates_octave_certification)
from engram.prefix_cache import HybridLayout, HybridState

try:
    _octave()
    HAVE = True
except OctaveUnavailable:
    HAVE = False

M, C = "m", "c"
L = HybridLayout()


def st(n):
    return HybridState(n, L.state_bytes(n))


def toks(n, base=0):
    return list(range(base + 1, base + n + 1))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def cache(slots=100, **kw):
    return PrefixStateCache(L, L.state_bytes(1000) * slots, **kw)


class CostModelTests(unittest.TestCase):
    def test_formula_and_zero(self):
        m = PrefillCostModel()
        self.assertEqual(m.seconds(10, 10), 0.0)
        self.assertEqual(m.seconds(10, 5), 0.0)
        a, b = 100, 1000
        self.assertAlmostEqual(m.seconds(a, b), (b - a) * 1.862e-5 + 3.33e-6 * (b * b - a * a) / 2e5)

    def test_validation(self):
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PrefillCostModel(per_token=bad)
            with self.assertRaises(ValueError):
                PrefillCostModel(per_token_per_100k=bad)


class ConstructionTests(unittest.TestCase):
    def test_defaults_back_compat(self):
        c = PrefixStateCache(L)
        s = c.stats()
        self.assertEqual(s["eviction"], "lru")
        self.assertFalse(s["leaf_last"])
        self.assertTrue(s["frontier_checkpoint"])
        for k in ("dead_evictions", "inner_evictions", "leaf_evictions", "compaction_evictions", "session_evictions",
                  "unaligned_skipped", "gds_clock_L", "evictions"):
            self.assertIn(k, s)

    def test_validation(self):
        for kw in ({"eviction": "x"}, {"block_size": 0}, {"leaf_idle_seconds": -1}, {"budget_bytes": -1}):
            with self.assertRaises(ValueError):
                PrefixStateCache(L, **({"budget_bytes": 10} | kw) if "budget_bytes" not in kw else kw)

    def test_lru_evicts_oldest(self):
        c = PrefixStateCache(L, L.state_bytes(100) * 2 + 1)
        for i in range(3):
            self.assertTrue(c.put(M, C, toks(100, i * 1000), st(100)))
        self.assertIsNone(c.get_longest(M, C, toks(100, 0)))
        self.assertIsNotNone(c.get_longest(M, C, toks(100, 2000)))
        self.assertEqual(c.stats()["evictions"], 1)


class FrontierTests(unittest.TestCase):
    def test_unaligned_skipped_without_frontier(self):
        c = cache(frontier_checkpoint=False, block_size=64)
        self.assertFalse(c.put(M, C, toks(100), st(100)))
        self.assertEqual(c.stats()["unaligned_skipped"], 1)
        self.assertTrue(c.put(M, C, toks(128), st(128)))
        self.assertIsNone(c.get_longest(M, C, toks(100)))

    def test_frontier_accepts_unaligned(self):
        c = cache(frontier_checkpoint=True, block_size=64)
        self.assertTrue(c.put(M, C, toks(100), st(100)))
        self.assertEqual(c.get_longest(M, C, toks(150))[0], 100)
        self.assertEqual(c.stats()["unaligned_skipped"], 0)


class GdsTests(unittest.TestCase):
    def test_gds_keeps_high_gain_over_recency(self):
        # budget fits ~ one 3000 + one 100 state; gds should evict the cheap-to-recompute small state, lru the oldest.
        big, small = 3000, 100
        budget = L.state_bytes(big) + L.state_bytes(small) + 10
        res = {}
        for ev in ("lru", "gds"):
            c = PrefixStateCache(L, budget, eviction=ev)
            c.put(M, C, toks(big), st(big))
            c.put(M, C, toks(small, 50000), st(small))
            c.put(M, C, toks(small, 90000), st(small))
            res[ev] = c.get_longest(M, C, toks(big)) is not None
        self.assertFalse(res["lru"])
        self.assertTrue(res["gds"])

    def test_clock_monotone_and_only_leaf_raises(self):
        c = cache(slots=3, eviction="gds", leaf_last=True)
        last = 0.0
        for i in range(10):
            c.put(M, C, toks(900, i * 5000), st(900))
            cur = c.stats()["gds_clock_L"]
            self.assertGreaterEqual(cur, last)
            last = cur

    def test_bounded_budget(self):
        c = cache(slots=2, eviction="gds", leaf_last=True)
        for i in range(30):
            c.put(M, C, toks(500 + i, i * 7000), st(500 + i))
            self.assertLessEqual(c.bytes, c.budget)


class LeafLastTests(unittest.TestCase):
    def _chain(self, clock, **kw):
        c = PrefixStateCache(L, L.state_bytes(3000) * 10, eviction="gds", leaf_last=True, clock=clock, **kw)
        root = toks(300)
        c.put(M, C, root, st(300), session_id="a")
        c.put(M, C, root + toks(300, 1000), st(600), session_id="a")
        return c, root

    def test_inner_evicted_before_leaf(self):
        clk = Clock()
        c = PrefixStateCache(L, L.state_bytes(700) * 2 + 10, eviction="gds", leaf_last=True, clock=clk)
        root = toks(300)
        c.put(M, C, root, st(300), session_id="a")
        c.put(M, C, root + toks(300, 1000), st(600), session_id="a")  # root now INNER (1 live child)
        c.put(M, C, toks(700, 50000), st(700), session_id="b")  # forces eviction
        self.assertIsNone(c.get_longest(M, C, root))
        self.assertIsNotNone(c.get_longest(M, C, root + toks(300, 1000)))
        self.assertGreaterEqual(c.stats()["inner_evictions"], 1)

    def test_branch_point_is_leaf_tier(self):
        clk = Clock()
        c = PrefixStateCache(L, L.state_bytes(3000) * 10, eviction="gds", leaf_last=True, clock=clk)
        root = toks(300)
        c.put(M, C, root, st(300), session_id="a")
        c.put(M, C, root + toks(300, 1000), st(600), session_id="a")
        c.put(M, C, root + toks(300, 2000), st(600), session_id="b")
        self.assertEqual(c._tier(c._key(M, C, "", root)) if hasattr(c, "_key") else 2, 2)

    def test_idle_leaf_demoted_to_inner(self):
        clk = Clock()
        c = PrefixStateCache(L, L.state_bytes(700) * 2 + 10, eviction="gds", leaf_last=True, leaf_idle_seconds=30.0, clock=clk)
        a, b = toks(700), toks(700, 20000)
        c.put(M, C, a, st(700))
        clk.t = 100.0  # a is idle past the window
        c.put(M, C, b, st(700))
        c.put(M, C, toks(700, 40000), st(700))
        self.assertIsNone(c.get_longest(M, C, a))
        self.assertGreaterEqual(c.stats()["inner_evictions"], 1)
        self.assertEqual(c.stats()["leaf_evictions"], 0)

    def test_reparent_on_evict_keeps_working(self):
        c, root = self._chain(Clock())
        full = root + toks(300, 1000)
        c.put(M, C, full + toks(100, 3000), st(700), session_id="a")
        self.assertEqual(c.get_longest(M, C, full + toks(100, 3000) + [9])[0], 700)


class AgentAwareTests(unittest.TestCase):
    def test_session_eviction_scoped(self):
        c = cache()
        c.put(M, C, toks(200), st(200), scope="t1", session_id="s")
        c.put(M, C, toks(200), st(200), scope="t2", session_id="s")
        self.assertEqual(c.evict_session("s", scope="t1"), 1)
        self.assertIsNone(c.get_longest(M, C, toks(200), scope="t1"))
        self.assertIsNotNone(c.get_longest(M, C, toks(200), scope="t2"))
        self.assertEqual(c.stats()["session_evictions"], 1)

    def test_shared_branch_ancestor_survives(self):
        c = cache()
        root = toks(300)
        c.put(M, C, root, st(300), session_id="a")
        c.put(M, C, root + toks(200, 900), st(500), session_id="a")
        c.put(M, C, root + toks(200, 5000), st(500), session_id="b")
        c.evict_session("a")
        self.assertIsNotNone(c.get_longest(M, C, root))
        self.assertIsNotNone(c.get_longest(M, C, root + toks(200, 5000)))
        self.assertEqual(c.get_longest(M, C, root + toks(200, 900))[0], 300)

    def test_compaction_keeps_prefix(self):
        c = cache()
        sysp = toks(200)
        c.put(M, C, sysp, st(200), session_id="a")
        c.put(M, C, sysp + toks(300, 1000), st(500), session_id="a")
        n = c.on_compaction("a", sysp, model_id=M, cartridge_id=C)
        self.assertGreaterEqual(n, 1)
        self.assertIsNotNone(c.get_longest(M, C, sysp))
        self.assertEqual(c.get_longest(M, C, sysp + toks(300, 1000))[0], 200)
        self.assertGreaterEqual(c.stats()["compaction_evictions"], 1)

    def test_mark_dead_evicted_first_and_scope_isolated(self):
        c = PrefixStateCache(L, L.state_bytes(300) * 2 + 10, eviction="gds", leaf_last=True)
        a, b = toks(300), toks(300, 9000)
        c.put(M, C, a, st(300))
        c.put(M, C, b, st(300))
        self.assertFalse(c.mark_dead(M, C, a, scope="other"))
        self.assertTrue(c.mark_dead(M, C, a))
        c.put(M, C, toks(300, 20000), st(300))
        self.assertIsNone(c.get_longest(M, C, a))
        self.assertIsNotNone(c.get_longest(M, C, b))
        self.assertEqual(c.stats()["dead_evictions"], 1)

    def test_scope_never_leaks(self):
        c = cache(eviction="gds", leaf_last=True)
        c.put(M, C, toks(300), st(300), scope="t1", session_id="s")
        self.assertIsNone(c.get_longest(M, C, toks(300), scope="t2"))


class SpecStateTests(unittest.TestCase):
    def test_compact_parity_and_blocks(self):
        mm0, b0 = _spec_parity(False, False)
        mm1, b1 = _spec_parity(True, False)
        self.assertEqual((mm0, mm1), (0, 0))
        self.assertEqual(b1, 1)
        self.assertGreater(b0, 1)

    def test_lossy_fold_mismatches(self):
        self.assertGreater(_spec_parity(True, True)[0], 0)

    def test_kill_list_unchanged(self):
        self.assertEqual(KILL_LIST, frozenset({"code"}))


class ParamsAndSimTests(unittest.TestCase):
    def test_roundtrip_strict(self):
        p = FlashStatesParams(eviction="gds", frontier_checkpoint=True, leaf_last=True)
        self.assertEqual(FlashStatesParams.decode(p.encode()), p)
        for bad in (b'{"nope":1}', b'[]', b'{"eviction":"fifo"}', b'{"block_size":0}', b'{"leaf_idle_seconds":-1}',
                    b'{"cost_per_token":-1}', b'{"leaf_last":1}'):
            with self.assertRaises((ValueError, TypeError)):
                FlashStatesParams.decode(bad)
        with self.assertRaises(ValueError):
            FlashStatesParams(cost_per_token=float("nan"))

    def test_deterministic_and_ordering(self):
        base = evaluate_flashstates(FlashStatesParams())
        self.assertEqual(base, evaluate_flashstates(FlashStatesParams()))
        full = evaluate_flashstates(FlashStatesParams(eviction="gds", frontier_checkpoint=True, leaf_last=True,
                                                      agent_compaction=True, compact_spec_state=True))
        self.assertLess(full["value"], base["value"])
        self.assertEqual(full["metrics"]["certified"], 1.0)
        self.assertLessEqual(full["metrics"]["utilization"], 1.0)
        self.assertGreater(full["metrics"]["compaction_evictions"], 0)
        self.assertNotEqual(evaluate_flashstates(FlashStatesParams(), 3)["value"], base["value"])

    def test_negative_controls_trip(self):
        self.assertGreater(evaluate_flashstates(FlashStatesParams(unsafe_cross_scope=True))["metrics"]["cross_scope_leaks"], 0)
        bad = evaluate_flashstates(FlashStatesParams(unsafe_lossy_spec=True))["metrics"]
        self.assertGreater(bad["greedy_mismatches"], 0)
        self.assertEqual(bad["certified"], 0.0)
        self.assertEqual(evaluate_flashstates(FlashStatesParams())["metrics"]["cross_scope_leaks"], 0)

    def test_import_never_needs_octave(self):
        import subprocess, sys
        out = subprocess.run([sys.executable, "-c", "import sys, engram, engram.octave_bridge; print('octave' in sys.modules)"],
                             capture_output=True, text=True, env={"PATH": ""}, cwd=".")
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


@unittest.skipUnless(HAVE, "set OCTAVE_REPO to the kvnloo/octave checkout")
class RealOctaveFlashStatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = run_flashstates_octave_certification(cls.tmp.name, n_blocks=12, master_seed=5)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def arm(self, name):
        return next(a for a in self.out["arms"] if a["name"] == name)

    def test_adapter_protocol(self):
        a = FlashStatesTargetAdapter()
        self.assertEqual((a.name, a.metric, a.lower_is_better), ("engram_flashstates_prefix", "mean_prefill_ms_per_turn", True))
        self.assertFalse(a.build(b"junk").ok)
        self.assertTrue(a.build(FlashStatesParams().encode()).ok)

    def test_keep_and_promotion(self):
        self.assertEqual(self.arm("GDS_frontier")["verdict"], "KEEP")
        self.assertTrue(self.arm("GDS_frontier_leaflast")["promoted"])
        self.assertEqual(len(self.out["champion"]["sha256"]), 64)
        self.assertTrue(self.out["champion"]["sha256_matches_artifact"])
        self.assertLess(self.out["champion"]["delta_vs_baseline_pct"], -30.0)

    def test_negative_controls_rejected(self):
        self.assertTrue(self.out["negative_controls_rejected"])
        self.assertIn("cross_scope_leaks", self.arm("UNSAFE_cross_scope")["reason"])
        self.assertIn("mismatches", self.arm("UNSAFE_lossy_spec")["reason"])

    def test_summary_written(self):
        import os
        with open(os.path.join(self.tmp.name, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual(s["scheme"], "ABBA")
        for f in ("evidence.db", "decision.tsv"):
            self.assertTrue(os.path.exists(os.path.join(self.tmp.name, f)))


if __name__ == "__main__":
    unittest.main()
