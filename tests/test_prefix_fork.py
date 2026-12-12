import unittest

from engram.mlx.state import HybridStateLayout
from engram.prefix_cache import (ForkParityError, HybridLayout, HybridState, PrefixStateCache, fork_state, state_digest)
from engram.residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest

LAY = HybridLayout()


def st(n=8, seed=1):
    return HybridState(n, LAY.state_bytes(n), conv={0: [[seed, 2], [3, 4]]}, kv={2: ([seed] * n, [seed + 1] * n)})


class ScopeTests(unittest.TestCase):
    def test_zero_cross_scope_leak(self):
        c = PrefixStateCache(LAY, budget_bytes=GiB)
        ids = list(range(8))
        s1, s2 = st(seed=1), st(seed=2)
        self.assertTrue(c.put("m", "c", ids, s1, scope="polA/private"))
        self.assertIsNone(c.get_longest("m", "c", ids, scope="polB/private"))  # other policy
        self.assertIsNone(c.get_longest("m", "c", ids, scope="polA/public"))   # other privacy tier
        self.assertIsNone(c.get_longest("m", "c", ids))                        # unscoped caller
        c.put("m", "c", ids, s2, scope="polB/private")
        self.assertIs(c.get_longest("m", "c", ids, scope="polA/private")[1], s1)
        self.assertIs(c.get_longest("m", "c", ids, scope="polB/private")[1], s2)

    def test_eviction_stays_scoped(self):
        one = LAY.state_bytes(8)
        c = PrefixStateCache(LAY, budget_bytes=one * 2)
        for i, sc in enumerate(("a", "b", "c")):
            c.put("m", "c", list(range(8)), st(seed=i), scope=sc)
        self.assertEqual(c.evictions, 1)
        self.assertIsNone(c.get_longest("m", "c", list(range(8)), scope="a"))
        self.assertIsNotNone(c.get_longest("m", "c", list(range(8)), scope="c"))
        self.assertLessEqual(c.bytes, c.budget)


class ForkTests(unittest.TestCase):
    def test_deterministic_fork_parity(self):
        p = st()
        kids = fork_state(p, 3)
        self.assertEqual({state_digest(k) for k in kids} | {state_digest(p)}, {state_digest(p)})
        self.assertEqual(state_digest(fork_state(st(), 1)[0]), state_digest(fork_state(st(), 1)[0]))

    def test_children_never_mutate_parent(self):
        p = st()
        d0 = state_digest(p)
        c = PrefixStateCache(LAY)
        with c.fork(p, 2) as fs:
            fs.children[0].conv[0][0][0] = 999
            fs.children[1].kv[2][0].append(7)
            self.assertNotEqual(state_digest(fs.children[0]), d0)
        self.assertEqual(state_digest(p), d0)
        self.assertNotEqual(state_digest(fs.children[0]), state_digest(fs.children[1]))

    def test_write_through_is_detected(self):
        p = st()
        c = PrefixStateCache(LAY)
        with self.assertRaises(ForkParityError):
            with c.fork(p, 1):
                p.conv[0][0][0] = -1  # a bug that mutates the parent while children exist

    def test_digest_covers_conv_kv_and_length(self):
        base = state_digest(st())
        self.assertNotEqual(base, state_digest(st(seed=5)))
        self.assertNotEqual(base, state_digest(st(n=9)))
        h = st()
        h.meta["x"] = 1
        self.assertEqual(base, state_digest(h))  # meta is bookkeeping

    def test_fork_admitted_by_residency_and_released(self):
        lay = HybridStateLayout(LAY)
        mgr = ResidencyManager(StateLayoutManifest(), lay)
        c = PrefixStateCache(LAY)
        with c.fork(st(), 4, residency=mgr, context_len=512):
            self.assertGreater(mgr.reserved_bytes, 0)
        self.assertEqual(mgr.reserved_bytes, 0)
        with self.assertRaises(ResidencyRefused):
            c.fork(st(), 1000, residency=mgr, context_len=4096)
        self.assertEqual(mgr.reserved_bytes, 0)

    def test_fork_bounded_by_cache_budget(self):
        c = PrefixStateCache(LAY, budget_bytes=GiB)
        big = st(n=4096)
        with self.assertRaises(ForkParityError):
            c.fork(big, GiB // big.nbytes + 2, residency=ResidencyManager(StateLayoutManifest(), HybridStateLayout(LAY)))
