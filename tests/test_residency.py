import unittest

from engram.mlx.state import HybridStateLayout, fork, Snapshot
from engram.prefix_cache import HybridLayout
from engram.residency import GiB, ResidencyManager, ResidencyRefused, StateLayoutManifest

KIB = 1024


class FlatLayout:
    """Illustrative 22 KiB per stream-token (the Q1 sizing example), no conv state."""

    def stream_bytes(self, n):
        return 22 * KIB * n


class ResidencyTests(unittest.TestCase):
    def tight(self):  # FP16-PLE style manifest: little state room left
        return StateLayoutManifest(w_ple=int(5.653 * GiB), prefix_cache=int(4.0 * GiB), w_cartridges=int(1.5 * GiB))

    def test_cap_and_default_room(self):
        m = StateLayoutManifest()
        self.assertEqual(m.cap, 18 * GiB)
        self.assertGreater(m.state_room_bytes, 0)
        with self.assertRaises(ValueError):
            StateLayoutManifest(cap=19 * GiB)

    def test_b64_at_4k_overflows_and_safe_b_computed(self):
        m = self.tight()
        room = m.state_room_bytes
        self.assertAlmostEqual(room / GiB, 3.0, delta=0.4)  # ~3 GiB KV partition
        lay = FlatLayout()
        need = 64 * lay.stream_bytes(4096)
        self.assertAlmostEqual(need / GiB, 5.5, delta=0.01)  # 22 KiB * 4096 * 64
        with self.assertRaises(ResidencyRefused) as cm:
            m.check(lay, 64, 4096)
        self.assertEqual(cm.exception.reason, "over_cap")
        b = m.max_safe_batch(lay, 4096)
        self.assertTrue(0 < b < 64)
        m.check(lay, b, 4096)  # safe B admits
        with self.assertRaises(ResidencyRefused):
            m.check(lay, b + 1, 4096)  # and one more does not
        self.assertLessEqual(m.m_total(lay, b, 4096), m.cap)
        self.assertGreater(m.m_total(lay, b + 1, 4096), m.cap)

    def test_fixed_set_alone_over_cap_refuses_everything(self):
        m = StateLayoutManifest(w_ple=int(17 * GiB))
        self.assertLess(m.state_room_bytes, 0)
        self.assertEqual(m.max_safe_batch(FlatLayout(), 16), 0)
        with self.assertRaises(ResidencyRefused):
            m.check(FlatLayout(), 1, 16)

    def test_manager_tracks_reservations_and_releases(self):
        mgr = ResidencyManager(self.tight(), FlatLayout())
        safe = mgr.max_safe_batch(4096)
        r1 = mgr.admit(safe, 4096)
        with self.assertRaises(ResidencyRefused):
            mgr.admit(1, 4096)  # room already promised
        self.assertEqual(mgr.refusals, 1)
        r1.release()
        r1.release()  # idempotent
        self.assertEqual(mgr.reserved_bytes, 0)
        with mgr.admit(1, 4096):
            self.assertGreater(mgr.reserved_bytes, 0)
        self.assertEqual(mgr.reserved_bytes, 0)

    def test_hybrid_layout_accounting_matches_prefix_cache(self):
        hl = HybridLayout()
        lay = HybridStateLayout(hl)
        for n in (1, 255, 256, 4096):
            self.assertEqual(lay.stream_bytes(n), hl.state_bytes(n))
        self.assertEqual(lay.batch_bytes(8, 512), 8 * hl.state_bytes(512))
        self.assertEqual(lay.kv_bytes(4096) - lay.kv_bytes(2048), 6 * 2 * 4 * 128 * 2 * 2048)  # only full-attn layers grow

    def test_fork_is_independent(self):
        s = Snapshot(3, 10, 7, [1, 2, 3], "sig")
        a, b = fork(s, 2)
        a.payload.append(9)
        self.assertEqual((b.payload, s.payload), ([1, 2, 3], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
