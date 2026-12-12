import os
import random
import tempfile
import threading
import unittest

from engram.gate_client import FORBIDDEN_ENV, GateClient, GateRefused
from tests.support import MockGateBroker


class GateClientTests(unittest.TestCase):
    def setUp(self):
        self.broker = MockGateBroker()
        self.addCleanup(self.broker.close)
        self.clock = self.broker.clock
        self.client = GateClient(self.broker.path, "t1", env={}, clock=self.clock)

    def test_ping_and_status(self):
        self.assertTrue(self.client.ping())
        self.assertEqual(self.client.status()["verdict"], "status")

    def test_acquire_renew_release(self):
        self.clock.advance(1)
        lease = self.client.acquire("batch", 10.0, 50)
        self.assertEqual((lease.role, lease.pressure_tier, lease.quantum_ms), ("batch", "ADMIT", 50))
        self.clock.advance(2)
        again = self.client.renew(lease)
        self.assertEqual(again.lease_id, lease.lease_id)
        self.assertGreater(again.expires_at, lease.expires_at)
        self.client.release(again)
        with self.assertRaises(GateRefused):
            self.client.renew(again)  # released lease can never be renewed

    def test_one_outstanding_batch_lease(self):
        self.clock.advance(1)
        self.client.acquire("batch", 10.0)
        with self.assertRaises(GateRefused) as cm:
            GateClient(self.broker.path, "t2", env={}, clock=self.clock).acquire("batch", 10.0)
        self.assertEqual(cm.exception.reason, "deny")

    def test_interactive_revokes_batch_and_idle_window(self):
        self.clock.advance(1)
        lease = self.client.acquire("batch", 10.0)
        self.client.acquire("interactive", 0.0)
        with self.assertRaises(GateRefused):
            self.client.renew(lease)
        with self.assertRaises(GateRefused):
            self.client.acquire("batch", 10.0)  # inside 250 ms interactive idle
        self.clock.advance(0.3)
        self.assertEqual(self.client.acquire("batch", 10.0).role, "batch")

    def test_non_admit_tiers_refuse_batch(self):
        self.clock.advance(1)
        for tier in ("HOLD", "SHED", "EMERGENCY"):
            self.broker.tier = tier
            with self.assertRaises(GateRefused) as cm:
                self.client.acquire("batch", 10.0)
            self.assertEqual(cm.exception.reason, tier.lower())

    def test_expiry_without_renew(self):
        self.clock.advance(1)
        lease = self.client.acquire("batch", 10.0)
        self.clock.advance(5.1)
        with self.assertRaises(GateRefused) as cm:
            self.client.require_live(lease)
        self.assertEqual(cm.exception.reason, "lease_expired")
        self.assertEqual(self.client.acquire("batch", 10.0).role, "batch")  # broker freed it too

    def test_fail_closed_on_absent_broker(self):
        c = GateClient(os.path.join(tempfile.gettempdir(), "engram-nope.sock"), env={})
        self.assertFalse(c.ping())
        with self.assertRaises(GateRefused) as cm:
            c.acquire("batch", 1.0)
        self.assertEqual(cm.exception.reason, "broker_absent")

    def test_fail_closed_on_dead_broker(self):
        self.broker.close(unlink=False)  # socket file remains, nobody listening
        with self.assertRaises(GateRefused) as cm:
            self.client.acquire("batch", 1.0)
        self.assertEqual(cm.exception.reason, "broker_unreachable")

    def test_fail_closed_on_bad_replies(self):
        self.clock.advance(1)
        for mode, reason in (("garbage", "reply_malformed"), ("close", "broker_closed"),
                             ("wrong_req_id", "reply_mismatch"), ("bad_grant", "grant_malformed")):
            self.broker.mode = mode
            with self.assertRaises(GateRefused) as cm:
                self.client.acquire("batch", 1.0)
            self.assertEqual(cm.exception.reason, reason, mode)
            self.broker.mode = "normal"
            self.broker.lease = None  # drop whatever the bad-reply grant left behind

    def test_force_small_m_refused_before_any_io(self):
        c = GateClient(self.broker.path, "t3", env={FORBIDDEN_ENV: "1"}, clock=self.clock)
        before = self.broker.requests
        with self.assertRaises(GateRefused) as cm:
            c.acquire("batch", 1.0)
        self.assertEqual(cm.exception.reason, "forbidden_config")
        self.assertFalse(c.ping())
        self.assertEqual(self.broker.requests, before)

    def test_concurrent_acquire_single_winner(self):
        self.clock.advance(1)
        wins, lock = [], threading.Lock()

        def go(i):
            try:
                l = GateClient(self.broker.path, f"w{i}", env={}, clock=self.clock).acquire("batch", 1.0)
                with lock:
                    wins.append(l)
            except GateRefused:
                pass

        ts = [threading.Thread(target=go, args=(i,)) for i in range(24)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(wins), 1)
        self.assertEqual(self.broker.max_overlap(), 1)

    def test_10k_transitions_never_overlap(self):
        rng = random.Random(0xE6)
        held, grants, refusals = None, 0, 0
        peers = [GateClient(self.broker.path, f"p{i}", env={}, clock=self.clock) for i in range(3)]
        while self.broker.requests < 10_000:  # real socket round-trips, not loop iterations
            c = peers[rng.randrange(3)]
            act = rng.choice(("acquire", "acquire", "renew", "release", "revoke", "interactive", "tick", "tier"))
            try:
                if act == "acquire":
                    held = c.acquire("batch", 10.0)
                    grants += 1
                elif act == "renew" and held:
                    held = c.renew(held)
                elif act == "release" and held:
                    c.release(held)
                    held = None
                elif act == "revoke":
                    c.revoke()
                    held = None
                elif act == "interactive":
                    c.acquire("interactive", 0.0)
                elif act == "tick":
                    self.clock.advance(rng.choice((0.1, 0.3, 1.0, 2.5, 6.0)))
                else:
                    self.broker.tier = rng.choice(("ADMIT", "ADMIT", "ADMIT", "HOLD", "SHED"))
            except GateRefused:
                refusals += 1
                if act in ("renew", "release"):
                    held = None
        self.assertGreater(grants, 200)  # the run exercised grants, refusals, expiries and revokes alike
        self.assertGreater(refusals, 200)
        self.assertLessEqual(self.broker.max_overlap(), 1)  # zero overlapping background permits
        self.assertGreaterEqual(len(self.broker.grants), grants)


if __name__ == "__main__":
    unittest.main()
