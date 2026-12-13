import unittest

from engram.cartridge_router import CartridgeSpec
from engram.prefix_cache import HybridState
from engram.swarm import orchestrator as o


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.store = o.VerifiedMemoryStore()
        self.addCleanup(self.store.close)
        self.cache = o.PrefixStateCache()
        self.router = o.CartridgeRouter()
        self.controller = o.SwarmOrchestrator(
            o.MajoritySelector(),
            self.cache,
            self.store,
            self.router,
            task="t",
            cartridge="base",
        )
        self.act = self.controller.boundary
        self.pair = (o.Candidate(1, "x"), o.Candidate(2, "y"))

    def test_probe_then_prune(self):
        spawn = self.act(o.SwarmState())
        assert isinstance(spawn, o.SpawnDiverse)
        self.assertEqual(spawn.k, 20)
        s = o.SwarmState(self.pair, target=1)
        self.assertEqual(self.act(s), o.ProbeDistinguish("x", "y"))
        prune = self.act(s)
        assert isinstance(prune, o.PruneAndGraveyard)
        self.assertEqual(prune.agent_ids, (2,))
        self.assertEqual(prune, self.act(s))
        record = self.store.is_buried("t", "base", prune.defect_sig)
        assert record
        self.assertEqual(record.hits, 1)

    def test_fork(self):
        action = self.act(o.SwarmState(self.pair[:1], fork_from=1, target=3))
        assert isinstance(action, o.ForkSnapshot)
        state = HybridState(2, 16, conv={0: [1]})
        self.cache.put("m", "base", [1, 2], state, scope="t")
        with self.assertRaises(LookupError):
            self.controller.fork(action, "m", [1, 2, 3])
        with self.controller.fork(action, "m", [1, 2]) as forks:
            forks.children[0].conv[0][0] = 2
            self.assertEqual(forks.children[1].conv[0], [1])
            forks.verify()

    def test_switch(self):
        s = o.SwarmState(self.pair, route_agent=1)
        self.router.register(CartridgeSpec("a", "v", lambda t, m: 1))
        self.assertEqual(self.act(s), o.SwitchCartridge(1, "a"))
        self.router.register(CartridgeSpec("b", "v", lambda t, m: 1))
        self.assertEqual(self.act(s), o.SwitchCartridge(1, "base"))

    def test_collapse(self):
        self.assertEqual(
            self.act(o.SwarmState(self.pair[:1], frozenset({1}))),
            o.CollapseAndRetire(1),
        )
        self.assertEqual(self.store.export_champions(), [])
        with self.assertRaises(RuntimeError):
            self.act(o.SwarmState())

    def test_verified(self):
        s = o.SwarmState(self.pair, frozenset({2}), verified=2)
        with self.assertRaises(ValueError):
            self.act(s)
        self.assertEqual(
            self.act(s, verifier_hash="v", output="ok"), o.CollapseAndRetire(2)
        )
        champion = self.store.get_champion("t", "base", "v")
        assert champion
        self.assertEqual(champion.output, "ok")
