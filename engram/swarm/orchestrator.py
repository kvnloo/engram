"""One controller per race. Caller owns decode, probe execution and state updates."""

from dataclasses import dataclass

from ..cartridge_router import CartridgeRouter
from ..prefix_cache import PrefixStateCache
from ..verified_store import VerifiedMemoryStore, canonical_action_hash
from .selectors import Candidate, MajoritySelector


@dataclass(frozen=True)
class SpawnDiverse:
    k: int
    families: tuple[str, ...]


@dataclass(frozen=True)
class ForkSnapshot:
    agent_id: int
    m: int
    mutation: str


@dataclass(frozen=True)
class PruneAndGraveyard:
    agent_ids: tuple[int, ...]
    defect_sig: str


@dataclass(frozen=True)
class ProbeDistinguish:
    cluster_a: str
    cluster_b: str


@dataclass(frozen=True)
class SwitchCartridge:
    agent_id: int
    cartridge_id: str


@dataclass(frozen=True)
class CollapseAndRetire:
    winner: int


Action = (
    SpawnDiverse
    | ForkSnapshot
    | PruneAndGraveyard
    | ProbeDistinguish
    | SwitchCartridge
    | CollapseAndRetire
)


@dataclass(frozen=True)
class SwarmState:
    agents: tuple[Candidate, ...] = ()
    completed: frozenset[int] = frozenset()
    verified: int | None = None
    fork_from: int | None = None
    route_agent: int | None = None
    target: int = 20
    exhausted: bool = False


class SwarmOrchestrator:
    def __init__(
        self,
        selector: MajoritySelector,
        cache: PrefixStateCache,
        store: VerifiedMemoryStore,
        router: CartridgeRouter,
        *,
        task: str,
        cartridge: str,
        collapse=0.6,
        probe=0.1,
    ):
        if not task or not cartridge or not 0 <= probe < collapse <= 1:
            raise ValueError("invalid race")
        self.selector, self.cache, self.store, self.router = (
            selector,
            cache,
            store,
            router,
        )
        self.task, self.cartridge = task, cartridge
        self.collapse, self.probe = collapse, probe
        self.probed = self.retired = False

    def boundary(
        self, s: SwarmState, *, metadata=None, verifier_hash="", output=None
    ) -> Action | None:
        """None continues decode; target is the caller's live lane budget."""
        if self.retired:
            raise RuntimeError("race retired")
        ids = {r.agent for r in s.agents}
        if (
            not 1 <= s.target <= 64
            or not s.completed <= ids
            or len(ids) != len(s.agents)
        ):
            raise ValueError("invalid lanes")
        if s.verified is not None:
            if s.verified not in s.completed or not verifier_hash or output is None:
                raise ValueError("missing verification evidence")
            self.store.promote_champion(
                self.task, self.cartridge, verifier_hash, score=1.0, output=output
            )
            self.retired = True
            return CollapseAndRetire(s.verified)
        if not ids:
            return SpawnDiverse(s.target, ("direct", "decompose", "challenge"))
        if s.route_agent is not None:
            if s.route_agent not in ids:
                raise ValueError("unknown lane")
            return SwitchCartridge(
                s.route_agent, self.router.route("", metadata).cartridge_id
            )
        result = self.selector.select(s.agents)
        ready = result.winner in s.completed and bool(result.ranking[0][0])
        if s.exhausted or (
            ready and result.converged and result.margin >= self.collapse
        ):
            self.retired = True
            return CollapseAndRetire(result.winner)
        if not self.probed and len(result.ranking) > 1 and result.margin <= self.probe:
            self.probed = True
            return ProbeDistinguish(result.ranking[0][0], result.ranking[1][0])
        if len(ids) > s.target:
            ranks = {c: i for i, (c, _) in enumerate(result.ranking)}
            order = sorted(
                s.agents,
                key=lambda r: (
                    r.agent != result.winner,
                    ranks.get(r.cluster, 65),
                    -r.quality,
                    r.agent,
                ),
            )
            removed = order[s.target :]
            sig = canonical_action_hash(
                "prune", sorted((r.structure, r.cluster) for r in removed)
            )
            if not self.store.is_buried(self.task, self.cartridge, sig):
                self.store.bury(
                    self.task,
                    self.cartridge,
                    sig,
                    reason="budget prune, not verifier failure",
                )
            return PruneAndGraveyard(tuple(r.agent for r in removed), sig)
        if s.fork_from is not None and len(ids) < s.target:
            if s.fork_from not in ids:
                raise ValueError("unknown parent")
            return ForkSnapshot(s.fork_from, s.target - len(ids), "diversify")
        return None

    def fork(self, action: ForkSnapshot, model, tokens, *, residency=None):
        """Supply the parent's exact tokens. Caller releases the returned ForkSet."""
        hit = self.cache.get_longest(model, self.cartridge, tokens, scope=self.task)
        if not hit or hit[0] != len(tokens) or hit[1].n_tokens != len(tokens):
            raise LookupError("no exact snapshot")
        if action.m < 1 or action.m * hit[1].nbytes > self.cache.budget:
            raise ValueError("fork budget")
        return self.cache.fork(hit[1], action.m, residency=residency)
