"""L1-D: fail-closed cartridge and deterministic-verifier router.

Empirical motivation ("Route Checks, Not Intelligence"):
  Always-on cross-domain sparse/PLE tables degrade out-of-domain tasks even when the
  dense backbone is 100% frozen. A fail-closed router activates a specialist cartridge
  and its matching deterministic verifier suite ONLY when the input unambiguously meets
  that cartridge's threshold; otherwise it fails closed to `base` (`ple_enabled=False`)
  with zero cross-domain bleed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass(frozen=True)
class CartridgeSpec:
    cartridge_id: str
    verifier_suite: str
    scorer: Callable[[str, dict], float]
    threshold: float = 0.85
    ple_enabled: bool = True
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RouteDecision:
    cartridge_id: str
    verifier_suite: str
    ple_enabled: bool
    score: float
    reason: str


class CartridgeRouter:
    """Fail-closed router selecting (cartridge_id, verifier_suite, ple_enabled).

    Ambiguity rule: if two cartridges both cross their thresholds within `tie_margin`,
    fail closed to `base` so competing specialist cartridges cannot collide.
    """

    def __init__(
        self,
        specs: Optional[list[CartridgeSpec]] = None,
        *,
        default_cartridge: str = "base",
        default_verifier: str = "base_checks",
        tie_margin: float = 0.05,
    ):
        self._specs: dict[str, CartridgeSpec] = {}
        self.default_cartridge = default_cartridge
        self.default_verifier = default_verifier
        self.tie_margin = tie_margin
        for s in specs or []:
            self.register(s)

    def register(self, spec: CartridgeSpec) -> None:
        if spec.cartridge_id == self.default_cartridge:
            raise ValueError(f"cannot register reserved default cartridge {spec.cartridge_id!r}")
        self._specs[spec.cartridge_id] = spec

    def route(self, text: str, metadata: Optional[dict] = None) -> RouteDecision:
        meta = metadata or {}
        scored: list[tuple[float, CartridgeSpec]] = []
        for spec in self._specs.values():
            s = float(spec.scorer(text, meta))
            if s >= spec.threshold:
                scored.append((s, spec))

        if not scored:
            return RouteDecision(
                cartridge_id=self.default_cartridge,
                verifier_suite=self.default_verifier,
                ple_enabled=False,
                score=0.0,
                reason="fail_closed_below_threshold",
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        best_score, best = scored[0]
        if len(scored) > 1 and (best_score - scored[1][0]) < self.tie_margin:
            return RouteDecision(
                cartridge_id=self.default_cartridge,
                verifier_suite=self.default_verifier,
                ple_enabled=False,
                score=best_score,
                reason=f"fail_closed_ambiguous:{best.cartridge_id}_vs_{scored[1][1].cartridge_id}",
            )

        return RouteDecision(
            cartridge_id=best.cartridge_id,
            verifier_suite=best.verifier_suite,
            ple_enabled=best.ple_enabled,
            score=best_score,
            reason="matched",
        )
