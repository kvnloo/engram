"""Classical graph heuristics. Scores are not calibrated correctness probabilities."""

from dataclasses import dataclass
from math import ceil, exp, fsum, sqrt, tanh


@dataclass(frozen=True)
class Candidate:
    agent: int
    cluster: str
    clean_eos: bool = False
    quality: float = 0.0  # bounded observable verifier, format and closure evidence
    structure: str = ""
    invariants: frozenset = frozenset()


@dataclass(frozen=True)
class Selection:
    winner: int
    ranking: tuple[
        tuple[str, float], ...
    ]  # (cluster, normalized mass), strongest first
    steps: int = 0
    residual: float = 0.0
    converged: bool = True

    @property
    def margin(self):
        return self.ranking[0][1] - (self.ranking[1][1] if len(self.ranking) > 1 else 0)


def graph(rows, strength=1.0):
    """Symmetric signed couplings; diverse independent agreement counts more."""
    n = len(rows)
    if not 0 <= strength <= 2 or not 1 <= n <= 64:
        raise ValueError("invalid graph size or coupling")

    def edge(a, b):
        if a.agent == b.agent:
            return 0.0
        union = a.invariants | b.invariants
        overlap = len(a.invariants & b.invariants) / len(union) if union else 0
        sign = 1 if a.cluster == b.cluster else -1
        return (
            strength
            * sign
            * (1 + overlap)
            * (1 if a.structure != b.structure else 0.5)
            / n
        )

    return [[edge(a, b) for b in rows] for a in rows]


class MajoritySelector:
    def weights(self, rows):
        return [1.0] * len(rows), {}

    def select(self, candidates):
        rows = sorted(candidates, key=lambda r: r.agent)
        if not 1 <= len(rows) <= 64 or len({r.agent for r in rows}) != len(rows):
            raise ValueError("need 1..64 unique agents")
        if any(not -1 <= r.quality <= 1 for r in rows):
            raise ValueError("invalid quality")
        rows = [r for r in rows if r.cluster] or rows[:1]
        weights, receipt = self.weights(rows)
        mass = {}
        first = {}
        for r, w in zip(rows, weights):
            mass[r.cluster] = mass.get(r.cluster, 0) + w
            first.setdefault(r.cluster, r.agent)
        total = fsum(weights)
        order = sorted(mass, key=lambda c: (-mass[c], first[c]))
        return Selection(
            first[order[0]], tuple((c, mass[c] / total) for c in order), **receipt
        )


class WeightedEosSelector(MajoritySelector):
    def weights(self, rows):
        return [1 if r.clean_eos else 0.5 for r in rows], {}


@dataclass(frozen=True)
class QuantumWalkSelector(MajoritySelector):
    time: float = 1.0
    strength: float = 1.0

    def weights(self, rows):
        if not 0 <= self.time <= 4:
            raise ValueError("time outside integration range")
        a = graph(rows, self.strength)
        for i, r in enumerate(rows):
            a[i][i] = r.quality
        # H = -A + diag(-quality). Bound RK4 steps by the infinity norm.
        steps = max(1, ceil(self.time * max(sum(map(abs, row)) for row in a) * 32))
        dt = self.time / steps

        def slope(v):
            return [1j * dt * sum(x * y for x, y in zip(row, v)) for row in a]

        def add(v, k, f):
            return [x + f * y for x, y in zip(v, k)]

        v = [exp(r.quality / 2) for r in rows]
        norm = sqrt(fsum(x * x for x in v))
        v = [x / norm for x in v]
        for _ in range(steps):
            b = slope(v)
            c = slope(add(v, b, 0.5))
            d = slope(add(v, c, 0.5))
            e = slope(add(v, d, 1))
            v = [
                x + (i + 2 * j + 2 * k + l) / 6 for x, i, j, k, l in zip(v, b, c, d, e)
            ]
        p = [abs(x) ** 2 for x in v]
        error = abs(fsum(p) - 1)
        if error > 1e-6:
            raise ArithmeticError("walk norm drift")
        return p, {"steps": steps, "residual": error}


@dataclass(frozen=True)
class BlochTapSelector(MajoritySelector):
    """Damped TAP approximation, not an exact ground-state solver."""

    beta: float = 1.0
    strength: float = 1.0
    damping: float = 0.5
    limit: int = 128

    def weights(self, rows):
        if not 0 < self.beta <= 4 or not 0 < self.damping <= 1 or self.limit < 1:
            raise ValueError("invalid TAP settings")
        j = graph(rows, self.strength)
        b = self.beta
        m = [tanh(b * r.quality) for r in rows]
        step, residual = 0, float("inf")
        for step in range(1, self.limit + 1):
            targets = []
            for r, row, x in zip(rows, j, m):
                field = fsum(
                    y * z - b * x * y * y * (1 - z * z) for y, z in zip(row, m)
                )
                targets.append(tanh(b * (r.quality + field)))
            residual = max(abs(t - x) for t, x in zip(targets, m))
            m = [x + self.damping * (t - x) for t, x in zip(targets, m)]
            if residual < 1e-8:
                break
        return [exp(x) for x in m], {
            "steps": step,
            "residual": residual,
            "converged": residual < 1e-8,
        }
