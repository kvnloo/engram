"""Deterministic selectors for ordered samples and validated probe outputs."""
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite


def weighted_vote(samples: Iterable[tuple[int | None, bool]]) -> int | None:
    """Count a clean answer twice. Earliest vote wins ties; None abstains."""
    counts: Counter[int] = Counter()
    for answer, clean in samples:
        if answer is not None:
            counts[answer] += 2 if clean else 1
    return counts.most_common(1)[0][0] if counts else None


@dataclass(frozen=True)
class Survivor:
    index: int
    outputs: tuple[str, ...]
    seconds: float
    clean: bool


def consensus(survivors: Iterable[Survivor]) -> int | None:
    """Require comparable, complete signatures from the same ordered probes."""
    rows = list(survivors)
    if not rows:
        return None
    width = len(rows[0].outputs)
    if not width or any(len(r.outputs) != width for r in rows):
        raise ValueError('incomplete signatures')
    if len({r.index for r in rows}) != len(rows):
        raise ValueError('duplicate sample')
    if any(not isfinite(r.seconds) or r.seconds < 0 for r in rows):
        raise ValueError('invalid duration')
    mass = Counter(r.outputs for r in rows)
    return min(rows, key=lambda r: (-mass[r.outputs], r.seconds, not r.clean, r.index)).index
