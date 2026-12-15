"""Lazy optional policy archive. Calibration entries are not promotions."""

import hashlib
import json

from ..octave_bridge import _octave


def archive(edges):
    o = _octave()
    return o.MapElitesArchive(
        [o.Axis.categorical("family"), o.Axis.numeric("tokens", edges)]
    )


def record(pool, policy, correct, total, tokens):
    if not 0 <= correct <= total or total <= 0 or not 0 <= tokens < float("inf"):
        raise ValueError("invalid measurement")
    key = hashlib.sha256(
        json.dumps(policy, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    # Compare on the same panel. Token tie-break cannot outweigh a correct item.
    return pool.insert(
        key,
        correct + 0.5 / (1 + tokens),
        {"family": policy["family"], "tokens": tokens},
        meta={"policy": policy, "accuracy": correct / total, "tokens": tokens},
    )


def certify(engine, source, panel, plan):
    if not isinstance(engine, _octave().OctaveEngine):
        raise TypeError("expected OctaveEngine")
    return engine.certify(source, panel, plan)
