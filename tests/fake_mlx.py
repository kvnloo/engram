"""Deterministic CPU stand-in for the compiled Dec: next token = f(context, cartridge composition)."""
from __future__ import annotations

import copy
import hashlib

VOCAB = 97


class FakeMLXRuntime:
    def __init__(self, lease=None):
        self.ctx: list[int] = []
        self.salt = b""
        self.calls = {"start": 0, "step": 0, "restore": 0}
        self.lease = lease

    def bind(self, cartridge_set, epoch):
        self.salt = repr((tuple(cartridge_set), epoch)).encode()  # order-sensitive, like real composition

    def _next(self) -> int:
        h = hashlib.sha256(self.salt + repr(self.ctx).encode()).digest()
        return h[0] % VOCAB

    def start(self, ids):
        self.calls["start"] += 1
        self.ctx = list(ids)
        return self._next()

    def step(self, tok):
        self.calls["step"] += 1
        self.ctx.append(int(tok))
        return self._next()

    def snapshot(self):
        return copy.deepcopy(self.ctx)

    def restore(self, payload):
        self.calls["restore"] += 1
        self.ctx = copy.deepcopy(payload)


def reference_greedy(ids, n, cartridge_set=(), epoch=0, eos=None):
    rt = FakeMLXRuntime()
    rt.bind(tuple(cartridge_set), epoch)
    tok, out = rt.start(ids), []
    while True:
        if eos is not None and tok == eos:
            return out
        out.append(tok)
        if len(out) >= n:
            return out
        tok = rt.step(tok)
