"""Speculative decoding with exact-greedy parity. Pure stdlib; the runtime is injected.

Policy (Astra Kill List): OFF by default and ALWAYS off for `code`. A cohort decodes speculatively only when the
policy explicitly lists it (`SpecPolicy.recommended()` = math, json). Output is always the target's greedy tokens:
a draft is verified token by token, the first mismatch restores the snapshot and re-feeds the accepted prefix plus
the target's correction. Spec reverts to plain decoding, cleanly, on low rolling acceptance or a failed parity probe.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

KILL_LIST = frozenset({"code"})


@dataclass(frozen=True)
class SpecPolicy:
    enabled_cohorts: frozenset = frozenset()  # default: spec off everywhere
    min_speedup: float = 1.10  # revert below this expected speedup
    window: int = 4  # rounds of rolling acceptance before the speedup check applies
    compact_state: bool = False  # hold ONE compact state slot (fold the accepted prefix) instead of 1 + draft_len

    def allows(self, cohort: str) -> bool:
        return cohort in self.enabled_cohorts and cohort not in KILL_LIST

    @classmethod
    def recommended(cls) -> "SpecPolicy":
        return cls(enabled_cohorts=frozenset({"math", "json"}))


@dataclass
class SpecResult:
    tokens: list
    mode: str  # spec | plain
    drafted: int = 0
    accepted: int = 0
    rollbacks: int = 0
    reverted: bool = False
    reverted_reason: str = ""
    parity_failures: int = 0  # probe failures seen mid-run; the plain re-decode after a revert is exact
    state_blocks_used: int = 0  # state slots a verifier holds: 1 compact, else 1 + draft_len (per-position checkpoints)
    compact_folds: int = 0  # rollbacks resolved by folding the accepted prefix into the single compact slot
    notes: list = field(default_factory=list)

    @property
    def expected_speedup(self) -> float:
        return 1.0


class SpecAdapter:
    def __init__(self, policy: SpecPolicy = SpecPolicy(), draft_len: int = 4):
        self.policy, self.draft_len = policy, draft_len

    def decode(self, rt: Any, ids: Sequence[int], max_new: int, cohort: str,
               drafter: Optional[Callable[[Sequence[int], int], Sequence[int]]] = None,
               parity_probe: Optional[Callable[[list], bool]] = None) -> SpecResult:
        """rt: start/step/snapshot/restore. drafter(context_tokens, k) proposes k tokens. Result == target greedy."""
        if not self.policy.allows(cohort) or drafter is None:
            why = "kill_list" if cohort in KILL_LIST else "not_enabled"
            return SpecResult(self._plain(rt, ids, max_new), "plain", notes=[f"spec_off:{why}"])
        compact = self.policy.compact_state
        res = SpecResult([], "spec", state_blocks_used=1 if compact else 1 + self.draft_len)
        nxt = rt.start(list(ids))  # invariant: rt consumed ids+out; nxt is the target's pending greedy token
        out: list = []
        rounds = 0
        while len(out) < max_new:
            k = max(0, min(self.draft_len, max_new - len(out) - 1))
            draft = list(drafter(list(ids) + out, k))[:k] if k else []
            snap = rt.snapshot()
            feed = [nxt] + draft
            preds = [rt.step(x) for x in feed]  # batched-verify emulation: preds[i] = greedy after feed[i]
            n = 0
            while n < len(draft) and draft[n] == preds[n]:
                n += 1
            if n < len(draft):  # over-consumed the rejected suffix: roll back and re-feed only the confirmed prefix
                res.rollbacks += 1
                if compact and hasattr(rt, "fold_accepted"):
                    rt.fold_accepted(snap, feed[: n + 1])  # restore + advance by the accepted prefix in one fused call
                    res.compact_folds += 1
                else:
                    rt.restore(snap)
                    for x in feed[: n + 1]:
                        rt.step(x)
            out.extend(feed[: n + 1])
            nxt = preds[n]
            res.drafted += len(draft)
            res.accepted += n
            rounds += 1
            if parity_probe is not None and not parity_probe(list(out)):
                res.parity_failures += 1
                res.reverted, res.reverted_reason = True, "parity_probe_failed"
                break
            if rounds >= self.policy.window and (rounds + res.accepted) / rounds < self.policy.min_speedup:
                res.reverted, res.reverted_reason = True, "low_acceptance"
                break
        if res.reverted:
            res.tokens, res.mode = self._plain(rt, ids, max_new), "plain"  # clean restart on the target alone
        else:
            res.tokens = out[:max_new]
        return res

    @staticmethod
    def _plain(rt: Any, ids: Sequence[int], max_new: int) -> list:
        tok, out = rt.start(list(ids)), []
        while True:
            out.append(tok)
            if len(out) >= max_new:
                return out
            tok = rt.step(tok)
