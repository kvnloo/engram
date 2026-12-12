import unittest

from engram.retirement import Candidate, RetirementContext, RetireStage, ScopedExactCache, ScopeRefused, resolve_retirement
from engram.trace_sink import MemoryTraceSink, parse_bundle
from engram.types import TraceStage
from engram.z0_contract import PartitionKey, RetirementRequest

SHA = "d" * 64
PA = PartitionKey("math", "a" * 64, "private")
PB = PartitionKey("math", "b" * 64, "private")
PA_PUB = PartitionKey("math", "a" * 64, "public")


def rq(part=PA, **kw):
    base = dict(request_id="r1", partition=part, prompt_sha256=SHA, attempt_id="a1", retry_chain_id="chain1", baseline_frontier_tokens=100)
    base.update(kw)
    return RetirementRequest(**base)


def ctx(part=PA, cand=True, ok=True, frontier=True, cache=None, tag=None):
    return RetirementContext(
        part, cache or ScopedExactCache(),
        local_decode=(lambda r: Candidate("x", tag or r.partition, local_tokens=7)) if cand else None,
        verify=lambda r, c: ok,
        frontier=(lambda r: Candidate("f", r.partition, frontier_tokens=60)) if frontier else None)


class CascadeTests(unittest.TestCase):
    def stages(self, d):
        return [r.stage for r in d.receipts]

    def test_order_and_retire_at_verify(self):
        d = resolve_retirement(rq(), ctx())
        self.assertEqual(self.stages(d), ["L1_C_LOCAL_DEC", "L1_D_LOCAL_VERIFY"])
        self.assertEqual((d.answer, d.retired_frontier_tokens, d.frontier_tokens_spent, d.net_frontier_tokens), ("x", 100, 0, 100))

    def test_second_call_hits_exact_and_credits_once(self):
        c = ctx()
        resolve_retirement(rq(), c)
        d = resolve_retirement(rq(attempt_id="a2"), c)
        self.assertEqual(self.stages(d), ["L1_A_DETERMINISTIC"])
        self.assertEqual(d.retired_frontier_tokens, 100)

    def test_verify_fail_falls_back_and_nets_negative(self):
        d = resolve_retirement(rq(), ctx(ok=False))
        self.assertEqual(self.stages(d), ["L1_C_LOCAL_DEC", "L1_D_LOCAL_VERIFY", "L1_B_FRONTIER_FALLBACK"])
        self.assertEqual((d.retired_frontier_tokens, d.frontier_tokens_spent, d.net_frontier_tokens), (0, 60, -60))
        self.assertEqual(d.answer, "f")

    def test_unverified_answer_is_never_cached(self):
        c = ctx(ok=False)
        resolve_retirement(rq(), c)
        self.assertEqual(len(c.exact_cache), 0)

    def test_retry_chain_attribution(self):
        d = resolve_retirement(rq(parent_attempt_id="prev"), ctx(ok=False))
        ids = [r.attempt_id for r in d.receipts]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual([r.parent_attempt_id for r in d.receipts], ["prev"] + ids[:-1])
        self.assertEqual({r.retry_chain_id for r in d.receipts}, {"chain1"})
        self.assertEqual(d.receipts, resolve_retirement(rq(parent_attempt_id="prev"), ctx(ok=False)).receipts)  # deterministic

    def test_side_effectful_never_replayed_or_retired(self):
        c = ctx()
        resolve_retirement(rq(), c)  # populate cache
        d = resolve_retirement(rq(side_effectful=True, attempt_id="a9"), c)
        self.assertEqual(self.stages(d), ["L1_B_FRONTIER_FALLBACK"])
        self.assertEqual(d.retired_frontier_tokens, 0)

    def test_missing_stages_skipped_and_no_frontier_refuses(self):
        d = resolve_retirement(rq(), ctx(cand=False))
        self.assertEqual(self.stages(d), ["L1_B_FRONTIER_FALLBACK"])
        d = resolve_retirement(rq(), ctx(cand=False, frontier=False))
        self.assertEqual(d.final.outcome, "refused")
        self.assertIsNone(d.answer)


class ScopeTests(unittest.TestCase):
    def test_zero_cross_policy_and_privacy_reuse(self):
        shared = ScopedExactCache()
        resolve_retirement(rq(PA), ctx(PA, cache=shared))
        for other in (PB, PA_PUB):
            d = resolve_retirement(rq(other, attempt_id="b1"), ctx(other, cache=shared, cand=False, frontier=False))
            self.assertNotIn("L1_A_DETERMINISTIC", [r.stage for r in d.receipts])
            self.assertEqual(d.final.outcome, "refused")
            self.assertEqual(d.retired_frontier_tokens, 0)
        self.assertEqual(shared.hits, 0)

    def test_mismatched_request_fails_closed_before_any_stage(self):
        ran = []
        c = RetirementContext(PA, local_decode=lambda r: ran.append(1), frontier=lambda r: ran.append(2))
        with self.assertRaises(ScopeRefused):
            resolve_retirement(rq(PB), c)
        with self.assertRaises(ScopeRefused):
            resolve_retirement(rq(PA_PUB), c)
        self.assertEqual(ran, [])

    def test_cross_scope_candidate_is_discarded(self):
        d = resolve_retirement(rq(), ctx(tag=PB))
        self.assertEqual(d.retired_frontier_tokens, 0)
        self.assertEqual(d.answer, "f")
        self.assertIn("cross_scope_candidate_discarded", d.receipts[0].reason)


class TraceTests(unittest.TestCase):
    def test_one_chained_event_per_stage_committing_to_receipt(self):
        sink = MemoryTraceSink()
        w = sink.open("t1", "a" * 64, "treatment", "b" * 64)
        d = resolve_retirement(rq(), ctx(ok=False), w)
        w.finalize()
        b = parse_bundle(sink.text("t1"))
        self.assertEqual([e.stage for e in b.events], [TraceStage.LOCAL_BATCH, TraceStage.VERIFIER, TraceStage.FRONTIER_FALLBACK])
        self.assertEqual({e.retry_chain_id for e in b.events}, {"chain1"})
        self.assertEqual([e.payload_sha256 for e in b.events], [r.sha256() for r in d.receipts])
        self.assertEqual(b.events[1].verdict, "fail")
        self.assertEqual(b.events[2].frontier_tokens_out, 60)
        self.assertEqual(RetireStage.L1_B.value, d.final.stage)
