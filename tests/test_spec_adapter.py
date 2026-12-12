import unittest

from engram.mlx.spec_adapter import KILL_LIST, SpecAdapter, SpecPolicy
from tests.fake_mlx import FakeMLXRuntime, reference_greedy

IDS = [3, 1, 4, 1, 5, 9, 2, 6]
N = 16


def rt():
    r = FakeMLXRuntime()
    r.bind((), 0)
    return r


REF = reference_greedy(IDS, N)


def oracle(ctx, k):
    o = len(ctx) - len(IDS)  # draft continues AFTER the pending token at index o
    return reference_greedy(IDS, o + 1 + k)[o + 1:]


def bad(ctx, k):
    return [-7] * k


class SpecTests(unittest.TestCase):
    def test_default_policy_is_off_for_everyone(self):
        r = SpecAdapter().decode(rt(), IDS, N, "math", oracle)
        self.assertEqual((r.mode, r.tokens), ("plain", REF))
        self.assertEqual(SpecPolicy().enabled_cohorts, frozenset())

    def test_off_for_code_even_if_explicitly_enabled(self):
        self.assertIn("code", KILL_LIST)
        pol = SpecPolicy(enabled_cohorts=frozenset({"code", "math"}))
        self.assertFalse(pol.allows("code"))
        self.assertNotIn("code", SpecPolicy.recommended().enabled_cohorts)
        r = SpecAdapter(pol).decode(rt(), IDS, N, "code", oracle)
        self.assertEqual((r.mode, r.drafted, r.tokens), ("plain", 0, REF))
        self.assertIn("spec_off:kill_list", r.notes)

    def test_enabled_cohort_matches_greedy_exactly(self):
        r = SpecAdapter(SpecPolicy.recommended()).decode(rt(), IDS, N, "math", oracle)
        self.assertEqual((r.mode, r.tokens, r.rollbacks), ("spec", REF, 0))
        self.assertEqual(r.accepted, r.drafted)

    def test_bad_drafter_reverts_but_output_stays_exact(self):
        r = SpecAdapter(SpecPolicy.recommended()).decode(rt(), IDS, N, "json", bad)
        self.assertEqual(r.tokens, REF)
        self.assertEqual((r.mode, r.reverted, r.reverted_reason), ("plain", True, "low_acceptance"))
        self.assertGreater(r.rollbacks, 0)

    def test_failed_parity_probe_reverts(self):
        r = SpecAdapter(SpecPolicy.recommended()).decode(rt(), IDS, N, "math", oracle, parity_probe=lambda out: False)
        self.assertEqual((r.tokens, r.reverted_reason), (REF, "parity_probe_failed"))

    def test_no_drafter_is_plain(self):
        self.assertEqual(SpecAdapter(SpecPolicy.recommended()).decode(rt(), IDS, N, "math", None).tokens, REF)
