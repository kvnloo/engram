import unittest

from engram.govern.closure import Closure, plan_closure


class ClosureTests(unittest.TestCase):
    def plan(self, **changes):
        args = dict(prompt=[1, 2], generated=[7, 8, 0], eos=0, close=9,
                    suffix=[9, 3, 4], finish_reason='stop', context_limit=39)
        return plan_closure(**{**args, **changes})

    def test_exact_continuation_at_limit(self):
        trace = [7, 8, 0]
        self.assertEqual(self.plan(generated=trace), Closure((1, 2, 7, 8, 9, 3, 4), 32))
        self.assertEqual(trace, [7, 8, 0])

    def test_abstain(self):
        for change in (dict(generated=[]), dict(generated=[7, 8]),
                       dict(generated=[7, 9, 0]), dict(generated=[0, 7, 0]),
                       dict(finish_reason='length'), dict(context_limit=38),
                       dict(suffix=[9, 9]), dict(suffix=[1, 2]), dict(suffix=[9, 0]),
                       dict(suffix=[]), dict(prompt=[]), dict(allowance=0)):
            with self.subTest(change=change):
                self.assertIsNone(self.plan(**change))
