import unittest

from engram.govern.consensus import Survivor, consensus, weighted_vote


class ConsensusTests(unittest.TestCase):
    def test_vote(self):
        self.assertIsNone(weighted_vote([(None, True)]))
        self.assertEqual(weighted_vote([(0, False), (7, True)]), 7)
        self.assertEqual(weighted_vote([(0, False), (7, True), (0, False)]), 0)

    def test_mass_before_time_then_clean_then_index(self):
        rows = [Survivor(0, ('x', 'y'), 0.1, True), Survivor(1, ('x', 'z'), 1, False),
                Survivor(3, ('x', 'z'), 2, True)]
        self.assertEqual(consensus(rows), 1)
        rows.append(Survivor(4, ('x', 'z'), 1, True))
        self.assertEqual(consensus(rows), 4)
        rows.append(Survivor(2, ('x', 'z'), 1, True))
        self.assertEqual(consensus(reversed(rows)), 2)

    def test_bad_evidence(self):
        self.assertIsNone(consensus([]))
        a = Survivor(1, ('x',), 1, False)
        for b in (a, Survivor(2, (), 1, True), Survivor(2, ('x',), float('nan'), True)):
            with self.assertRaises(ValueError):
                consensus([a, b])
