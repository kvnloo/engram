import ast
import pathlib
import sys
import unittest

from engram.octave_bridge import OctaveUnavailable
from engram.swarm import octave_adapter as adapter
from engram.swarm import selectors as s


class Selectors(unittest.TestCase):
    def setUp(self):
        self.rows = [s.Candidate(0, "a", False, 0.1), s.Candidate(1, "b", True, 0.6)]

    def test_vote(self):
        self.assertEqual(s.MajoritySelector().select(self.rows).winner, 0)
        self.assertEqual(s.WeightedEosSelector().select(self.rows).winner, 1)
        self.assertEqual(
            s.MajoritySelector().select([s.Candidate(0, ""), self.rows[1]]).winner, 1
        )

    def test_walk(self):
        for n in (2, 20, 64):
            rows = [s.Candidate(i, str(i % 3), quality=i / n) for i in range(n)]
            out = s.QuantumWalkSelector().select(rows)
            self.assertLess(out.residual, 1e-6)
            self.assertEqual(out, s.QuantumWalkSelector().select(reversed(rows)))
        self.assertNotAlmostEqual(
            s.QuantumWalkSelector(0).select(self.rows).margin,
            s.QuantumWalkSelector().select(self.rows).margin,
        )

    def test_tap(self):
        tap = s.BlochTapSelector()
        self.assertTrue(tap.select(self.rows).converged)
        self.assertFalse(s.BlochTapSelector(limit=1).select(self.rows).converged)
        self.assertEqual(
            tap.select([s.Candidate(i, str(i), quality=0.3) for i in range(2)]).margin,
            0,
        )
        a = s.graph(self.rows)
        self.assertEqual(a[0][1], a[1][0])
        self.assertLess(a[0][1], 0)

    def test_bad_input(self):
        for rows in ([], self.rows * 2, [s.Candidate(0, "a", quality=float("nan"))]):
            with self.assertRaises(ValueError):
                s.MajoritySelector().select(rows)

    def test_archive(self):
        try:
            pool = adapter.archive([10, 100])
        except OctaveUnavailable:
            self.skipTest("optional referee")
        for cost in (50, 30):
            adapter.record(pool, {"family": "walk", "cost": cost}, 3, 4, cost)
        self.assertEqual(pool.best()["meta"]["tokens"], 30)

    def test_swarm_hygiene(self):
        for path in pathlib.Path(s.__file__).parent.glob("*.py"):
            text = path.read_text()
            self.assertNotRegex(text, r"/(Users|home|Volumes)/|\.jsonl|\.safetensors")
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertIn(name.split(".")[0], sys.stdlib_module_names)
