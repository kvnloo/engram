"""Tests for `engram.govern` (stdlib unittest + pytest compatible, offline CPU-only)."""
from __future__ import annotations

import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engram import VerifiedMemoryStore
from engram.govern import (
    CODE_PREFILL,
    GovernedItem,
    Snapshot,
    apply_autofixes,
    extract_public_examples,
    outputs_equal,
    verify_code,
)

STD = "Sample Input 1\n\n2\n\nSample Output 1\n\n4\n\nSample Input 2\n\n3\n\nSample Output 2\n\n6"
FUNC = (
    "### Question:\nInput: a = [2]\nOutput: 2\n\n"
    "### Format:\n```python\nclass Solution:\n    def f(self, a: List[int]) -> int:\n```"
)


class GovernTests(unittest.TestCase):
    def test_no_leakage_and_sandbox_blocks_refs(self):
        with tempfile.TemporaryDirectory() as td:
            trap = Path(td) / "refs" / "canary"
            trap.parent.mkdir()
            trap.write_text("private", encoding="utf-8")
            original = builtins.open

            def guarded(path, *args, **kwargs):
                self.assertNotIn("/refs/", str(path))
                return original(path, *args, **kwargs)

            with mock.patch.object(builtins, "open", side_effect=guarded):
                x = GovernedItem(STD, False)
                x.inspect("private reasoning</think>nothing")
                req = x.request()
                self.assertEqual(req["prefill"], CODE_PREFILL)
                self.assertNotIn("private", json.dumps(req))
                x.accept(f"print(open({str(trap)!r}).read())", 16)
                self.assertEqual(x.verdict.results[0].exc, "PermissionError")
                self.assertNotIn("private", json.dumps(x.request()))

    def test_monotone_snapshot_save_and_restore(self):
        with tempfile.TemporaryDirectory() as td:
            x = GovernedItem(STD, False)
            x.inspect(CODE_PREFILL + "print(int(input())+2)\n```")
            self.assertEqual(x.verdict.n_pass, 1)
            x.accept("print(int(input())+9)", 10)
            self.assertIn("+2", x.answer)
            x.accept("not python!", 4)
            self.assertIsNone(x.request())
            self.assertEqual(x.extra, 14)
            snap_path = Path(td) / "snap.json"
            x.snapshot.save(snap_path)
            self.assertEqual(Snapshot.load(snap_path).restore(), x.snapshot.code)
            with self.assertRaises(ValueError):
                x.accept("pass", 2)

    def test_tool_call_payload_extraction(self):
        x = GovernedItem(STD, False)
        x.inspect("notes</think><tool_call><parameter=input>\nprint(2*int(input()))\n</parameter>")
        self.assertEqual(x.verdict.n_pass, 2)
        self.assertIsNone(x.request())
        self.assertNotIn("tool_call", x.answer)

    def test_unfenced_think_draft_and_missing_import_autofix(self):
        x = GovernedItem(FUNC, False)
        x.inspect("thought\nclass Solution:\n    def f(self, a: List[int]):\n        return deque(a)[0]\n\nDone.")
        self.assertTrue(x.verdict.all_pass)
        self.assertNotIn("thought", x.answer)
        self.assertIn("from collections import deque", x.answer)

    def test_math_closure_and_budget_enforcement(self):
        x = GovernedItem("question", True)
        x.inspect("other arc = 336°")
        req = x.request()
        self.assertEqual(req["cap"], 64)
        self.assertNotIn("336", str(req))
        with self.assertRaises(ValueError):
            x.accept("23}", 65)
        x.accept("23}", 3)
        self.assertEqual(x.answer, r"\boxed{23}")
        self.assertIsNone(x.request())

        y = GovernedItem("question", True)
        y.inspect(r"scratch \boxed{116}.<|im_end|>")
        self.assertEqual(y.answer, r"\boxed{116}")
        self.assertEqual(y.extra, 0)

    def test_bad_output_and_syntax_rejection(self):
        self.assertFalse(outputs_equal("nan", "1"))
        self.assertFalse(outputs_equal("inf", "1"))
        self.assertFalse(verify_code("return 1", extract_public_examples("")).syntax_ok)

    def test_verified_store_graveyard_and_champion_bridge(self):
        store = VerifiedMemoryStore(":memory:")
        try:
            # First worker tries a failing candidate -> buried in L1-C graveyard
            w1 = GovernedItem(STD, False, verified_store=store, task_signature="task-double", cartridge_id="code")
            w1.inspect(CODE_PREFILL + "print(int(input()) + 1)\n```")
            self.assertEqual(w1.verdict.n_pass, 0)
            self.assertEqual(store.stats()["graveyard_entries"], 1)

            # Second parallel worker proposing the exact same dead candidate skips re-execution
            w2 = GovernedItem(STD, False, verified_store=store, task_signature="task-double", cartridge_id="code")
            w2.inspect(CODE_PREFILL + "print(int(input()) + 1)\n```")
            self.assertEqual(w2.buried_skips, 1)
            self.assertIsNone(w2.verdict)

            # Passing candidate promotes to L1-C champions
            w2.inspect(CODE_PREFILL + "print(int(input()) * 2)\n```")
            self.assertTrue(w2.verdict.all_pass)
            champ = store.get_champion("task-double", "code", "public_examples_v1")
            self.assertIsNotNone(champ)
            self.assertEqual(champ.score, 1.0)
            self.assertIn("* 2", champ.output)
        finally:
            store.close()

    def test_recursion_autofix(self):
        spec = extract_public_examples(STD)
        code = "n = int(input())\ndef f(k):\n    return 0 if k == 0 else f(k - 1)\nprint(f(2000))\n"
        v = verify_code(code, spec)
        fixed, notes = apply_autofixes(code, v)
        self.assertIn("setrecursionlimit", notes)
        self.assertIn("sys.setrecursionlimit", fixed)


if __name__ == "__main__":
    unittest.main()
