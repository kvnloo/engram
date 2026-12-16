"""Repo-wide leak and pure-stdlib audit for `engram`."""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = "".join

PATTERNS = {
    "absolute home path": J(["/Us", "ers/", "|/ho", "me/[a-z]", "|/Vol", "umes/", "|/mn", "t/zer", "0models", "|~/work", "space", r"|~/\.her", "mes"]),
    "email address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "token or key": J(
        [
            r"gh[pousr]",
            r"_[A-Za-z0-9]{10,}|s",
            r"k-[A-Za-z0-9]{16,}|AK",
            r"IA[0-9A-Z]{12,}|xo",
            r"x[bap]-|",
            "-----BE",
            "GIN [A-Z ]*PRIV",
            "ATE",
        ]
    ),
    "private network": J([r"tail", r"scale|\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b|\.ts\.net"]),
    "private host": J([r"\b(bo", r"at|gro", r"ot)\b"]),
    "private harness ref": J([r"ple-", r"harness"]),
    "private repo ref": J([r"kvnloo/ho", r"me\b|z0-hill", r"climb\b"]),
}


def tracked_files():
    for p in ROOT.rglob("*"):
        parts = set(p.relative_to(ROOT).parts)
        if p.is_file() and not parts & {".git", "__pycache__", ".pytest_cache", "node_modules"} and p.suffix != ".pyc":
            yield p


class HygieneTests(unittest.TestCase):
    def test_no_private_or_local_leaks(self):
        compiled = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}
        hits = []
        for f in tracked_files():
            if f.name == "LICENSE":
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                for name, rx in compiled.items():
                    if rx.search(line):
                        hits.append(f"{f.relative_to(ROOT)}:{n}: {name}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_core_top_level_imports_are_stdlib_only(self):
        allowed = set(sys.stdlib_module_names) | {"engram"}
        bad = []
        for f in (ROOT / "engram").rglob("*.py"):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0]
                        if top not in allowed:
                            bad.append(f"{f.relative_to(ROOT)}: import {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in allowed:
                        bad.append(f"{f.relative_to(ROOT)}: from {node.module}")
        self.assertEqual(bad, [], "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
