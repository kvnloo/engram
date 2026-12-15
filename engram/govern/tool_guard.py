"""Table-driven runtime failure classification + deterministic zero-token autofixes (stdlib only).

Generic and model-agnostic. Inputs: candidate code + a public-example Verdict. No file or hidden-test access.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Optional

TYPING_NAMES = (
    "List",
    "Optional",
    "Dict",
    "Set",
    "Tuple",
    "Deque",
    "DefaultDict",
    "Counter",
    "Union",
    "Iterable",
    "Any",
    "Sequence",
    "Callable",
)
IMPORT_FOR = {n: "from typing import *" for n in TYPING_NAMES if n not in ("Counter", "Deque", "DefaultDict")}
IMPORT_FOR.update(
    {
        "Deque": "from typing import *",
        "DefaultDict": "from typing import *",
        "defaultdict": "from collections import defaultdict",
        "deque": "from collections import deque",
        "Counter": "from collections import Counter",
        "OrderedDict": "from collections import OrderedDict",
        "heapq": "import heapq",
        "heappush": "from heapq import heappush",
        "heappop": "from heapq import heappop",
        "heapify": "from heapq import heapify",
        "bisect": "import bisect",
        "bisect_left": "from bisect import bisect_left",
        "bisect_right": "from bisect import bisect_right",
        "math": "import math",
        "sys": "import sys",
        "itertools": "import itertools",
        "functools": "import functools",
        "collections": "import collections",
        "re": "import re",
        "random": "import random",
        "lru_cache": "from functools import lru_cache",
        "cache": "from functools import cache",
        "reduce": "from functools import reduce",
        "accumulate": "from itertools import accumulate",
        "permutations": "from itertools import permutations",
        "combinations": "from itertools import combinations",
        "product": "from itertools import product",
        "gcd": "from math import gcd",
        "inf": "from math import inf",
        "comb": "from math import comb",
        "sqrt": "from math import sqrt",
        "ceil": "from math import ceil",
        "floor": "from math import floor",
        "log2": "from math import log2",
        "string": "import string",
    }
)


def _bound_names(tree: ast.AST) -> set[str]:
    b: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                b.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name == "*":
                    if n.module == "typing":
                        b.update(TYPING_NAMES)
                    elif n.module == "math":
                        b.update(("inf", "sqrt", "gcd", "ceil", "floor", "comb", "log2"))
                else:
                    b.add(a.asname or a.name)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            b.add(n.id)
        elif isinstance(n, ast.arg):
            b.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            b.add(n.name)
    return b


def missing_imports(code: str) -> list[str]:
    """Deterministic static pass: known stdlib/typing names used but never bound -> import lines to prepend."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    bound = _bound_names(tree)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    used |= {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    lines = []
    for name in sorted(used - bound):
        imp = IMPORT_FOR.get(name)
        if imp and imp not in lines:
            lines.append(imp)
    return lines


def fix_imports(code: str) -> tuple[str, list[str]]:
    add = missing_imports(code)
    if not add:
        return code, []
    body = code
    fut = re.findall(r"^from __future__ import .*$", body, re.M)
    for f in fut:
        body = body.replace(f, "", 1)
    return "\n".join(fut + add + [body.lstrip("\n")]), add


def fix_recursion(code: str) -> tuple[str, bool]:
    if "setrecursionlimit" in code:
        return code, False
    return "import sys\nsys.setrecursionlimit(1 << 20)\n" + code, True


@dataclass(frozen=True)
class Rule:
    name: str
    exc: tuple
    pattern: str
    hint: str
    fix: Optional[str] = None


RULES: tuple[Rule, ...] = (
    Rule("syntax_error", ("SyntaxError", "IndentationError", "TabError"), ".", "Fix the syntax; return one complete ```python block."),
    Rule("missing_import", ("NameError",), r"name '(\w+)' is not defined", "Add the missing import for the undefined name.", "imports"),
    Rule("name_error", ("NameError", "UnboundLocalError"), ".", "A variable is used before assignment or misspelled."),
    Rule("eof_input", ("EOFError",), ".", "input() ran past the provided input: read exactly the stated format (or use sys.stdin.read())."),
    Rule("index_error", ("IndexError",), ".", "Index out of range: check bounds / off-by-one and empty inputs."),
    Rule("recursion", ("RecursionError",), ".", "Recursion too deep: sys.setrecursionlimit or iterate.", "recursion"),
    Rule(
        "wrong_signature",
        ("TypeError",),
        r"positional argument|takes \d+|missing \d+ required|unexpected keyword",
        "Signature mismatch: keep the exact starter method signature.",
    ),
    Rule("type_error", ("TypeError",), ".", "Type mismatch (e.g. str vs int, None operand): convert types explicitly."),
    Rule("value_error", ("ValueError",), ".", "Parsing failed: match the exact input tokens (int()/split())."),
    Rule("key_error", ("KeyError",), ".", "Missing dict key: use .get / defaultdict."),
    Rule("attribute_error", ("AttributeError",), ".", "Attribute/method does not exist on this type."),
    Rule("zero_division", ("ZeroDivisionError",), ".", "Guard the zero divisor."),
    Rule("memory", ("MemoryError",), ".", "Too much memory: use a more compact structure."),
    Rule("import_error", ("ImportError", "ModuleNotFoundError"), ".", "Use only the standard library."),
    Rule("key_missing_func", ("KeyError", "CrashNoResult"), r"Solution|solve", "Entry point missing: define the required class/method or read stdin."),
)


@dataclass
class Diagnosis:
    cls: str
    hint: str
    fix: Optional[str] = None
    exc: str = ""


def _wa_class(r) -> str:
    try:
        g, w = float(str(r.got).strip().split()[0]), float(str(r.expected).strip().split()[0])
        if abs(g - w) == 1:
            return "wrong_answer_off_by_one"
    except Exception:
        pass
    return "wrong_answer"


def classify_result(r) -> Optional[Diagnosis]:
    """Classify a single `verify_gate.ExResult`."""
    if r.status == "PASS":
        return None
    if r.status == "TLE":
        return Diagnosis("tle", "Too slow (>2s): use a better algorithm / fast IO.", None, "TLE")
    if r.status == "FAIL":
        return Diagnosis(_wa_class(r), "Output differs: re-check the logic against the example.", None, "")
    for rule in RULES:
        if rule.name == "missing_import" and not any(f"'{n}'" in r.msg for n in IMPORT_FOR):
            continue
        if r.exc in rule.exc and (rule.pattern == "." or re.search(rule.pattern, r.msg or "", re.I | re.S)):
            return Diagnosis(rule.name, rule.hint, rule.fix, r.exc)
    return Diagnosis("runtime_other", "Unhandled runtime error.", None, r.exc)


def classify_verdict(v, _spec=None) -> str:
    """One-line hint for the repair card: first failing example's class."""
    for r in v.results:
        d = classify_result(r)
        if d:
            return d.hint
    return ""


def first_diagnosis(v) -> Optional[Diagnosis]:
    for r in v.results:
        d = classify_result(r)
        if d:
            return d
    return None


def apply_autofixes(code: str, v) -> tuple[str, list[str]]:
    """Deterministic zero-token repairs: static missing imports; recursion fix when RecursionError occurred.

    Caller must re-verify and keep the result only if the monotone key does not decrease.
    """
    notes = []
    code2, added = fix_imports(code)
    if added:
        notes.append("imports:" + ",".join(added))
    if any(r.exc == "RecursionError" for r in v.results):
        code2, ch = fix_recursion(code2)
        if ch:
            notes.append("setrecursionlimit")
    return code2, notes
