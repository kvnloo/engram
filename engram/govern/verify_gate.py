"""Deterministic public-example verifier (stdlib only, zero hidden-test access).

FIREWALL: every function operates solely on PROMPT TEXT (never paths or hidden refs). Public examples are parsed
only from the prompt's own statement. Candidates run in an isolated subprocess (2s timeout, sandboxed).
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Optional

from .isolated import run as _run

EXC_NAMES = (
    "EOFError",
    "IndexError",
    "NameError",
    "TypeError",
    "RecursionError",
    "SyntaxError",
    "KeyError",
    "ValueError",
    "AttributeError",
    "ZeroDivisionError",
    "MemoryError",
    "ImportError",
    "ModuleNotFoundError",
)
CARD_MAX_LINES = 12
TIMEOUT_S = 2.0


@dataclass
class Example:
    idx: int
    input_text: str
    expected_text: str
    args: Optional[list] = None
    expected: Any = None


@dataclass
class ProblemSpec:
    kind: str  # functional | stdin
    func_name: Optional[str] = None
    arg_names: list = field(default_factory=list)
    examples: list = field(default_factory=list)
    statement: str = ""
    n_candidates_found: int = 0

    @property
    def parse_ok(self) -> bool:
        return len(self.examples) > 0


def _question(prompt: str) -> str:
    m = re.search(r"### Question:\s*\n(.*?)(?:\n### Format:|\Z)", prompt, re.S)
    return (m.group(1) if m else prompt).strip()


def _starter(prompt: str) -> Optional[str]:
    m = re.search(r"### Format:.*?```python\n(.*?)```", prompt, re.S)
    if m and "class Solution" in m.group(1):
        return m.group(1)
    return None


def parse_starter(starter: str) -> tuple[Optional[str], list]:
    src = starter.rstrip() + "\n        pass\n"
    try:
        tree = ast.parse("from typing import *\n" + src)
    except SyntaxError:
        m = re.search(r"def\s+(\w+)\s*\(self,?\s*(.*?)\)\s*(?:->|:)", starter, re.S)
        if not m:
            return None, []
        names = [a.split(":")[0].strip() for a in re.split(r",(?![^\[]*\])", m.group(2)) if a.strip()]
        return m.group(1), names
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("_"):
                    return fn.name, [a.arg for a in fn.args.args if a.arg != "self"]
    return None, []


def _lit(s: str) -> Any:
    s = s.strip().rstrip(",").strip()
    try:
        return ast.literal_eval(s)
    except Exception:
        pass
    try:
        return json.loads(s)
    except Exception:
        pass
    t = re.sub(r"\btrue\b", "True", s)
    t = re.sub(r"\bfalse\b", "False", t)
    t = re.sub(r"\bnull\b", "None", t)
    return ast.literal_eval(t)


def _split_named_args(text: str, names: list) -> Optional[list]:
    vals, cursor, starts = [], 0, []
    for nm in names:
        m = re.compile(rf"(?:^|[\s,]){re.escape(nm)}\s*=\s*").search(text, cursor)
        if not m:
            return None
        starts.append((m.start(), m.end()))
        cursor = m.end()
    for i, (_s, e) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        vals.append(text[e:nxt])
    try:
        return [_lit(v) for v in vals]
    except Exception:
        return None


_LC_EX = re.compile(r"Input:\s*(.*?)\n?\s*Output:\s*(.*?)\s*(?=\n\s*\n|\nExplanation|\nExample|\nConstraints|\Z)", re.S)


def _functional_examples(q: str, _func: str, names: list) -> tuple[list, int]:
    exs, found = [], 0
    for m in _LC_EX.finditer(q):
        found += 1
        inp, out = m.group(1).strip(), m.group(2).strip()
        args = _split_named_args(inp, names)
        if args is None:
            continue
        try:
            want = _lit(out.split("\n")[0] if "\n" not in out.strip("\n") else out)
        except Exception:
            try:
                want = _lit(out)
            except Exception:
                continue
        exs.append(Example(len(exs), inp, out, args, want))
    return exs, found


_SAMPLE_IN = re.compile(r"Sample Input\s*(\d+)\s*\n(.*?)(?=\n\s*Sample Output\s*\1\b)", re.S)


def _stdin_examples(q: str) -> tuple[list, int]:
    exs, found = [], 0
    ins = {m.group(1): m.group(2) for m in _SAMPLE_IN.finditer(q)}
    outs: dict[str, str] = {}
    for m in re.finditer(r"Sample Output\s*(\d+)\s*\n(.*?)(?=\n[ \t]*\n(?![ \t]*\n)|\nSample Input|\Z)", q, re.S):
        outs.setdefault(m.group(1), m.group(2))
    found = len(ins)
    if not ins:
        for m in re.finditer(r"\bInput:?[ \t]*\n(.*?)\n[ \t]*Output:?[ \t]*\n(.*?)(?=\n[ \t]*\n|\Z)", q, re.S):
            found += 1
            exs.append(Example(len(exs), m.group(1).strip("\n") + "\n", m.group(2).strip()))
        return exs, found
    for k in sorted(ins, key=int):
        if k in outs:
            i = ins[k].strip("\n")
            o = outs[k].strip("\n")
            if o.strip():
                exs.append(Example(len(exs), i + "\n", o))
    return exs, found


def extract_public_examples(prompt: str) -> ProblemSpec:
    q = _question(prompt)
    starter = _starter(prompt)
    if starter:
        func, names = parse_starter(starter)
        if func:
            exs, found = _functional_examples(q, func, names)
            return ProblemSpec("functional", func, names, exs, q, found)
    exs, found = _stdin_examples(q)
    return ProblemSpec("stdin", None, [], exs, q, found)


_FUNC_RUNNER = r'''
import json, sys, traceback
d = json.loads(sys.stdin.read())
res = {"status": "PASS"}
src = d["code"]
g = {"__name__": "__sol__"}
def _where(tb):
    line = None
    for fr in traceback.extract_tb(tb):
        if fr.filename == "<sol>":
            line = fr.lineno
    return line
try:
    exec(compile(src, "<sol>", "exec"), g)
    inst = g["Solution"]() if "Solution" in g else None
    fn = getattr(inst, d["func"]) if inst is not None else g[d["func"]]
    got = fn(*d["args"])
    def canon(x):
        return [canon(i) for i in x] if isinstance(x, (list, tuple)) else x
    want = d["want"]
    if canon(got) != canon(want):
        res = {"status": "FAIL", "got": repr(got)[:300]}
except BaseException as e:
    res = {"status": "EXC", "exc": type(e).__name__, "msg": str(e)[:200], "line": _where(e.__traceback__)}
sys.stdout.flush()
print("\n@@GOV@@" + json.dumps(res))
'''


@dataclass
class ExResult:
    idx: int
    status: str  # PASS | FAIL | EXC | TLE
    exc: str = ""
    msg: str = ""
    line: Optional[int] = None
    line_src: str = ""
    got: str = ""
    expected: str = ""
    input_preview: str = ""


def _norm_out(s: str) -> list[str]:
    return [" ".join(l.split()) for l in s.strip().splitlines()]


def outputs_equal(got: str, want: str) -> bool:
    a, b = _norm_out(got), _norm_out(want)
    if a == b:
        return True
    ta, tb = " ".join(a).split(), " ".join(b).split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
            if not (math.isfinite(fx) and math.isfinite(fy)) or abs(fx - fy) > 1e-6 * max(1.0, abs(fy)):
                return False
        except ValueError:
            return False
    return True


def _src_line(code: str, line: Optional[int]) -> str:
    if not line:
        return ""
    ls = code.split("\n")
    return ls[line - 1].strip()[:120] if 0 < line <= len(ls) else ""


def _syntax(code: str) -> tuple[bool, str]:
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as e:
        return False, f"{e.msg} (line {e.lineno})"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def run_example(code: str, spec: ProblemSpec, ex: Example, timeout: float = TIMEOUT_S) -> ExResult:
    r = ExResult(ex.idx, "PASS", expected=ex.expected_text[:200], input_preview=ex.input_text[:200])
    ok, err = _syntax(code)
    if not ok:
        r.status, r.exc, r.msg = "EXC", "SyntaxError", err
        m = re.search(r"line (\d+)", err)
        r.line = int(m.group(1)) if m else None
        r.line_src = _src_line(code, r.line)
        return r
    cwd = tempfile.mkdtemp(prefix="engram_gov_")
    try:
        if spec.kind == "functional":
            payload = json.dumps({"code": code, "func": spec.func_name, "args": ex.args, "want": ex.expected})
            rc, so, se, to = _run([sys.executable, "-I", "-c", _FUNC_RUNNER], payload, timeout, cwd)
            if to:
                r.status = "TLE"
                return r
            m = re.search(r"@@GOV@@(\{.*\})\s*$", so)
            if not m:
                r.status, r.exc, r.msg = "EXC", "CrashNoResult", (se.strip()[-200:] or f"rc={rc}")
                if "MemoryError" in se or rc < 0:
                    r.exc = "MemoryError"
                return r
            d = json.loads(m.group(1))
            r.status = d["status"]
            r.got = d.get("got", "")
            r.exc, r.msg, r.line = d.get("exc", ""), d.get("msg", ""), d.get("line")
            r.line_src = _src_line(code, r.line)
            return r
        path = os.path.join(cwd, "_sol.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        rc, so, se, to = _run([sys.executable, "-I", path], ex.input_text, timeout, cwd)
        if to:
            r.status = "TLE"
            return r
        if rc != 0:
            r.status = "EXC"
            tail = se.strip().splitlines()
            last = tail[-1] if tail else f"rc={rc}"
            mm = re.match(r"([A-Za-z_.]*(?:Error|Exception|Exit|Interrupt))\b:?\s*(.*)", last)
            r.exc = mm.group(1).split(".")[-1] if mm else "RuntimeError"
            r.msg = (mm.group(2) if mm else last)[:200]
            lines = re.findall(r'File "[^"]*_sol\.py", line (\d+)', se)
            r.line = int(lines[-1]) if lines else None
            r.line_src = _src_line(code, r.line)
            return r
        if not outputs_equal(so, ex.expected_text):
            r.status, r.got = "FAIL", so.strip()[:300]
        return r
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


def structure_ok(code: str, spec: ProblemSpec) -> bool:
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    if spec.kind == "functional":
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and n.name == "Solution":
                if any(isinstance(f, ast.FunctionDef) and f.name == spec.func_name for f in n.body):
                    return True
        return any(isinstance(n, ast.FunctionDef) and n.name == spec.func_name for n in tree.body)
    return bool(re.search(r"\binput\s*\(|sys\.stdin|\bstdin\b|open\s*\(\s*0", code))


@dataclass
class Verdict:
    n_examples: int
    n_pass: int
    n_runtime_error: int
    structure_ok: bool
    syntax_ok: bool
    results: list

    @property
    def all_pass(self) -> bool:
        return self.n_examples > 0 and self.n_pass == self.n_examples

    def key(self) -> tuple:
        """Monotone ranking key: public pass count, zero-runtime-error floor, structure, syntax."""
        return (self.n_pass, -self.n_runtime_error, int(self.structure_ok), int(self.syntax_ok))


def verify_code(code: str, spec: ProblemSpec, timeout: float = TIMEOUT_S, max_examples: int = 6) -> Verdict:
    sx, _ = _syntax(code)
    if sx:
        res = [run_example(code, spec, ex, timeout) for ex in spec.examples[:max_examples]]
    else:
        res = [run_example(code, spec, ex, timeout) for ex in spec.examples[:1]]
    n_pass = sum(r.status == "PASS" for r in res)
    n_rte = sum(r.status in ("EXC", "TLE") for r in res) + (0 if sx or res else 1)
    if not sx and not res:
        n_rte = 1
    return Verdict(len(res), n_pass, n_rte, structure_ok(code, spec), sx, res)


def format_card(v: Verdict, spec: ProblemSpec, classify=None) -> str:
    """<=12-line deterministic error/diff card for bounded repair prompts."""
    lines = [f"Public examples: {v.n_pass}/{v.n_examples} pass."]
    if not v.syntax_ok and not v.results:
        lines.append("SyntaxError: code does not parse.")
    shown = 0
    for r in v.results:
        if r.status == "PASS" or shown >= 2:
            continue
        shown += 1
        head = f"Example {r.idx + 1}: {r.status}"
        if r.status == "EXC":
            head += f" {r.exc}: {r.msg}"[:140]
            if r.line:
                head += f" @line {r.line}" + (f" `{r.line_src}`" if r.line_src else "")
        elif r.status == "TLE":
            head += " (>2s)"
        lines.append(head)
        lines.append("  input: " + r.input_preview.strip().replace("\n", " | ")[:120])
        lines.append("  expected: " + r.expected.strip().replace("\n", " | ")[:100])
        if r.status == "FAIL":
            lines.append("  got: " + (r.got or "").strip().replace("\n", " | ")[:100])
    if classify:
        hint = classify(v, spec)
        if hint:
            lines.append("Hint: " + hint)
    if not v.structure_ok:
        lines.append(
            "Structure: "
            + (
                f"must define class Solution with method {spec.func_name}"
                if spec.kind == "functional"
                else "must read stdin and print the answer (no class Solution)"
            )
        )
    lines = [" ".join(line.splitlines())[:200] for line in lines]
    return "\n".join(lines[:CARD_MAX_LINES])
