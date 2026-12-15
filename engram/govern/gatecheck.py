"""Deliverable floor + monotone snapshot save/restore (generic, stdlib only).

INFERENCE-TIME MODULE: operates strictly on model text and prompt text. Never takes dataset paths or private refs.

Math: `check_math_deliverable(text)` -> `MathCheck(status in OK | RECOVERED | NEEDS_FORMAT_CLOSURE)`
Code: `extract_best_code_candidates(text)` -> `[Candidate]` (fenced + unfenced drafts in `<think>` and after `</think>`)
      `Snapshot`: monotone save/restore of the best-scoring deliverable so a later bad edit never overwrites it.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

THINK_CLOSE = "</think>"
THINK_OPEN = "<think>"
END_TOKENS = ("<|im_end|>", "<|endoftext|>")


# --------------------------------------------------------------------------- think split
def split_think(text: str) -> tuple[str, str, bool]:
    """Return `(think, answer, closed)`. `answer` is text after the last `</think>`; unclosed returns `('', False)`."""
    t = text or ""
    for e in END_TOKENS:
        t = t.replace(e, "")
    if THINK_CLOSE in t:
        i = t.rfind(THINK_CLOSE)
        return t[:i].replace(THINK_OPEN, "", 1), t[i + len(THINK_CLOSE):], True
    return t.replace(THINK_OPEN, "", 1), "", False


# --------------------------------------------------------------------------- math deliverable floor
def find_boxed(text: str) -> list[str]:
    """Contents of every balanced `\\boxed{...}` / `\\fbox{...}`, in order."""
    out, pos = [], 0
    while True:
        idxs = [i for i in (text.find("\\boxed{", pos), text.find("\\fbox{", pos)) if i >= 0]
        if not idxs:
            return out
        idx = min(idxs)
        start = text.index("{", idx)
        depth = 0
        end = None
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            return out
        out.append(text[start + 1:end])
        pos = end + 1


_PROSE_ANS = [
    re.compile(r"(?:final answer|the answer|answer)\s*(?:is|:|=)\s*\$?\\?\(?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\\?\)?\$?\s*[.\n]?", re.I),
    re.compile(r"\bso\s+(?:the\s+)?(?:answer|result)\s*(?:is|=)\s*(-?\d[\d,]*)", re.I),
]


def prose_candidate(tail: str) -> Optional[str]:
    """Last explicit prose answer statement (integer-ish) in `tail`. Deterministic, text-only."""
    best, best_pos = None, -1
    for rx in _PROSE_ANS:
        for m in rx.finditer(tail):
            if m.start() >= best_pos:
                best, best_pos = m.group(1).replace(",", ""), m.start()
    return best


@dataclass
class MathCheck:
    status: str  # OK | RECOVERED | NEEDS_FORMAT_CLOSURE
    answer: Optional[str] = None
    source: str = ""  # answer_boxed | think_boxed | think_prose | closure_prefill | none
    closed: bool = False
    final_text: str = ""
    closure_prefill: str = ""
    reasons: list = field(default_factory=list)


CLOSURE_PREFILL = "</think>\nFinal answer: \\boxed{"
CLOSURE_MAX_TOKENS = 64


def check_math_deliverable(text: str, *, tail_chars: int = 1500) -> MathCheck:
    think, answer, closed = split_think(text)
    ab = [b for b in find_boxed(answer) if b.strip()]
    if closed and ab:
        return MathCheck("OK", ab[-1], "answer_boxed", True, text)
    reasons = ["no_think_close" if not closed else "answer_has_no_boxed"]
    tb = [b for b in find_boxed(think) if b.strip()]
    if tb:
        a, src = tb[-1], "think_boxed"
    else:
        a = prose_candidate((answer or think)[-tail_chars:])
        src = "think_prose" if a else "none"
    if a is not None:
        base = text
        for e in END_TOKENS:
            base = base.replace(e, "")
        base = base if closed else base.rstrip() + "\n" + THINK_CLOSE
        return MathCheck("RECOVERED", a, src, closed, base + f"\n\\boxed{{{a}}}", reasons=reasons)
    return MathCheck("NEEDS_FORMAT_CLOSURE", None, "none", closed, text, CLOSURE_PREFILL, reasons)


def apply_closure(text: str, completion: str) -> MathCheck:
    """Merge the <=64-token closure completion (text after `\\boxed{` prefill) back into the trace."""
    m = re.match(r"\s*(.*?)\}", completion, re.S)
    ans = (m.group(1) if m else completion.strip().split("\n")[0]).strip()
    if not ans:
        return MathCheck("NEEDS_FORMAT_CLOSURE", None, "none", False, text, CLOSURE_PREFILL, ["closure_empty"])
    base = text
    for e in END_TOKENS:
        base = base.replace(e, "")
    if THINK_CLOSE in base:
        base = base[:base.rfind(THINK_CLOSE)]
    return MathCheck(
        "RECOVERED",
        ans,
        "closure_prefill",
        True,
        base + f"{THINK_CLOSE}\nFinal answer: \\boxed{{{ans}}}",
        reasons=["closure"],
    )


# --------------------------------------------------------------------------- code candidates
_FENCE = re.compile(r"```([A-Za-z0-9_+\-]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)
_TOP = re.compile(r"^(?:class\s+Solution\b|def\s+\w+\s*\(|import\s+\w|from\s+[\w.]+\s+import\b|@\w)")
_CODE_LINE = re.compile(
    r"^(?:\s+\S|(?:import|from|def|class|if|for|while|try|except|finally|with|else|elif|return|print|sys\.|@|#|"
    r"[A-Za-z_][\w\[\], .\"']*\s*(?:[-+*/%|&^]?=)|[A-Za-z_][\w.]*\())"
)


@dataclass
class Candidate:
    code: str
    source: str  # answer | think
    kind: str  # fence | payload | def | script
    syntax_ok: bool
    order: int = 0
    err: str = ""

    def key(self) -> str:
        return self.code.strip()


def syntax_check(code: str) -> tuple[bool, str]:
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"
    except (ValueError, RecursionError, MemoryError) as e:
        return False, f"{type(e).__name__}: {e}"


def _fenced(seg: str) -> list[tuple[str, str]]:
    return [
        (lang.lower(), body)
        for lang, body in _FENCE.findall(seg or "")
        if lang.lower() in ("python", "py", "python3", "")
    ]


def _unfenced(seg: str) -> list[str]:
    """Top-level code drafted as plain text (`class Solution` / `def` / script) -> longest compilable prefix."""
    lines = (seg or "").split("\n")
    out, i, n = [], 0, len(lines)
    in_fence = False
    while i < n:
        ln = lines[i]
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence or not _TOP.match(ln):
            i += 1
            continue
        j = i
        while j < n:
            l2 = lines[j]
            if l2.strip().startswith("```"):
                break
            if l2.strip() == "" or _CODE_LINE.match(l2):
                j += 1
            else:
                break
        run = lines[i:j]
        while run and not run[-1].strip():
            run.pop()
        for k in range(len(run), 0, -1):
            code = "\n".join(run[:k])
            if syntax_check(code)[0] and len(code.strip().split("\n")) >= 2:
                out.append(code)
                break
        i = max(j, i + 1)
    return out


def extract_best_code_candidates(text: str, *, max_candidates: int = 12) -> list[Candidate]:
    """Extract Python deliverable drafts ordered by priority: answer (last first) > think (last first)."""
    think, answer, closed = split_think(text)
    raw: list[tuple[str, str, str]] = []
    for _, body in reversed(_fenced(answer)):
        raw.append((body, "answer", "fence"))
    for body in reversed(re.findall(r"<parameter=input>\s*\n(.*?)</parameter>", answer, re.S)):
        raw.append((body, "answer", "payload"))
    if closed:
        for body in reversed(_unfenced(answer)):
            raw.append((body, "answer", "def" if re.search(r"^(class|def)\s", body, re.M) else "script"))
    for _, body in reversed(_fenced(think)):
        raw.append((body, "think", "fence"))
    for body in reversed(_unfenced(think)):
        raw.append((body, "think", "def" if re.search(r"^(class|def)\s", body, re.M) else "script"))
    seen, out = set(), []
    for body, src, kind in raw:
        code = body.strip("\n")
        k = code.strip()
        if len(k) < 10 or k in seen:
            continue
        seen.add(k)
        ok, err = syntax_check(code)
        out.append(Candidate(code, src, kind, ok, len(out), err))
        if len(out) >= max_candidates:
            break
    return out


# --------------------------------------------------------------------------- snapshot save/restore
@dataclass
class Snapshot:
    """Monotone best-deliverable store. `update()` replaces only on a strictly greater score key."""

    code: Optional[str] = None
    key: tuple = ()
    origin: str = ""
    history: list = field(default_factory=list)

    def update(self, code: str, key: tuple, origin: str) -> bool:
        self.history.append({"origin": origin, "key": list(key), "accepted": False})
        if self.code is None or tuple(key) > tuple(self.key):
            self.code, self.key, self.origin = code, tuple(key), origin
            self.history[-1]["accepted"] = True
            return True
        return False

    def restore(self) -> Optional[str]:
        return self.code

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path) -> "Snapshot":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        d["key"] = tuple(d["key"])
        return cls(**d)
