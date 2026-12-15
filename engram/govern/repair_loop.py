"""Bounded zero-reasoning-reinject repair controller with optional L1-C VerifiedMemoryStore integration."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..verified_store import VerifiedMemoryStore, canonical_action_hash
from .gatecheck import (
    CLOSURE_MAX_TOKENS,
    CLOSURE_PREFILL,
    Snapshot,
    check_math_deliverable,
    extract_best_code_candidates,
)
from .tool_guard import apply_autofixes, classify_verdict, first_diagnosis
from .verify_gate import ProblemSpec, Verdict, extract_public_examples, format_card, verify_code

MAX_AUDIT_ROUNDS = 2
OMIT_REASONING_REINJECT = True
CLEAN_FINAL_MESSAGE = True
CODE_PREFILL = "</think>\n```python\n"
PY = CODE_PREFILL


@dataclass
class GovernedItem:
    """One public item + model completions -> monotone clean deliverable and bounded repair request.

    When `verified_store` is attached:
      - failed code candidates are buried in L1-C `graveyard` so parallel rollouts never re-execute identical dead code
      - passing / strictly better verified deliverables are promoted to L1-C `champions`
    """

    prompt: str
    math: bool
    verified_store: Optional[VerifiedMemoryStore] = None
    task_signature: str = ""
    cartridge_id: str = "base"
    verifier_hash: str = "public_examples_v1"
    snapshot: Snapshot = field(default_factory=Snapshot, init=False)
    answer: str = field(default="", init=False)
    verdict: Optional[Verdict] = field(default=None, init=False)
    rounds: int = field(default=0, init=False)
    extra: int = field(default=0, init=False)
    buried_skips: int = field(default=0, init=False)
    spec: Optional[ProblemSpec] = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.spec = None if self.math else extract_public_examples(self.prompt)
        if self.verified_store is not None and not self.task_signature:
            self.task_signature = canonical_action_hash("govern.prompt", self.prompt)[:24]

    def _code_hash(self, code: str) -> str:
        return canonical_action_hash("govern.code", code.strip())

    def inspect(self, trace: str) -> None:
        if self.math:
            check = check_math_deliverable(trace)
            if check.status == "OK" or re.fullmatch(r"[0-9]{1,3}", (check.answer or "").strip()):
                self.answer = "\\boxed{" + check.answer.strip() + "}"
                if self.verified_store is not None:
                    self.verified_store.promote_champion(
                        self.task_signature,
                        self.cartridge_id,
                        self.verifier_hash,
                        score=1.0,
                        output=self.answer,
                        meta={"source": check.source, "rounds": self.rounds},
                    )
            return

        assert self.spec is not None
        for draft in extract_best_code_candidates(trace):
            if self.verdict and self.verdict.all_pass and self.verdict.structure_ok:
                break
            if draft.source == "think" and not draft.syntax_ok:
                continue
            code = draft.code
            origin = f"{self.rounds}:{draft.source}:{draft.kind}"
            for attempt in range(2):
                if self.verified_store is not None:
                    if self.verified_store.is_buried(self.task_signature, self.cartridge_id, self._code_hash(code)):
                        self.buried_skips += 1
                        break
                v = verify_code(code, self.spec, max_examples=len(self.spec.examples))
                if v.structure_ok or draft.source == "answer":
                    key = (v.n_pass, v.structure_ok, v.syntax_ok, -v.n_runtime_error)
                    if self.snapshot.update(code, key, origin):
                        self.verdict = v
                        if self.verified_store is not None and v.structure_ok and (v.all_pass or v.n_pass > 0):
                            score = v.n_pass / max(1, v.n_examples)
                            self.verified_store.promote_champion(
                                self.task_signature,
                                self.cartridge_id,
                                self.verifier_hash,
                                score=score,
                                output=code,
                                meta={"origin": origin, "n_pass": v.n_pass, "n_examples": v.n_examples},
                            )
                if self.verified_store is not None and not v.all_pass and v.n_examples > 0:
                    diag = first_diagnosis(v)
                    reason = diag.cls if diag else ("bad_structure" if not v.structure_ok else "partial_fail")
                    self.verified_store.bury(
                        self.task_signature,
                        self.cartridge_id,
                        self._code_hash(code),
                        reason=reason,
                    )
                if attempt or v.all_pass or not v.syntax_ok:
                    break
                code, notes = apply_autofixes(code, v)
                if not notes:
                    break
                origin += ":" + ",".join(notes)
        if self.snapshot.code:
            self.answer = "```python\n" + self.snapshot.restore() + "\n```"

    def request(self) -> Optional[dict]:
        if self.math:
            if self.answer or self.rounds:
                return None
            return {"prompt": self.prompt, "prefill": CLOSURE_PREFILL, "cap": CLOSURE_MAX_TOKENS}
        v = self.verdict
        if self.rounds >= MAX_AUDIT_ROUNDS or (v and v.structure_ok and (v.all_pass or not v.n_examples)):
            return None
        card = "No runnable solution." if not v else format_card(v, self.spec, classify_verdict)
        draft = self.answer if v and v.syntax_ok and v.structure_ok else ""
        return {
            "prompt": (
                self.prompt
                + "\n"
                + draft
                + "\n"
                + card
                + "\nReturn a complete standalone Python solution. Include all imports. No tools."
            ),
            "prefill": CODE_PREFILL,
            "cap": 2048,
        }

    def accept(self, completion: str, tokens: int) -> None:
        req = self.request()
        if not req or not 0 < tokens <= req["cap"]:
            raise ValueError("unrequested or over-budget completion")
        self.rounds += 1
        self.extra += tokens
        if self.math:
            match = re.match(r"\s*([0-9]{1,3})\s*}", completion)
            if match:
                self.answer = "\\boxed{" + match[1] + "}"
                if self.verified_store is not None:
                    self.verified_store.promote_champion(
                        self.task_signature,
                        self.cartridge_id,
                        self.verifier_hash,
                        score=1.0,
                        output=self.answer,
                        meta={"source": "closure_prefill", "rounds": self.rounds},
                    )
        else:
            self.inspect(CODE_PREFILL + completion.split("```", 1)[0] + "\n```")

    def record(self) -> dict:
        return {
            "text": "</think>\n" + self.answer,
            "extra_tokens": self.extra,
            "rounds": self.rounds,
            "examples": len(self.spec.examples) if self.spec else None,
            "passed": self.verdict.n_pass if self.verdict else None,
            "source": self.snapshot.origin,
            "history": self.snapshot.history,
            "buried_skips": self.buried_skips,
        }


Item = GovernedItem
