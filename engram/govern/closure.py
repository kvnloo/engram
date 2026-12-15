"""Opt-in continuation after a clean stop inside reasoning.

An independent decode, never a relabeling of the original answer. Keep both
traces. Callers supply token IDs from the same tokenizer as the decode.
"""
from dataclasses import dataclass
from typing import Sequence

BOX_PREFIX = "</think>\nFinal Answer: \\boxed{"


@dataclass(frozen=True)
class Closure:
    prefix: tuple[int, ...]
    max_tokens: int


def plan_closure(
    prompt: Sequence[int], generated: Sequence[int], *, eos: int,
    close: int, suffix: Sequence[int], finish_reason: str,
    context_limit: int, allowance: int = 32,
) -> Closure | None:
    """Preserve exact token state, removing only the terminal EOS.

    ``close`` must be a single special token. Abstain on length stops,
    malformed suffixes, ambiguous boundaries or insufficient context.
    """
    if not prompt or not generated or finish_reason != 'stop':
        return None
    if generated[-1] != eos or eos in generated[:-1] or close in generated:
        return None
    if not suffix or suffix[0] != close or eos in suffix or close in suffix[1:]:
        return None
    prefix = tuple(prompt) + tuple(generated[:-1]) + tuple(suffix)
    if allowance <= 0 or len(prefix) + allowance > context_limit:
        return None
    return Closure(prefix, allowance)
