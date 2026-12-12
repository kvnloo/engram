"""Generation backends.

- `MockBackend`: deterministic CPU backend for offline tests and cache benchmarking.
- `VoltronMLXBackend`: live MLX adapter (loaded lazily behind `require_gpu_free()` and
  `ENGRAM_MLX_SRC` / `VOLTRON_MLX_SRC`).
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

from .gate_client import GateClient
from .gpu_guard import require_gpu_free
from .prefix_cache import HybridLayout, HybridState, PrefixStateCache


def mlx_src_dir() -> str:
    return os.environ.get("ENGRAM_MLX_SRC") or os.environ.get("VOLTRON_MLX_SRC", "")


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    confidence: float = 1.0  # 0..1, mean token prob proxy; < threshold => escalate hint
    finish_reason: str = "stop"
    prefix_hit_tokens: int = 0
    meta: dict = field(default_factory=dict)


def _format_turns(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        parts.append(f"<|{m.get('role', 'user')}|>\n{c or ''}")
    return "\n".join(parts)


def messages_to_prompt(messages: list[dict]) -> str:
    return _format_turns(messages) + "\n<|assistant|>\n"


def shared_prefix_text(messages: list[dict]) -> str:
    """System prompt (+ leading non-final turns) = the reusable prefix; the last turn is the variable suffix."""
    return _format_turns(messages[:-1]) + "\n" if len(messages) > 1 else ""


class Backend:
    name = "base"
    layout: HybridLayout

    def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError

    def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 0,
        prefix_cache: Optional[PrefixStateCache] = None,
        model_id: str = "voltron",
        cartridge_id: str = "base",
    ) -> GenResult:
        raise NotImplementedError

    def generate_batch(
        self,
        messages: list[dict],
        n: int,
        *,
        max_tokens: int = 512,
        temperature: float = 0.8,
        seed: int = 0,
        **kw,
    ) -> list[GenResult]:
        return [self.generate(messages, max_tokens=max_tokens, temperature=temperature, seed=seed + i, **kw) for i in range(n)]


class MockBackend(Backend):
    """Deterministic. `script`: callable(prompt_text, seed, temperature) -> str|(str, confidence). Default echoes a hash."""
    name = "mock"

    def __init__(self, script: Optional[Callable] = None, layout: Optional[HybridLayout] = None, confidence: float = 0.95):
        self.script, self.layout, self.default_conf = script, layout or HybridLayout(), confidence
        self.calls = 0
        self.prefill_tokens = 0  # tokens actually "computed" (excludes prefix hits)

    def tokenize(self, text: str) -> list[int]:
        return [int.from_bytes(hashlib.sha256(w.encode()).digest()[:3], "little") for w in re.findall(r"\S+", text)]

    def generate(
        self,
        messages,
        *,
        max_tokens=256,
        temperature=0.0,
        seed=0,
        prefix_cache=None,
        model_id="voltron",
        cartridge_id="base",
    ) -> GenResult:
        self.calls += 1
        prompt = messages_to_prompt(messages)
        ids = self.tokenize(prompt)
        hit = 0
        if prefix_cache is not None:
            pre_ids = self.tokenize(shared_prefix_text(messages))
            got = prefix_cache.get_longest(model_id, cartridge_id, ids) if pre_ids else None
            if got:
                hit = got[0]
            elif pre_ids and len(pre_ids) <= len(ids) and ids[: len(pre_ids)] == pre_ids:
                prefix_cache.put(
                    model_id,
                    cartridge_id,
                    pre_ids,
                    HybridState(len(pre_ids), self.layout.state_bytes(len(pre_ids))),
                )
        self.prefill_tokens += len(ids) - hit
        out = (
            self.script(prompt, seed, temperature)
            if self.script
            else "mock:" + hashlib.sha256((prompt + str(seed if temperature else 0)).encode()).hexdigest()[:12]
        )
        conf = self.default_conf
        if isinstance(out, tuple):
            out, conf = out
        ntok = len(self.tokenize(out))
        return GenResult(out, len(ids), min(ntok, max_tokens), conf, "stop", hit)


class VoltronMLXBackend(Backend):
    """Live adapter around an LFM3 MLX runtime (`lfm3_mlx.py` with `Lfm3.new_cache/__call__/commit`).

    Greedy/sampled decode with prefix snapshots: after prefill of the shared prefix we deep-copy
    {conv states, attn KV[:, :, :off]} into HybridState and restore on a hit.
    """
    name = "voltron-mlx"
    REQUIRED_SYMBOLS = {"Lfm3": ("new_cache", "commit", "__call__"), "build": None, "load_config": None}

    def __init__(
        self,
        tokenizer_path: Optional[str] = None,
        maxT: int = 4096,
        layout: Optional[HybridLayout] = None,
        src_dir: Optional[str] = None,
        gate: Optional[GateClient] = None,
    ):
        self.gate = gate or GateClient()
        self.lease = require_gpu_free(self.gate)  # GPUBusy unless opted in AND the broker grants; mlx never imported before this
        resolved_src = src_dir or mlx_src_dir()
        if not resolved_src:
            raise RuntimeError("Set ENGRAM_MLX_SRC (or pass src_dir) pointing to the directory containing lfm3_mlx.py")
        if resolved_src not in sys.path:
            sys.path.insert(0, resolved_src)
        import mlx.core as mx  # noqa: PLC0415
        import lfm3_mlx  # noqa: PLC0415

        self.mx, self.lfm3 = mx, lfm3_mlx
        self.model, self.cfg = lfm3_mlx.build(maxT)
        self.layout = layout or HybridLayout.from_config(self.cfg)
        self.maxT = maxT
        tok_path = tokenizer_path or os.environ.get("ENGRAM_TOKENIZER") or os.environ.get("VOLTRON_TOKENIZER", getattr(lfm3_mlx, "SNAP", ""))
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.tok = AutoTokenizer.from_pretrained(tok_path)

    def tokenize(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def _snapshot(self, cache: dict, n: int) -> HybridState:
        mx = self.mx
        conv, kv = {}, {}
        for i, layer in enumerate(self.model.layers):
            ent = cache["layers"][i]
            if layer.kind == "conv":
                conv[i] = mx.array(ent)
            else:
                k, v = ent
                kv[i] = (mx.array(k[:, :, :n, :]), mx.array(v[:, :, :n, :]))
        mx.eval(*(list(conv.values()) + [t for pair in kv.values() for t in pair]))
        return HybridState(n, self.layout.state_bytes(n), conv, kv)

    def _restore(self, st: HybridState) -> dict:
        mx = self.mx
        cache = self.model.new_cache(1)
        for i, c in st.conv.items():
            cache["layers"][i] = mx.array(c)
        for i, (k, v) in st.kv.items():
            kb, vb = cache["layers"][i]
            kb[:, :, : st.n_tokens, :] = k
            vb[:, :, : st.n_tokens, :] = v
        cache["off"] = st.n_tokens
        return cache

    def generate(
        self,
        messages,
        *,
        max_tokens=256,
        temperature=0.0,
        seed=0,
        prefix_cache=None,
        model_id="voltron",
        cartridge_id="base",
    ) -> GenResult:
        mx = self.mx
        ids = self.tokenize(messages_to_prompt(messages))
        pre_ids = self.tokenize(shared_prefix_text(messages)) if prefix_cache is not None else []
        hit, cache = 0, None
        if prefix_cache is not None:
            got = prefix_cache.get_longest(model_id, cartridge_id, ids)
            if got:
                hit, cache = got[0], self._restore(got[1])
        if cache is None:
            cache = self.model.new_cache(1)
            if pre_ids and ids[: len(pre_ids)] == pre_ids:
                self.model(mx.array([pre_ids]), cache)
                mx.eval(cache["layers"][[i for i, layer in enumerate(self.model.layers) if layer.kind != "conv"][0]][0])
                prefix_cache.put(model_id, cartridge_id, pre_ids, self._snapshot(cache, len(pre_ids)))
                hit = len(pre_ids)
        logits = self.model(mx.array([ids[hit:]]), cache)
        out, probs = [], []
        eos = getattr(self.tok, "eos_token_id", None)
        if temperature:
            mx.random.seed(seed)
        for _ in range(max_tokens):
            lg = logits[:, -1, :]
            if temperature:
                tok = int(mx.random.categorical(lg / temperature).item())
            else:
                tok = int(mx.argmax(lg, axis=-1).item())
            probs.append(float(mx.softmax(lg, axis=-1)[0, tok].item()))
            if tok == eos:
                break
            out.append(tok)
            logits = self.model(mx.array([[tok]]), cache)
        conf = sum(probs) / len(probs) if probs else 0.0
        return GenResult(self.tok.decode(out), len(ids), len(out), conf, "stop" if len(out) < max_tokens else "length", hit)


def static_import_check(src_dir: Optional[str] = None) -> dict:
    """Syntax/API smoke check against an lfm3_mlx.py directory WITHOUT importing mlx or loading weights."""
    resolved = src_dir or mlx_src_dir()
    if not resolved:
        raise RuntimeError("Set ENGRAM_MLX_SRC (or pass src_dir)")
    path = os.path.join(resolved, "lfm3_mlx.py")
    tree = ast.parse(open(path).read(), filename=path)
    classes = {n.name: {f.name for f in n.body if isinstance(f, ast.FunctionDef)} for n in tree.body if isinstance(n, ast.ClassDef)}
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = []
    for sym, members in VoltronMLXBackend.REQUIRED_SYMBOLS.items():
        if members is None:
            if sym not in funcs:
                missing.append(sym)
        else:
            for mem in members:
                if mem not in classes.get(sym, set()):
                    missing.append(f"{sym}.{mem}")
    return {"path": path, "ok": not missing, "missing": missing, "classes": sorted(classes), "functions": sorted(funcs)}
