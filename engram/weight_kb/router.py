"""Zero-LLM Weight-RAG router (hybrid BM25 + TF-IDF cosine + keyword overlap) and a text-RAG baseline retriever.

Pure stdlib. Scores are in [0, 1]; the router abstains (returns []) when the best score < ``min_score`` so that
out-of-domain prompts run on the bare base model. Only ACTIVE atoms are ever selected: revoked, consolidated and
superseded atoms are excluded.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

_TOK = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
STOP = frozenset("""a an and are as at be by for from has have how i in is it its of on or that the this to was were what when where which who
whom why will with you your do does did can could should would about into than then there their they them we our not no yes if so""".split())


def tokenize(text: str) -> List[str]:
    out: List[str] = []
    for t in _TOK.findall(text.lower()):
        for p in ([t] + re.split(r"[._-]", t)) if re.search(r"[._-]", t) else [t]:
            if p and p not in STOP:
                out.append(p)
    return out


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def terms(text: str) -> List[str]:
    return [_stem(t) for t in tokenize(text)]


class _BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.N = k1, b, len(docs)
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / self.N) if self.N else 1.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.df = df
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.max_idf = math.log(1 + (self.N + 0.5) / 0.5) if self.N else 1.0

    def idf_of(self, t: str) -> float:
        return self.idf.get(t, self.max_idf)  # unseen term: rarest possible

    def score(self, q: List[str]) -> List[float]:
        """BM25 normalised by its ceiling over the query (unseen terms count at full idf -> penalise out-of-domain)."""
        qs = set(q)
        denom = sum(self.idf_of(t) * (self.k1 + 1) for t in qs) or 1.0
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in qs:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1.0)))
            out.append(s / denom)
        return out


def _load_json(x):
    if isinstance(x, (str, os.PathLike)):
        with open(x, encoding="utf-8") as f:
            return json.load(f)
    return x


class WeightRAGRouter:
    """route(query) -> [(atom_id, score)] for ACTIVE atoms only; [] means 'use the pure base model'.

    ``registry`` is a registry dict, a path to ``weight_kb_registry.json`` or a KB directory.
    """

    def __init__(self, registry: Union[dict, str], corpus_chunks: Optional[Union[list, str]] = None, *, w_bm25: float = 0.5,
                 w_tfidf: float = 0.2, w_kw: float = 0.3, min_score: float = 0.25):
        if isinstance(registry, (str, os.PathLike)):
            reg_path = str(registry)
            if os.path.isdir(reg_path):
                reg_path = os.path.join(reg_path, "weight_kb_registry.json")
            base = os.path.dirname(os.path.abspath(reg_path))
            registry = _load_json(reg_path)
            if corpus_chunks is None:
                p = os.path.join(base, "dossiers", "corpus_chunks.json")
                corpus_chunks = p if os.path.exists(p) else None
        self.chunks = _load_json(corpus_chunks) or []
        self.atoms: Dict[str, dict] = {a["atom_id"]: a for a in registry["atoms"]}
        self.w = (w_bm25, w_tfidf, w_kw)
        self.min_score = min_score
        self.ids = list(self.atoms)
        self.kw_terms: List[set] = []
        docs = []
        for aid in self.ids:
            a = self.atoms[aid]
            kws = " ".join(a.get("keywords", []))
            parts = [a.get("summary", ""), kws, kws]
            parts += [c["text"] for c in self.chunks if c.get("topic_id") == a.get("topic_id") and str(c.get("version")) == str(a.get("version"))]
            docs.append(terms(" ".join(parts)))
            self.kw_terms.append({t for k in a.get("keywords", []) for t in terms(k)})
        self.bm = _BM25(docs)
        self._vec = []
        for c in self.bm.tf:
            v = {t: (1 + math.log(f)) * self.bm.idf[t] for t, f in c.items()}
            self._vec.append((v, math.sqrt(sum(x * x for x in v.values())) or 1.0))

    def is_active(self, atom_id: str) -> bool:
        a = self.atoms[atom_id]
        if a.get("status", "active") != "active":
            return False
        return not any(o.get("status", "active") == "active" and o.get("supersedes") == atom_id for o in self.atoms.values())

    def set_status(self, atom_id: str, status: str) -> None:
        self.atoms[atom_id]["status"] = status

    def scores(self, query: str) -> List[Tuple[str, float]]:
        q = terms(query)
        if not q or not self.ids:
            return []
        qs = set(q)
        bm = self.bm.score(q)
        qv = {t: (1 + math.log(c)) * self.bm.idf_of(t) for t, c in Counter(q).items()}
        qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        qdenom = sum(self.bm.idf_of(t) for t in qs) or 1.0
        out = []
        for i, aid in enumerate(self.ids):
            v, vn = self._vec[i]
            cos = sum(x * v.get(t, 0.0) for t, x in qv.items()) / (qn * vn)
            kw = sum(self.bm.idf_of(t) for t in qs & self.kw_terms[i]) / qdenom
            out.append((aid, self.w[0] * min(bm[i], 1.0) + self.w[1] * cos + self.w[2] * kw))
        return out

    def route(self, query: str, top_k: int = 1, min_score: Optional[float] = None) -> List[Tuple[str, float]]:
        ms = self.min_score if min_score is None else min_score
        ranked = sorted(((a, s) for a, s in self.scores(query) if self.is_active(a)), key=lambda x: (-x[1], x[0]))
        return [(a, s) for a, s in ranked[:top_k] if s >= ms]


class TextRAGRetriever:
    """BM25 over corpus chunks restricted to the ACTIVE version of each topic (fair text-RAG baseline)."""

    def __init__(self, corpus_chunks: Union[list, str], registry: Optional[Union[dict, str]] = None):
        corpus_chunks = _load_json(corpus_chunks)
        active: Dict[str, str] = {}
        if registry is not None:
            atoms = _load_json(registry)["atoms"]
            sup = {a.get("supersedes") for a in atoms if a.get("status", "active") == "active"}
            for a in atoms:
                if a.get("status", "active") == "active" and a["atom_id"] not in sup:
                    active[a["topic_id"]] = str(a["version"])
        self.chunks = [c for c in corpus_chunks if (not active or (c["topic_id"] in active and str(c["version"]) == active[c["topic_id"]]))]
        self.bm = _BM25([terms(c["text"] + " " + " ".join(c.get("keywords", []))) for c in self.chunks])

    def retrieve(self, query: str, k: int = 3, min_score: float = 0.0) -> List[dict]:
        if not self.chunks:
            return []
        sc = self.bm.score(terms(query))
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [dict(self.chunks[i], score=sc[i]) for i in order if sc[i] > min_score]

    @staticmethod
    def format_context(hits: Sequence[dict]) -> str:
        return "\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)
