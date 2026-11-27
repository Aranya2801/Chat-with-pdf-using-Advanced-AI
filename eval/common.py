from __future__ import annotations

import json
import re
import string
from functools import lru_cache
from pathlib import Path

import numpy as np

from chatpdf.ingest import chunk_fixed, chunk_structured, parse_pdf

_PUNCT = set(string.punctuation)
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


def normalize(s: str) -> str:
    """SQuAD's answer normalisation: lowercase, drop punctuation and articles, squash spaces."""
    s = s.lower().translate(_INVISIBLE)
    s = "".join(ch if ch not in _PUNCT else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains_answer(text_norm: str, answers_norm: list[str]) -> bool:
    padded = f" {text_norm} "
    return any(a and f" {a} " in padded for a in answers_norm)


def load_questions(root: str | Path) -> list[dict]:
    qs = [json.loads(line) for line in open(Path(root) / "questions.jsonl", encoding="utf8")]
    for q in qs:
        q["answers_norm"] = sorted({normalize(a) for a in q["answers"] if normalize(a)})
    return qs


@lru_cache(maxsize=8)
def parsed_docs(root: str, columns: bool = True):
    out = {}
    for p in sorted((Path(root) / "pdf").glob("*.pdf")):
        out[p.name] = parse_pdf(p.read_bytes(), p.name, columns=columns)
    return out


def build_chunks(root: str, strategy: str, size: int, overlap: int, columns: bool = True):
    docs = parsed_docs(root, columns)
    fn = chunk_structured if strategy == "structured" else chunk_fixed
    chunks = []
    for d in docs.values():
        chunks.extend(fn(d, size=size, overlap=overlap))
    return chunks


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a) != mean(b) on paired per-question scores."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = d.mean()
    centered = d - obs
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boot = centered[idx].mean(1)
    return float((np.abs(boot) >= abs(obs)).mean())


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
