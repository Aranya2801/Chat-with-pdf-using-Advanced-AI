from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .bm25 import BM25
from .embed import Embedder, EmbeddingCache
from .ingest import Chunk
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion (Cormack et al., 2009). Ranks are 0-based here."""
    out: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            out[idx] = out.get(idx, 0.0) + 1.0 / (k + r + 1)
    return out


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _topk(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


class Retriever:
    def __init__(self, embedder: Embedder | None = None, reranker=None, cache_dir: str | None = None):
        self.embedder = embedder
        self.reranker = reranker
        self.cache = EmbeddingCache(cache_dir) if cache_dir else None
        self.chunks: list[Chunk] = []
        self.bm25: BM25 | None = None
        self.E: np.ndarray | None = None
        self._doc_arr = np.array([], dtype=object)

    def __len__(self):
        return len(self.chunks)

    def add(self, chunks: list[Chunk]):
        """Index more chunks. BM25 statistics depend on the whole corpus so that part
        is rebuilt; embeddings are only computed for the new chunks."""
        if not chunks:
            return
        self.chunks.extend(chunks)
        self._doc_arr = np.array([c.doc for c in self.chunks], dtype=object)
        self.bm25 = BM25().fit([self._bm25_text(c) for c in self.chunks])
        if self.embedder is not None:
            texts = [self._dense_text(c) for c in chunks]
            v = self.cache.get_or_compute(self.embedder, texts) if self.cache else self.embedder.embed_docs(texts)
            self.E = v if self.E is None else np.vstack([self.E, v])

    def remove_doc(self, doc: str):
        keep = [i for i, c in enumerate(self.chunks) if c.doc != doc]
        self.chunks = [self.chunks[i] for i in keep]
        self._doc_arr = np.array([c.doc for c in self.chunks], dtype=object)
        if self.E is not None:
            self.E = self.E[keep] if keep else None
        self.bm25 = BM25().fit([self._bm25_text(c) for c in self.chunks]) if self.chunks else None

    @staticmethod
    def _bm25_text(c: Chunk) -> str:
        # section titles are short but very informative for keyword matching
        return f"{c.section}\n{c.text}" if c.section else c.text

    @staticmethod
    def _dense_text(c: Chunk) -> str:
        return f"{c.section}: {c.text}" if c.section else c.text

    def coverage(self, query: str, chunk: Chunk) -> float:
        """idf-weighted share of the query's terms that appear in `chunk`.

        On SQuAD-PDF this separated "question is about this document" from
        "question is about something else" with AUROC 0.99 (results/README.md, section 6).
        It does NOT detect questions that are on-topic but unanswerable.
        """
        if self.bm25 is None:
            return 0.0
        q = [t for t in tokenize(query) if t in self.bm25.vocab]
        if not q:
            return 0.0
        have = set(tokenize(chunk.text))
        w = np.array([self.bm25.idf[self.bm25.vocab[t]] for t in q])
        return float(w[[t in have for t in q]].sum() / w.sum())

    # ------------------------------------------------------------------ search

    def score_arrays(self, query: str):
        s_bm25 = self.bm25.scores(query) if self.bm25 else None
        s_dense = None
        if self.E is not None and self.embedder is not None:
            s_dense = self.E @ self.embedder.embed_query(query)
        return s_bm25, s_dense

    def search(
        self,
        query: str,
        k: int = 6,
        mode: str = "hybrid",
        fusion: str = "rrf",
        alpha: float = 0.5,
        candidates: int = 30,
        rerank: bool = True,
        docs: set[str] | None = None,
    ) -> list[Hit]:
        if not self.chunks:
            return []
        s_bm25, s_dense = self.score_arrays(query)
        if s_dense is None and mode != "bm25":
            mode = "bm25"  # no embedder configured

        if docs:
            mask = np.isin(self._doc_arr, list(docs))
            if s_bm25 is not None:
                s_bm25 = np.where(mask, s_bm25, -np.inf)
            if s_dense is not None:
                s_dense = np.where(mask, s_dense, -np.inf)

        pool = max(k, candidates)
        r_bm = _topk(s_bm25, pool) if s_bm25 is not None else []
        r_de = _topk(s_dense, pool) if s_dense is not None and mode != "bm25" else []
        bm_rank = {i: r for r, i in enumerate(r_bm)}
        de_rank = {i: r for r, i in enumerate(r_de)}

        if mode == "bm25":
            fused = {i: float(s_bm25[i]) for i in r_bm}
        elif mode == "dense":
            fused = {i: float(s_dense[i]) for i in r_de}
        elif fusion == "rrf":
            fused = rrf([r_bm, r_de])
        else:
            # convex combination of min-max normalised scores over the union of candidates
            union = sorted(set(r_bm) | set(r_de))
            b = _minmax(np.nan_to_num(s_bm25[union], neginf=0.0))
            d = _minmax(np.nan_to_num(s_dense[union], neginf=-1.0))
            fused = {i: float(alpha * d[j] + (1 - alpha) * b[j]) for j, i in enumerate(union)}

        order = sorted(fused, key=fused.get, reverse=True)
        if docs:
            order = [i for i in order if mask[i]]
        order = order[:pool]
        hits = [Hit(self.chunks[i], fused[i], bm_rank.get(i), de_rank.get(i)) for i in order]

        if rerank and self.reranker is not None and hits:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = _load_cross_encoder(model)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        scores = self.model.predict([(query, h.chunk.text) for h in hits], show_progress_bar=False)
        for h, s in zip(hits, scores):
            h.rerank_score = float(s)
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)


@lru_cache(maxsize=2)
def _load_cross_encoder(model):
    # loading this takes ~1s and 90MB of RAM, so do it once per process (the old version
    # re-created it on every single question)
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model)
