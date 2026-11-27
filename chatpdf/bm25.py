"""Okapi BM25 over a sparse term-document matrix.

rank_bm25 loops over documents in Python for every query, which got slow
once I had a few thousand chunks loaded. Here the index is a CSC matrix and
a query is a handful of column slices.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75, stem: bool = True):
        self.k1, self.b, self.stem = k1, b, stem
        self.vocab: dict[str, int] = {}
        self.W = None  # docs x terms, already BM25-weighted
        self.idf = None
        self.n_docs = 0

    def fit(self, texts: list[str]) -> "BM25":
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t, self.stem)
            lengths[i] = len(toks)
            tf = {}
            for tok in toks:
                j = self.vocab.setdefault(tok, len(self.vocab))
                tf[j] = tf.get(j, 0) + 1
            rows.extend([i] * len(tf))
            cols.extend(tf.keys())
            vals.extend(tf.values())

        self.n_docs = len(texts)
        tf = sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)), shape=(self.n_docs, len(self.vocab))
        )
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        # the "+1" variant keeps idf positive for terms in more than half the docs
        self.idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        avgdl = lengths.mean() if self.n_docs else 1.0
        norm = self.k1 * (1 - self.b + self.b * lengths / max(avgdl, 1e-9))
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        w *= self.idf[tf.col]
        self.W = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query: str) -> np.ndarray:
        q = [self.vocab[t] for t in tokenize(query, self.stem) if t in self.vocab]
        if not q:
            return np.zeros(self.n_docs, dtype=np.float32)
        # repeated query terms count once more each, same as the classic formula with qtf
        return np.asarray(self.W[:, q].sum(axis=1)).ravel()

    def search(self, query: str, k: int = 10):
        s = self.scores(query)
        k = min(k, len(s))
        if k == 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx]
