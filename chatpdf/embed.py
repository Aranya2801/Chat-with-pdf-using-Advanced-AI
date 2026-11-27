"""Embedding backends.

All of them return L2-normalised float32 arrays so the dense index can just
do a dot product. Spec strings look like "sbert:BAAI/bge-small-en-v1.5",
"openai:text-embedding-3-small", "ollama:nomic-embed-text" or "glove:/path/to/vectors".
"""

from __future__ import annotations

import gzip
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .text import tokenize


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-9)


class Embedder:
    name = "base"

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_docs([text])[0]


class SBertEmbedder(Embedder):
    # some retrieval models were trained with an instruction on the query side only
    QUERY_PREFIX = {
        "bge": "Represent this sentence for searching relevant passages: ",
        "e5": "query: ",
    }
    DOC_PREFIX = {"e5": "passage: "}

    def __init__(self, model: str, device: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.name = f"sbert:{model}"
        self.model = SentenceTransformer(model, device=device)
        self.batch_size = batch_size
        fam = "bge" if "bge" in model.lower() else "e5" if "e5" in model.lower() else ""
        self.qp = self.QUERY_PREFIX.get(fam, "")
        self.dp = self.DOC_PREFIX.get(fam, "")

    def embed_docs(self, texts):
        v = self.model.encode([self.dp + t for t in texts], batch_size=self.batch_size, show_progress_bar=False)
        return _normalize(v)

    def embed_query(self, text):
        return _normalize(self.model.encode([self.qp + text]))[0]


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 128):
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.client = OpenAI()
        self.model = model
        self.batch_size = batch_size

    def embed_docs(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            out.extend(d.embedding for d in resp.data)
        return _normalize(np.array(out))


class OllamaEmbedder(Embedder):
    def __init__(self, model: str = "nomic-embed-text", url: str = "http://localhost:11434"):
        self.name = f"ollama:{model}"
        self.model, self.url = model, url.rstrip("/")

    def embed_docs(self, texts):
        import requests

        out = []
        for i in range(0, len(texts), 64):
            r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts[i : i + 64]}, timeout=300)
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return _normalize(np.array(out))


class GloveSIFEmbedder(Embedder):
    """Smooth-inverse-frequency weighted average of word vectors (Arora et al., 2017).

    Not competitive with trained retrievers, but it runs offline with no model
    download beyond the vectors and is a useful "is dense retrieval doing anything
    BM25 isn't" sanity check. The first principal component is fitted on the
    document side and removed from both docs and queries.
    """

    def __init__(self, path: str, a: float = 1e-3, max_words: int = 200_000):
        self.name = f"glove:{Path(path).name}"
        self.vecs, self.vocab, self.freq = _load_glove(path, max_words)
        self.a = a
        self.pc = None

    def _avg(self, texts):
        dim = self.vecs.shape[1]
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            ids = [self.vocab[w] for w in tokenize(t, stem=False) if w in self.vocab]
            if ids:
                w = self.a / (self.a + self.freq[ids])
                out[i] = (w[:, None] * self.vecs[ids]).sum(0) / len(ids)
        return out

    def embed_docs(self, texts):
        x = self._avg(texts)
        if self.pc is None and len(texts) > 10:
            _, _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
            self.pc = vt[0]
        if self.pc is not None:
            x = x - np.outer(x @ self.pc, self.pc)
        return _normalize(x)


@lru_cache(maxsize=2)
def _load_glove(path, max_words):
    opener = gzip.open if str(path).endswith(".gz") else open
    words, vecs = [], []
    with opener(path, "rt", encoding="utf8") as f:
        first = f.readline().split()
        if len(first) != 2:  # no word2vec header line
            words.append(first[0])
            vecs.append(np.array(first[1:], dtype=np.float32))
        for line in f:
            if len(words) >= max_words:
                break
            parts = line.rstrip().split(" ")
            words.append(parts[0])
            vecs.append(np.array(parts[1:], dtype=np.float32))
    vocab = {w: i for i, w in enumerate(words)}
    # GloVe files are sorted by frequency; Zipf's law gives a usable p(w) from the rank
    ranks = np.arange(1, len(words) + 1, dtype=np.float32)
    freq = (1 / ranks) / (1 / ranks).sum()
    return np.stack(vecs), vocab, freq


def make_embedder(spec: str, ollama_url: str = "http://localhost:11434") -> Embedder | None:
    if not spec or spec == "none":
        return None
    kind, _, arg = spec.partition(":")
    if kind == "sbert":
        return _cached_sbert(arg)
    if kind == "openai":
        return OpenAIEmbedder(arg or "text-embedding-3-small")
    if kind == "ollama":
        return OllamaEmbedder(arg or "nomic-embed-text", ollama_url)
    if kind == "glove":
        return GloveSIFEmbedder(arg)
    raise ValueError(f"unknown embedder spec: {spec}")


@lru_cache(maxsize=4)
def _cached_sbert(model):
    return SBertEmbedder(model)


class EmbeddingCache:
    """Disk cache so re-opening the same PDF doesn't re-embed it (and doesn't re-bill you)."""

    def __init__(self, root: str):
        self.root = Path(root) / "emb"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, model: str, texts: list[str]) -> Path:
        h = hashlib.sha1(model.encode())
        for t in texts:
            h.update(b"\0" + t.encode())
        return self.root / f"{h.hexdigest()[:20]}.npy"

    def get_or_compute(self, emb: Embedder, texts: list[str]) -> np.ndarray:
        p = self._path(emb.name, texts)
        if p.exists():
            return np.load(p)
        v = emb.embed_docs(texts)
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, v)
        os.replace(tmp, p)
        return v
