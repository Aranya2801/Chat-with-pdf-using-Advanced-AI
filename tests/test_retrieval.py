import math

import numpy as np
import pytest

from chatpdf.bm25 import BM25
from chatpdf.ingest import Chunk
from chatpdf.retrieve import Retriever, rrf
from chatpdf.text import tokenize

DOCS = [
    "The mitochondria is the powerhouse of the cell.",
    "Photosynthesis happens in the chloroplast of plant cells.",
    "The cell membrane controls what enters and leaves the cell.",
    "Stock markets fell sharply after the announcement.",
    "Interest rates were raised by the central bank.",
]


def reference_bm25(docs, query, k1=1.2, b=0.75):
    toks = [tokenize(d) for d in docs]
    n = len(docs)
    avg = sum(map(len, toks)) / n
    out = []
    for t in toks:
        s = 0.0
        for q in set(tokenize(query)):
            df = sum(q in d for d in toks)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = t.count(q)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return np.array(out)


@pytest.mark.parametrize("query", ["cell membrane", "central bank interest", "plant cells chloroplast", "nothing matches xyz"])
def test_bm25_matches_reference(query):
    got = BM25().fit(DOCS).scores(query)
    np.testing.assert_allclose(got, reference_bm25(DOCS, query), rtol=1e-5, atol=1e-6)


def test_bm25_search_order():
    hits = BM25().fit(DOCS).search("cell", k=3)
    assert [i for i, _ in hits][:1] in ([0], [2])
    assert all(i in (0, 1, 2) for i, _ in hits)
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


def test_rrf():
    fused = rrf([[1, 2, 3], [3, 1]], k=60)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    assert max(fused, key=fused.get) == 1


def _chunks():
    out = []
    for i, t in enumerate(DOCS):
        doc = "bio.pdf" if i < 3 else "econ.pdf"
        out.append(Chunk(id=str(i), doc=doc, text=t, page_start=i + 1, page_end=i + 1))
    return out


def test_retriever_modes(bow):
    r = Retriever(embedder=bow)
    r.add(_chunks())
    for mode in ("bm25", "dense", "hybrid"):
        for fusion in ("rrf", "convex"):
            hits = r.search("central bank interest rates", k=2, mode=mode, fusion=fusion, rerank=False)
            assert hits[0].chunk.id == "4", (mode, fusion)


def test_doc_filter(bow):
    r = Retriever(embedder=bow)
    r.add(_chunks())
    hits = r.search("cell", k=5, docs={"econ.pdf"}, rerank=False)
    assert hits and all(h.chunk.doc == "econ.pdf" for h in hits)


def test_add_and_remove_keep_embeddings_aligned(bow):
    r = Retriever(embedder=bow)
    ch = _chunks()
    r.add(ch[:3])
    r.add(ch[3:])
    assert r.E.shape[0] == len(r.chunks) == 5
    r.remove_doc("bio.pdf")
    assert r.E.shape[0] == len(r.chunks) == 2
    hits = r.search("stock markets", k=1, mode="dense", rerank=False)
    assert hits[0].chunk.id == "3"


def test_bm25_only_when_no_embedder():
    r = Retriever()
    r.add(_chunks())
    hits = r.search("photosynthesis", k=1, mode="hybrid")
    assert hits[0].chunk.id == "1"


def test_reranker_reorders(bow):
    class Reverse:
        def rerank(self, query, hits):
            for i, h in enumerate(hits):
                h.rerank_score = float(i)
            return sorted(hits, key=lambda h: -h.rerank_score)

    r = Retriever(embedder=bow, reranker=Reverse())
    r.add(_chunks())
    a = r.search("cell", k=5, rerank=False, candidates=5)
    b = r.search("cell", k=5, rerank=True, candidates=5)
    assert [h.chunk.id for h in b] == [h.chunk.id for h in a][::-1]


def test_embedding_cache(tmp_path, bow):
    calls = []

    class Counting(type(bow)):
        def embed_docs(self, texts):
            calls.append(len(texts))
            return super().embed_docs(texts)

    emb = Counting()
    for _ in range(2):
        r = Retriever(embedder=emb, cache_dir=str(tmp_path))
        r.add(_chunks())
    assert calls == [5]
