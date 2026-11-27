"""Experiment 2: retrieval quality on SQuAD-PDF.

For each answerable question we retrieve chunks and check two things:

  hit@k     the answer string appears in one of the top-k chunks
            (the usual DPR-style "top-k accuracy")
  strict@k  same, but the chunk must also share a 6-word run with the gold
            sentence, so a "1066" that happens to appear elsewhere doesn't count

Comparing chunk sizes at a fixed k isn't fair (a 512-word chunk obviously
contains more answers than a 64-word one), so we also report
budget@N: hits within the first N words of retrieved context, which is what
actually ends up in the prompt.

Two settings:
  doc      search only inside the question's own PDF (what the app does with one file open)
  library  search all 35 PDFs at once

    python -m eval.retrieval --embedder glove:data/glove100.gz
    python -m eval.retrieval --embedder sbert:BAAI/bge-small-en-v1.5 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chatpdf.embed import make_embedder
from chatpdf.ingest import split_sentences
from chatpdf.retrieve import CrossEncoderReranker, Retriever

from .common import bootstrap_ci, build_chunks, contains_answer, load_questions, normalize

KS = (1, 3, 5, 10)
BUDGETS = (150, 300, 600)


def gold_ngrams(q: dict, n: int = 6) -> set[str]:
    """6-grams of the sentence(s) the gold answer sits in."""
    ctx = q["context"]
    out = set()
    for start in q["answer_starts"]:
        pos = 0
        for s in split_sentences(ctx):
            i = ctx.find(s, pos)
            if i <= start < i + len(s) + 1:
                w = normalize(s).split()
                if len(w) <= n:
                    out.add(" ".join(w))
                else:
                    out.update(" ".join(w[j : j + n]) for j in range(len(w) - n + 1))
                break
            pos = max(pos, i)
    return out


def judge(q, chunk_norm: str) -> tuple[bool, bool]:
    hit = contains_answer(chunk_norm, q["answers_norm"])
    if not hit:
        return False, False
    strict = any(g in chunk_norm for g in q["_grams"])
    return hit, strict


def evaluate(retriever: Retriever, qs: list[dict], setting: str, mode: str, fusion="rrf", alpha=0.5, rerank=False):
    norm = {c.id: normalize(c.text) for c in retriever.chunks}
    rows = []
    t0 = time.perf_counter()
    for q in qs:
        docs = {q["doc"]} if setting == "doc" else None
        hits = retriever.search(q["question"], k=max(KS), mode=mode, fusion=fusion, alpha=alpha,
                                candidates=30, rerank=rerank, docs=docs)
        judged = [judge(q, norm[h.chunk.id]) for h in hits]
        r = {"id": q["id"]}
        for k in KS:
            r[f"hit@{k}"] = any(h for h, _ in judged[:k])
            r[f"strict@{k}"] = any(s for _, s in judged[:k])
        first = next((i for i, (_, s) in enumerate(judged) if s), None)
        r["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
        for b in BUDGETS:
            used, ok = 0, False
            for h, (_, s) in zip(hits, judged):
                if used >= b:
                    break
                ok = ok or s
                used += len(h.chunk.text.split())
            r[f"budget@{b}"] = ok
        r["right_doc@1"] = bool(hits) and hits[0].chunk.doc == q["doc"]
        rows.append(r)
    ms = 1000 * (time.perf_counter() - t0) / max(len(qs), 1)
    return pd.DataFrame(rows), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/squad_pdf")
    ap.add_argument("--embedder", default="glove:data/glove100.gz")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--strategies", nargs="+", default=["structured", "fixed"])
    ap.add_argument("--settings", nargs="+", default=["doc", "library"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--limit", type=int, help="subsample questions (for quick runs)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-columns", action="store_true", help="disable column-aware reading order (ablation)")
    a = ap.parse_args()

    qs = [q for q in load_questions(a.root) if not q["impossible"]]
    if a.limit:
        rng = np.random.default_rng(0)
        qs = [qs[i] for i in sorted(rng.choice(len(qs), a.limit, replace=False))]
    for q in qs:
        q["_grams"] = gold_ngrams(q)

    emb = make_embedder(a.embedder) if a.embedder != "none" else None
    rr = CrossEncoderReranker(a.reranker) if a.reranker else None
    out = Path(a.out)
    (out / "per_question").mkdir(parents=True, exist_ok=True)

    systems = [("bm25", "bm25", "rrf", 0.0)]
    if emb is not None:
        systems += [("dense", "dense", "rrf", 0.0), ("hybrid-rrf", "hybrid", "rrf", 0.0)]
        systems += [(f"hybrid-convex{al}", "hybrid", "convex", al) for al in a.alphas]

    summary = []
    for strategy, size in itertools.product(a.strategies, a.sizes):
        overlap = size // 5
        chunks = build_chunks(a.root, strategy, size, overlap, columns=not a.no_columns)
        r = Retriever(embedder=emb, reranker=rr, cache_dir=".cache")
        t = time.perf_counter()
        r.add(chunks)
        print(f"\n{strategy}/{size}: {len(chunks)} chunks, indexed in {time.perf_counter() - t:.1f}s")
        variants = [(n, m, f, al, False) for n, m, f, al in systems]
        if rr is not None:
            variants += [(n + "+rerank", m, f, al, True) for n, m, f, al in systems if n in ("bm25", "hybrid-rrf")]
        for setting in a.settings:
            for name, mode, fusion, alpha, rerank in variants:
                df, ms = evaluate(r, qs, setting, mode, fusion, alpha, rerank)
                tag = f"{setting}__{strategy}{size}__{name}{a.tag}"
                df.to_csv(out / "per_question" / f"{tag}.csv.gz", index=False)
                row = {"setting": setting, "chunking": strategy, "size": size, "system": name + a.tag,
                       "n": len(df), "ms/query": round(ms, 1), "chunks": len(chunks)}
                for col in df.columns[1:]:
                    m, lo, hi = bootstrap_ci(df[col].astype(float).values, n=1000)
                    row[col] = round(100 * m, 1)
                    if col in ("strict@5", "budget@300"):
                        row[col + "_ci"] = f"[{100 * lo:.1f}, {100 * hi:.1f}]"
                summary.append(row)
                print(f"  {setting:7s} {name:22s} hit@5={row['hit@5']:5.1f} strict@5={row['strict@5']:5.1f} "
                      f"mrr={row['mrr']:5.1f} budget@300={row['budget@300']:5.1f}  {ms:.1f} ms/q")

    res = pd.DataFrame(summary)
    path = out / f"retrieval{a.tag}.csv"
    if path.exists() and a.tag == "":
        path.rename(out / "retrieval.prev.csv")
    res.to_csv(path, index=False)
    with open(out / f"retrieval{a.tag}.meta.json", "w") as f:
        json.dump({"embedder": a.embedder, "reranker": a.reranker, "questions": len(qs), "root": a.root}, f, indent=2)


if __name__ == "__main__":
    main()
