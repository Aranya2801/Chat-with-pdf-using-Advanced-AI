"""Experiment 3: can retrieval scores tell when the PDF doesn't have the answer?

If they could, the app could say "not in this document" before spending an
LLM call. Two kinds of negatives:

  off-doc      an answerable question asked against a *different* PDF (the
               user uploaded the wrong file, or asks something unrelated)
  adversarial  SQuAD v2's unanswerable questions: written by crowdworkers to
               look answerable from the same paragraph

For each question we look only at the top retrieved chunk and compute a few
confidence signals, then measure how well each separates positives from
negatives (AUROC), and what share of negatives a threshold catches if we only
allow 5% of answerable questions to be wrongly refused.

    python -m eval.abstention --embedder glove:data/glove100.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from chatpdf.embed import make_embedder
from chatpdf.retrieve import Retriever

from .common import auroc, build_chunks, load_questions


def signals(r: Retriever, question: str, doc: str) -> dict:
    s_bm, s_de = r.score_arrays(question)
    mask = r._doc_arr == doc
    bm = np.where(mask, s_bm, -np.inf)
    i = int(bm.argmax())
    top2 = np.sort(bm[mask])[-2:] if mask.sum() > 1 else np.array([0.0, bm[i]])
    out = {
        "bm25_top": float(bm[i]),
        "bm25_margin": float(top2[-1] - top2[0]),
        "idf_coverage": r.coverage(question, r.chunks[i]),
    }
    if s_de is not None:
        out["dense_top"] = float(np.where(mask, s_de, -np.inf).max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/squad_pdf")
    ap.add_argument("--embedder", default="glove:data/glove100.gz")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args()

    qs = load_questions(a.root)
    rng = np.random.default_rng(0)
    pos = [q for q in qs if not q["impossible"]]
    adv = [q for q in qs if q["impossible"]]
    pos = [pos[i] for i in rng.choice(len(pos), min(a.limit, len(pos)), replace=False)]
    adv = [adv[i] for i in rng.choice(len(adv), min(a.limit, len(adv)), replace=False)]
    docs = sorted({q["doc"] for q in qs})

    emb = make_embedder(a.embedder) if a.embedder != "none" else None
    r = Retriever(embedder=emb, cache_dir=".cache")
    r.add(build_chunks(a.root, "structured", a.size, a.size // 5))

    rows = []
    for q in pos:
        rows.append({"kind": "answerable", **signals(r, q["question"], q["doc"])})
        other = docs[(docs.index(q["doc"]) + 1 + int(rng.integers(len(docs) - 1))) % len(docs)]
        rows.append({"kind": "off-doc", **signals(r, q["question"], other)})
    for q in adv:
        rows.append({"kind": "adversarial", **signals(r, q["question"], q["doc"])})
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(exist_ok=True)
    df.to_csv(Path(a.out) / "per_question" / "abstention_signals.csv.gz", index=False)

    feats = [c for c in df.columns if c != "kind"]
    out = []
    P = df[df.kind == "answerable"]
    for neg in ("off-doc", "adversarial"):
        N = df[df.kind == neg]
        for f in feats:
            au = auroc(P[f].values, N[f].values)
            # bootstrap the AUROC
            b = []
            for s in range(300):
                g = np.random.default_rng(s)
                b.append(auroc(P[f].values[g.integers(0, len(P), len(P))], N[f].values[g.integers(0, len(N), len(N))]))
            thr = np.quantile(P[f].values, 0.05)  # refuse at most 5% of answerable questions
            caught = float((N[f].values < thr).mean())
            out.append({"negatives": neg, "signal": f, "AUROC": round(au, 3),
                        "AUROC_ci": f"[{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]",
                        "threshold@5%FRR": round(float(thr), 3), "negatives caught (%)": round(100 * caught, 1)})
    res = pd.DataFrame(out)
    res.to_csv(Path(a.out) / "abstention.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
