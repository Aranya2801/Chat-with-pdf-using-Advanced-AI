"""Experiment 1: how much of the text survives PDF extraction intact?

For every SQuAD paragraph we check whether it appears as one contiguous run
in the extracted text. A paragraph fails if a running header or page number
got spliced into it at a page break, if two columns got interleaved, or if
hyphenation/encoding mangled it. A chunk can't contain an answer sentence
that extraction already broke apart, so this is an upper bound on everything
downstream.

    python -m eval.extraction --roots data/squad_pdf data/squad_pdf_2col
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from chatpdf.ingest import fitz, parse_pdf

from .common import normalize


def extract_variants(path: Path):
    data = path.read_bytes()
    doc = fitz.open(stream=data, filetype="pdf")
    out = {
        "get_text (stream order)": "\n".join(p.get_text() for p in doc),
        "get_text(sort=True)": "\n".join(p.get_text(sort=True) for p in doc),
    }
    doc.close()
    out["ours, no column ordering"] = "\n".join(b.text for b in parse_pdf(data, path.name, columns=False).blocks)
    out["ours"] = "\n".join(b.text for b in parse_pdf(data, path.name).blocks)
    return out


def run(root: str):
    root = Path(root)
    paras = {}
    for line in open(root / "questions.jsonl", encoding="utf8"):
        q = json.loads(line)
        paras.setdefault((q["doc"], q["para"]), q["context"])
    # questions don't cover paragraphs with zero questions; those are rare and don't matter here

    rows = []
    for pdf in sorted((root / "pdf").glob("*.pdf")):
        variants = {k: normalize(v) for k, v in extract_variants(pdf).items()}
        for (doc, pi), ctx in paras.items():
            if doc != pdf.name:
                continue
            c = normalize(ctx)
            for name, text in variants.items():
                rows.append({"layout": root.name, "method": name, "doc": doc, "para": pi, "intact": c in text})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["data/squad_pdf", "data/squad_pdf_2col"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.concat([run(r) for r in a.roots])
    tab = df.groupby(["layout", "method"], sort=False)["intact"].agg(["mean", "sum", "count"]).reset_index()
    tab["mean"] = (100 * tab["mean"]).round(1)
    tab.columns = ["layout", "method", "paragraphs intact (%)", "intact", "total"]
    Path(a.out).mkdir(exist_ok=True)
    tab.to_csv(Path(a.out) / "extraction.csv", index=False)
    print(tab.to_string(index=False))
