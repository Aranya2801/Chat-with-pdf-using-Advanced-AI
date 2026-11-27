"""Turn the raw CSVs from the experiments into the tables and figures in results/.

    python -m eval.analyze
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chatpdf.text import tokenize  # noqa: E402

from .common import bootstrap_ci, load_questions, paired_bootstrap_p  # noqa: E402

RES = Path("results")
FIG = RES / "figures"
# fixed categorical order, never cycled
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def pq(setting, strategy, size, system, tag=""):
    return pd.read_csv(RES / "per_question" / f"{setting}__{strategy}{size}__{system}{tag}.csv.gz")


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    report = []
    ret = pd.read_csv(RES / "retrieval.csv")
    meta = json.load(open(RES / "retrieval.meta.json"))

    # --- 1. extraction
    ext = pd.read_csv(RES / "extraction.csv")
    report += ["## 1. Extraction fidelity", "", md(ext), ""]

    # --- 2. main retrieval table (structured chunks, 128 words)
    main_tab = ret[(ret.chunking == "structured") & (ret["size"] == 128)]
    cols = ["setting", "system", "hit@1", "hit@5", "strict@5", "strict@5_ci", "mrr", "budget@300", "ms/query"]
    report += ["## 2. Retrievers (structured chunking, 128 words)", "",
               f"{meta['questions']} answerable questions, dense = `{meta['embedder']}`. 95% bootstrap CIs.", "",
               md(main_tab[cols]), ""]

    # paired tests vs bm25
    rows = []
    for setting in ("doc", "library"):
        base = pq(setting, "structured", 128, "bm25")["strict@5"].values
        for sysname in main_tab[main_tab.setting == setting].system:
            if sysname == "bm25":
                continue
            x = pq(setting, "structured", 128, sysname)["strict@5"].values
            rows.append({"setting": setting, "system": sysname, "Δ strict@5 vs bm25 (pts)": round(100 * (x.mean() - base.mean()), 1),
                         "p": fmt_p(paired_bootstrap_p(x, base))})
    report += ["Paired bootstrap test against BM25 (same questions):", "", md(pd.DataFrame(rows)), ""]

    # --- 3. chunking: budget@300 vs size
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for ax, setting in zip(axes, ("doc", "library")):
        for (sysname, strat), color, ls in zip(
            [("bm25", "structured"), ("bm25", "fixed"), ("hybrid-convex0.3", "structured"), ("hybrid-convex0.3", "fixed")],
            [C[0], C[0], C[1], C[1]], ["-", "--", "-", "--"]):
            d = ret[(ret.setting == setting) & (ret.system == sysname) & (ret.chunking == strat)].sort_values("size")
            ax.plot(d["size"], d["budget@300"], ls, color=color, lw=2, marker="o", ms=5,
                    label=f"{sysname.replace('-convex0.3', ' (convex .3)')}, {strat}")
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 256], ["64", "128", "256"])
        ax.set_title("single PDF" if setting == "doc" else "35-PDF library", color=INK, fontsize=10)
        ax.set_xlabel("chunk size (words)")
    axes[0].set_ylabel("answer in first 300 words (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "chunking.png")
    plt.close(fig)

    ch = ret[ret.system.isin(["bm25", "hybrid-convex0.3"])][["setting", "system", "chunking", "size", "strict@5", "budget@150", "budget@300", "budget@600", "chunks"]]
    tests = []
    for setting in ("doc", "library"):
        for size in (64, 128, 256):
            for sysname in ("bm25", "hybrid-convex0.3"):
                a = pq(setting, "structured", size, sysname)["budget@300"].values
                b = pq(setting, "fixed", size, sysname)["budget@300"].values
                tests.append({"setting": setting, "size": size, "system": sysname,
                              "structured − fixed (pts)": round(100 * (a.mean() - b.mean()), 1), "p": fmt_p(paired_bootstrap_p(a, b))})
    report += ["## 3. Chunking", "", "![chunking](figures/chunking.png)", "", md(ch.sort_values(["setting", "system", "size", "chunking"])), "",
               "Structured vs fixed-window at the same size, paired on budget@300:", "", md(pd.DataFrame(tests)), ""]

    # --- 4. lexical overlap breakdown
    qs = {q["id"]: q for q in load_questions(meta["root"]) if not q["impossible"]}

    def overlap(q):
        qt = set(tokenize(q["question"]))
        ctx = set(tokenize(q["context"]))
        return len(qt & ctx) / max(len(qt), 1)

    base = pq("library", "structured", 128, "bm25")
    ov = base["id"].map(lambda i: overlap(qs[i]))
    buckets = pd.qcut(ov, 3, labels=["low", "mid", "high"])
    systems = ["bm25", "dense", "hybrid-rrf", "hybrid-convex0.3"]
    rows = []
    for s in systems:
        d = pq("library", "structured", 128, s)
        for b in ["low", "mid", "high"]:
            m, lo, hi = bootstrap_ci(d["strict@5"][buckets == b].values.astype(float), n=1000)
            rows.append({"system": s, "overlap": b, "strict@5": round(100 * m, 1), "lo": 100 * lo, "hi": 100 * hi, "n": int((buckets == b).sum())})
    ovdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.2
    for i, s in enumerate(systems):
        d = ovdf[ovdf.system == s]
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, d["strict@5"], w * 0.9, color=C[i], label=s)
        ax.errorbar(x, d["strict@5"], yerr=[d["strict@5"] - d["lo"], d["hi"] - d["strict@5"]], fmt="none", ecolor=INK2, lw=1, capsize=2)
    ranges = [f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(*[ov.groupby(buckets, observed=True).agg(f) for f in ("min", "max")])]
    ax.set_xticks(range(3), [f"{b} overlap\n({r})" for b, r in zip(["low", "mid", "high"], ranges)])
    ax.set_ylabel("strict@5 (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(FIG / "overlap.png")
    plt.close(fig)
    report += ["## 4. By question/passage word overlap (library, 128 words)", "",
               "Overlap = share of the question's content words that appear in the gold paragraph. Tertiles.", "",
               "![overlap](figures/overlap.png)", "", md(ovdf.drop(columns=["lo", "hi"])), ""]

    # --- 5. two-column downstream
    rows = []
    for tag, label in (("_2col", "column-aware order"), ("_2col_nocols", "y-sorted (sort=True)")):
        p = RES / f"retrieval{tag}.csv"
        if p.exists():
            d = pd.read_csv(p)
            for _, r in d.iterrows():
                rows.append({"reading order": label, "system": r.system.replace(tag, ""), "strict@5": r["strict@5"], "budget@300": r["budget@300"]})
    if rows:
        report += ["## 5. Two-column PDFs, end to end (library, 128 words)", "", md(pd.DataFrame(rows)), ""]

    # --- 6. abstention
    p = RES / "abstention.csv"
    if p.exists():
        ab = pd.read_csv(p)
        sig = pd.read_csv(RES / "per_question" / "abstention_signals.csv.gz")
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        bins = np.linspace(0, 1, 26)
        for i, kind in enumerate(["answerable", "off-doc", "adversarial"]):
            ax.hist(sig[sig.kind == kind]["idf_coverage"], bins=bins, histtype="step", lw=2, color=C[i], label=kind, density=True)
        ax.set_xlabel("idf-weighted share of question terms found in the top passage")
        ax.set_ylabel("density")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "abstention.png")
        plt.close(fig)
        report += ["## 6. Detecting unanswerable questions from retrieval scores", "", "![abstention](figures/abstention.png)", "", md(ab), ""]

    (RES / "README.md").write_text("# Results\n\nGenerated by `python -m eval.analyze`. Don't edit by hand.\n\n" + "\n".join(report), encoding="utf8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
