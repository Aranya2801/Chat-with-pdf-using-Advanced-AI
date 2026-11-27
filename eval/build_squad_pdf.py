"""Build the SQuAD-PDF benchmark.

SQuAD v2.0 dev has 35 Wikipedia articles, 1,204 paragraphs and 11,873
questions, about half of them unanswerable. Each article is typeset into a
real PDF (title, running header, page numbers, optionally two columns) so the
benchmark goes through the same PyMuPDF extraction and chunking code as an
uploaded file, instead of starting from clean JSON paragraphs.

    python -m eval.build_squad_pdf --squad data/dev-v2.0.json --out data/squad_pdf
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer

FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
]


def _register_font():
    for reg, bold in FONT_CANDIDATES:
        if os.path.exists(reg) and os.path.exists(bold):
            pdfmetrics.registerFont(TTFont("Body", reg))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            return "Body", "Body-Bold"
    # Helvetica can't draw non-latin-1 text; those characters just come out as boxes.
    # The fidelity numbers in results/ will be a bit lower in that case.
    return "Helvetica", "Helvetica-Bold"


def render_article(title: str, paragraphs: list[str], path: Path, columns: int = 1):
    body_font, bold_font = _register_font()
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName=bold_font, fontSize=18, leading=22)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName=body_font, fontSize=10, leading=13, spaceAfter=6)
    nice_title = title.replace("_", " ")

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 8)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, f"SQuAD-PDF benchmark  |  {nice_title}")
        canvas.drawCentredString(A4[0] / 2, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                          topMargin=2 * cm, bottomMargin=2 * cm, title=nice_title)
    w, h = doc.width, doc.height
    if columns == 1:
        frames = [Frame(doc.leftMargin, doc.bottomMargin, w, h, id="f")]
    else:
        gap = 0.6 * cm
        cw = (w - gap) / 2
        frames = [Frame(doc.leftMargin, doc.bottomMargin, cw, h, id="l"),
                  Frame(doc.leftMargin + cw + gap, doc.bottomMargin, cw, h, id="r")]
    doc.addPageTemplates([PageTemplate(id="p", frames=frames, onPage=decorate)])

    story = [Paragraph(escape(nice_title), h1), Spacer(1, 6)]
    story += [Paragraph(escape(p), body) for p in paragraphs]
    doc.build(story)


def build(squad_path: str, out_dir: str, columns: int = 1, limit: int | None = None):
    data = json.load(open(squad_path, encoding="utf8"))["data"]
    out = Path(out_dir)
    (out / "pdf").mkdir(parents=True, exist_ok=True)

    questions = []
    for a_idx, art in enumerate(data[:limit]):
        title = art["title"]
        paras = [p["context"] for p in art["paragraphs"]]
        pdf_path = out / "pdf" / f"{a_idx:02d}_{title[:40]}.pdf"
        if not pdf_path.exists():
            render_article(title, paras, pdf_path, columns=columns)
        for p_idx, p in enumerate(art["paragraphs"]):
            for qa in p["qas"]:
                ans = [x["text"] for x in qa["answers"]] or [x["text"] for x in qa.get("plausible_answers", [])]
                starts = [x["answer_start"] for x in (qa["answers"] or qa.get("plausible_answers", []))]
                questions.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": ans,
                    "answer_starts": starts,
                    "impossible": qa["is_impossible"],
                    "doc": pdf_path.name,
                    "para": p_idx,
                    "context": p["context"],
                })

    with open(out / "questions.jsonl", "w", encoding="utf8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    n_ans = sum(not q["impossible"] for q in questions)
    print(f"{len(list((out / 'pdf').glob('*.pdf')))} PDFs, {len(questions)} questions ({n_ans} answerable) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad", default="data/dev-v2.0.json")
    ap.add_argument("--out", default="data/squad_pdf")
    ap.add_argument("--columns", type=int, default=1)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    build(a.squad, a.out, a.columns, a.limit)
