import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Table, TableStyle  # noqa: E402

from chatpdf.embed import Embedder  # noqa: E402

LOREM = (
    "Retrieval augmented generation grounds a language model in documents. "
    "The retriever selects passages and the generator writes an answer from them. "
)


def _decorate(c, doc):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.drawString(2 * cm, A4[1] - 1.2 * cm, "Proceedings of Nothing in Particular, 2026")
    c.drawCentredString(A4[0] / 2, 1 * cm, f"{doc.page}")
    c.restoreState()


def make_pdf(columns=1, table=False, n_sections=3, paras=6) -> bytes:
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
    if columns == 1:
        frames = [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height)]
    else:
        w = (doc.width - 0.6 * cm) / 2
        frames = [Frame(doc.leftMargin, doc.bottomMargin, w, doc.height, id="l"),
                  Frame(doc.leftMargin + w + 0.6 * cm, doc.bottomMargin, w, doc.height, id="r")]
    doc.addPageTemplates([PageTemplate(frames=frames, onPage=_decorate)])
    story = []
    for s in range(n_sections):
        story.append(Paragraph(f"{s + 1} Section number {s + 1}", ss["Heading1"]))
        for p in range(paras):
            story.append(Paragraph(f"S{s}P{p} begins here. " + LOREM * 4 + f"Marker zeta{s}{p} ends paragraph.", ss["BodyText"]))
    if table:
        t = Table([["Model", "Recall"], ["bm25", "0.81"], ["hybrid", "0.86"]])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
        story.append(t)
    doc.build(story)
    return buf.getvalue()


@pytest.fixture(scope="session")
def pdf_1col():
    return make_pdf(1, table=True)


@pytest.fixture(scope="session")
def pdf_2col():
    return make_pdf(2, n_sections=2, paras=8)


@pytest.fixture(scope="session")
def pdf_hyphen():
    """Hand-placed lines: a word hyphenated across lines and a paragraph split across pages."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setFont("Helvetica", 10)
    y = 700
    for line in ["The experiment measured retrieval exam-", "ple quality on scanned documents and the"]:
        c.drawString(72, y, line)
        y -= 12
    c.drawString(72, 100, "results continued on the next page because the")
    c.showPage()
    c.setFont("Helvetica", 10)
    c.drawString(72, 760, "Paragraph was long enough to cross the page break.")
    c.save()
    return buf.getvalue()


class BagOfWordsEmbedder(Embedder):
    """Deterministic toy embedder for tests: hashed bag of words."""

    name = "bow"

    def __init__(self, dim=256):
        self.dim = dim

    def embed_docs(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w.strip(".,")) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


@pytest.fixture
def bow():
    return BagOfWordsEmbedder()
