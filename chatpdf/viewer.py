"""Render PDF pages to PNG with the retrieved passage highlighted."""

from __future__ import annotations

from .ingest import fitz, split_sentences


def _probes(sentence: str, n_words: int = 7) -> list[str]:
    # search_for() copes with line breaks but not with anything our extraction changed
    # (re-joined hyphenation, stripped characters). Try the whole sentence first, then
    # its first and last few words.
    w = sentence.split()
    if len(w) < 4:
        return []
    return [sentence, " ".join(w[:n_words]), " ".join(w[-n_words:])]


def render_page(pdf_bytes: bytes, page: int, highlight: str | None = None, zoom: float = 1.6) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = max(1, min(page, len(doc)))
    p = doc[page - 1]
    if highlight:
        for sent in split_sentences(highlight)[:40]:
            for probe in _probes(sent):
                quads = p.search_for(probe, quads=True)
                for quad in quads:
                    annot = p.add_highlight_annot(quad)
                    annot.set_colors(stroke=(1.0, 0.85, 0.2))
                    annot.update()
                if quads and probe == sent:
                    break
    png = p.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
    doc.close()
    return png


def page_count(pdf_bytes: bytes) -> int:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as d:
        return len(d)
