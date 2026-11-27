from chatpdf.ingest import fitz, load_pdf
from chatpdf.viewer import page_count, render_page


def test_render_page_highlights_passage(pdf_1col, monkeypatch):
    _, chunks = load_pdf(pdf_1col, "a.pdf", size=80, overlap=0)
    c = chunks[2]
    added = []
    orig = fitz.Page.add_highlight_annot

    def spy(self, *a, **k):
        added.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(fitz.Page, "add_highlight_annot", spy)
    png = render_page(pdf_1col, c.page_start, c.text, zoom=0.5)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(added) >= 3  # roughly one per line of the passage
    assert page_count(pdf_1col) >= 3


def test_render_page_clamps_page_number(pdf_1col):
    assert render_page(pdf_1col, 999, zoom=0.3)[:4] == b"\x89PNG"
