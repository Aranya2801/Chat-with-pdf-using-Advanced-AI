import re

from chatpdf.ingest import chunk_fixed, chunk_structured, load_pdf, parse_pdf, split_sentences


def test_headers_and_page_numbers_removed(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    texts = [b.text for b in doc.blocks]
    assert doc.n_pages >= 3
    assert not any("Proceedings of Nothing" in t for t in texts)
    assert not any(re.fullmatch(r"\d+", t) for t in texts)


def test_headings_detected(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    heads = [b.text for b in doc.blocks if b.kind == "heading"]
    assert heads == ["1 Section number 1", "2 Section number 2", "3 Section number 3"]


def test_paragraph_split_by_page_break_is_rejoined(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    paras = [b.text for b in doc.blocks if b.kind == "para" and not b.text.startswith("Model Recall")]
    # every paragraph starts with its id and ends with its marker, even the ones that cross pages
    assert len(paras) == 18
    for p in paras:
        assert re.match(r"S\dP\d begins here\.", p), p[:40]
        assert p.endswith("ends paragraph."), p[-40:]


def test_two_column_reading_order(pdf_2col):
    ours = parse_pdf(pdf_2col, "b.pdf")
    paras = [b.text for b in ours.blocks if b.kind == "para"]
    ids = [re.match(r"(S\dP\d)", p).group(1) for p in paras]
    assert ids == [f"S{s}P{p}" for s in range(2) for p in range(8)]
    assert all(p.endswith("ends paragraph.") for p in paras)


def test_column_ordering_matters(pdf_2col):
    # sanity check that the test PDF really is two-column: without column ordering it breaks
    naive = parse_pdf(pdf_2col, "b.pdf", columns=False)
    text = " ".join(b.text for b in naive.blocks)
    order = [m for m in re.findall(r"S\dP\d(?= begins)", text)]
    assert order != sorted(order)


def test_hyphenation_and_cross_page_merge(pdf_hyphen):
    doc = parse_pdf(pdf_hyphen, "c.pdf")
    text = " ".join(b.text for b in doc.blocks)
    assert "example quality" in text
    assert "exam-" not in text
    assert "because the Paragraph was long" in text
    paras = [b for b in doc.blocks if b.kind == "para"]
    assert len(paras) == 1
    assert (paras[0].page, paras[0].page_end) == (1, 2)


def test_tables_become_their_own_chunks(pdf_1col):
    _, chunks = load_pdf(pdf_1col, "a.pdf", tables=True)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert "| hybrid | 0.86 |" in tables[0].text


def test_structured_chunks_respect_size_and_sections(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    chunks = chunk_structured(doc, size=60, overlap=15)
    assert all(len(c.text.split()) <= 60 for c in chunks)
    assert {c.section for c in chunks} == {"1 Section number 1", "2 Section number 2", "3 Section number 3"}
    # a chunk never mixes text from two sections
    for c in chunks:
        sec = int(c.section[0]) - 1
        assert all(int(m) == sec for m in re.findall(r"S(\d)P\d", c.text))


def test_overlap_is_whole_sentences(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    chunks = chunk_structured(doc, size=60, overlap=20)
    same_section = [(a, b) for a, b in zip(chunks, chunks[1:]) if a.section == b.section]
    overlapping = 0
    for a, b in same_section:
        first = split_sentences(b.text)[0]
        assert first[0].isupper()
        overlapping += first in a.text
    assert overlapping >= len(same_section) // 2


def test_page_ranges(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    chunks = chunk_structured(doc, size=400, overlap=0)
    assert chunks[0].page_start == 1
    assert max(c.page_end for c in chunks) == doc.n_pages
    assert all(c.page_start <= c.page_end for c in chunks)
    assert any(c.page_start != c.page_end for c in chunks)  # something crosses a page


def test_fixed_chunker(pdf_1col):
    doc = parse_pdf(pdf_1col, "a.pdf")
    chunks = chunk_fixed(doc, size=50, overlap=10)
    words = [len(c.text.split()) for c in chunks]
    assert max(words) == 50
    # consecutive windows share exactly `overlap` words
    a, b = chunks[0].text.split(), chunks[1].text.split()
    assert a[-10:] == b[:10]


def test_duplicate_chunks_removed():
    from chatpdf.ingest import Block, ParsedDoc

    blocks = [Block("Intro", 1, "heading"), Block("Same boilerplate text here.", 1),
              Block("Other", 2, "heading"), Block("Same boilerplate text here.", 2)]
    chunks = chunk_structured(ParsedDoc("d", "x", 2, blocks), size=50, overlap=0)
    assert len(chunks) == 1


def test_sentence_splitter_keeps_abbreviations():
    s = split_sentences("We follow Smith et al. in this. See Fig. 3 for details. Done.")
    assert s == ["We follow Smith et al. in this.", "See Fig. 3 for details.", "Done."]
