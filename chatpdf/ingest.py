"""PDF -> blocks -> chunks.

Plain `page.get_text()` gives you text in roughly the right order but loses
everything useful: which lines are headings, where paragraphs end, which
lines are running headers. So we read the span-level dict output and rebuild
that structure ourselves. Nothing here is clever, it's just a pile of small
heuristics that each fix something I saw going wrong on real papers.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF only ships the fitz name
    import fitz


@dataclass
class Block:
    text: str
    page: int  # 1-based
    kind: str = "para"  # para | heading | table
    size: float = 0.0
    y0: float = 0.0
    page_end: int = 0  # set when a paragraph continues onto a later page

    def __post_init__(self):
        self.page_end = self.page_end or self.page


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    page_start: int
    page_end: int
    section: str = ""
    kind: str = "text"
    meta: dict = field(default_factory=dict)

    @property
    def pages(self):
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"


@dataclass
class ParsedDoc:
    name: str
    doc_id: str
    n_pages: int
    blocks: list[Block]
    toc: list = field(default_factory=list)



_WS = re.compile(r"\s+")
_PAGE_NUM = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)


def _norm_for_repeat(s: str) -> str:
    # "Page 3 of 12" and "Page 4 of 12" should count as the same header
    return re.sub(r"\d+", "#", s.strip().lower())


_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


def _join_lines(lines: list[str]) -> str:
    text = "\n".join(lines).translate(_INVISIBLE)
    # re-join words broken across lines, but only "exam-\nple", not "state-\nOf"
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    return _WS.sub(" ", text).strip()


def parse_pdf(data: bytes, name: str, tables: bool = False, ocr: bool = False, columns: bool = True) -> ParsedDoc:
    doc = fitz.open(stream=data, filetype="pdf")
    doc_id = hashlib.sha1(data).hexdigest()[:12]

    raw = []  # (page_no, bbox, lines, sizes, bold_frac, page_height)
    for pno, page in enumerate(doc, start=1):
        items = []
        table_boxes = []
        if tables:
            items.extend(_tables(page, pno))
            table_boxes = [r[1] for r in items]

        d = page.get_text("dict", sort=True)
        if ocr and not any(b.get("type") == 0 for b in d["blocks"]):
            try:
                tp = page.get_textpage_ocr(full=True)
                d = page.get_text("dict", sort=True, textpage=tp)
            except Exception:
                pass  # tesseract not installed, nothing we can do

        h = page.rect.height
        for b in d["blocks"]:
            if b.get("type") != 0:
                continue
            if table_boxes and any(_inside(b["bbox"], tb) for tb in table_boxes):
                continue
            for group in _split_block(b["lines"]):
                lines, sizes, bold_chars, chars = [], [], 0, 0
                for ln in group:
                    lines.append("".join(s["text"] for s in ln["spans"]))
                    for s in ln["spans"]:
                        n = len(s["text"].strip())
                        sizes.append((s["size"], n))
                        chars += n
                        if s["flags"] & 16:  # bold
                            bold_chars += n
                x0 = min(ln["bbox"][0] for ln in group)
                y0 = min(ln["bbox"][1] for ln in group)
                x1 = max(ln["bbox"][2] for ln in group)
                y1 = max(ln["bbox"][3] for ln in group)
                items.append((pno, (x0, y0, x1, y1), lines, sizes, bold_chars / max(chars, 1), h))

        raw.extend(_reading_order(items, page.rect.width) if columns else items)

    n_pages = len(doc)
    toc = doc.get_toc()
    doc.close()

    blocks = _build_blocks(raw, n_pages)
    return ParsedDoc(name=name, doc_id=doc_id, n_pages=n_pages, blocks=blocks, toc=toc)


def _reading_order(items, page_w):
    """Order blocks the way a person reads them.

    `sort=True` sorts by y then x, which interleaves the two columns of a
    two-column paper line by line. Here full-width blocks (titles, wide
    figures, tables) split the page into horizontal bands, and inside a band
    the left column is read top to bottom before the right one.
    """
    if not items:
        return items
    mid = page_w / 2

    def is_wide(it):
        x0, _, x1, _ = it[1]
        return (x1 - x0) > 0.55 * page_w or (x0 < mid - 10 and x1 > mid + 10)

    narrow = [it for it in items if not is_wide(it)]
    left = [it for it in narrow if (it[1][0] + it[1][2]) / 2 < mid]
    right = [it for it in narrow if (it[1][0] + it[1][2]) / 2 >= mid]
    if not left or not right:
        return sorted(items, key=lambda it: (round(it[1][1]), it[1][0]))

    wide = sorted([it for it in items if is_wide(it)], key=lambda it: it[1][1])
    out, prev_y = [], -1.0
    for cut in wide + [None]:
        y = cut[1][1] if cut else float("inf")
        band = [it for it in narrow if prev_y <= it[1][1] < y]
        out += sorted([it for it in band if it in left], key=lambda it: it[1][1])
        out += sorted([it for it in band if it in right], key=lambda it: it[1][1])
        if cut:
            out.append(cut)
            prev_y = cut[1][1]
    return out


def _line_size(ln):
    best, n = 0.0, -1
    for s in ln["spans"]:
        if len(s["text"].strip()) > n:
            best, n = s["size"], len(s["text"].strip())
    return best


def _split_block(lines):
    """PyMuPDF sometimes puts a heading and the paragraphs around it in one block.
    Split wherever the font size jumps or there's a visibly bigger vertical gap."""
    lines = [ln for ln in lines if "".join(s["text"] for s in ln["spans"]).strip()]
    groups, cur = [], []
    for ln in lines:
        if cur:
            prev = cur[-1]
            ps, cs = _line_size(prev), _line_size(ln)
            height = max(prev["bbox"][3] - prev["bbox"][1], 1.0)
            gap = ln["bbox"][1] - prev["bbox"][3]
            if abs(ps - cs) > 0.6 or gap > 0.8 * height:
                groups.append(cur)
                cur = []
        cur.append(ln)
    if cur:
        groups.append(cur)
    return groups


def _inside(a, b, tol=2.0):
    return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol


def _tables(page, pno):
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    for t in found.tables:
        rows = t.extract()
        if not rows or len(rows) < 2:
            continue
        rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
        md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        # lines=None marks a table entry
        out.append((pno, tuple(t.bbox), None, "\n".join(md), 0.0, page.rect.height))
    return out


def _build_blocks(raw, n_pages) -> list[Block]:
    # body font size = the size most characters are set in
    size_counts = Counter()
    for r in raw:
        if r[2] is None:
            continue
        for sz, n in r[3]:
            size_counts[round(sz, 1)] += n
    body = size_counts.most_common(1)[0][0] if size_counts else 10.0

    # running headers/footers: short lines near the top/bottom edge that repeat on many pages
    edge_text = Counter()
    def headerish(lines, bbox, h):
        # running headers/footers are a line or two, never a paragraph
        short = len(lines) <= 2 and sum(len(x.split()) for x in lines) <= 20
        return short and (bbox[1] < 0.08 * h or bbox[3] > 0.92 * h)

    for _, bbox, lines, *_rest, h in raw:
        if lines is None:
            continue
        if headerish(lines, bbox, h):
            edge_text[_norm_for_repeat(" ".join(lines))] += 1
    repeat_min = max(2, int(0.5 * n_pages))
    repeated = {t for t, c in edge_text.items() if c >= repeat_min}

    blocks = []
    for pno, bbox, lines, sizes, bold, h in raw:
        if lines is None:  # table
            blocks.append(Block(text=sizes, page=pno, kind="table", y0=bbox[1]))
            continue
        text = _join_lines(lines)
        if not text:
            continue
        if headerish(lines, bbox, h) and (_PAGE_NUM.match(text) or _norm_for_repeat(" ".join(lines)) in repeated):
            continue

        n = sum(c for _, c in sizes) or 1
        avg = sum(s * c for s, c in sizes) / n
        words = len(text.split())
        is_heading = words <= 14 and len(lines) <= 2 and not text.endswith(".") and (
            avg >= body * 1.15 or (bold > 0.9 and words <= 10)
        )
        blocks.append(Block(text=text, page=pno, kind="heading" if is_heading else "para", size=avg, y0=bbox[1]))

    return _merge_split_paragraphs(blocks)


def _merge_split_paragraphs(blocks: list[Block]) -> list[Block]:
    """A paragraph that runs over a page/column break comes out as two blocks.
    Glue them back if the first doesn't end a sentence and the second either
    starts lowercase or starts higher up / on a later page (i.e. we jumped to
    the next column or page in between)."""
    out = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            prev is not None
            and b.kind == "para"
            and prev.kind == "para"
            and not re.search(r"[.!?:;\"')\]]$", prev.text)
            and (b.text[:1].islower() or b.page != prev.page or b.y0 < prev.y0)
        ):
            prev = out[-1]
            if prev.text.endswith("-"):
                prev.text = prev.text[:-1] + b.text
            else:
                prev.text = prev.text + " " + b.text
            prev.page_end = max(prev.page_end, b.page_end)
            continue
        out.append(b)
    return out


# ---------------------------------------------------------------- chunking

_SENT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")
_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|Fig|Eq|Sec|No|vs|Dr|Mr|Mrs|Ms|St|approx)\.$", re.I)


def split_sentences(text: str) -> list[str]:
    parts = _SENT.split(text)
    out = []
    for p in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def _wc(s: str) -> int:
    return len(s.split())


def chunk_structured(doc: ParsedDoc, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Pack whole paragraphs into chunks of ~`size` words, never crossing a heading.

    Long paragraphs are split on sentence boundaries. Overlap is done in whole
    sentences taken from the tail of the previous chunk, so a chunk never starts
    mid-sentence.
    """
    chunks: list[Chunk] = []
    section = ""
    cur: list[tuple[str, int, int]] = []  # (sentence, first page, last page)

    def flush():
        nonlocal cur
        if not cur:
            return
        text = " ".join(x[0] for x in cur)
        chunks.append(
            Chunk(
                id=f"{doc.doc_id}:{len(chunks)}",
                doc=doc.name,
                text=text,
                page_start=min(x[1] for x in cur),
                page_end=max(x[2] for x in cur),
                section=section,
            )
        )
        # carry the tail over as overlap
        tail, n = [], 0
        for x in reversed(cur):
            if n + _wc(x[0]) > overlap:
                break
            tail.insert(0, x)
            n += _wc(x[0])
        cur = tail if overlap > 0 else []

    for b in doc.blocks:
        if b.kind == "heading":
            flush()
            cur = []  # no overlap across sections
            section = b.text
            continue
        if b.kind == "table":
            flush()
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}:{len(chunks)}",
                    doc=doc.name,
                    text=b.text,
                    page_start=b.page,
                    page_end=b.page,
                    section=section,
                    kind="table",
                )
            )
            continue

        sents = split_sentences(b.text) if _wc(b.text) > size else [b.text]
        for s in sents:
            # a single monster sentence (or a run-on with no punctuation) - hard split
            while _wc(s) > size:
                w = s.split()
                piece, s = " ".join(w[:size]), " ".join(w[size:])
                flush()
                cur = [(piece, b.page, b.page_end)]
                flush()
            if cur and sum(_wc(x[0]) for x in cur) + _wc(s) > size:
                flush()
            cur.append((s, b.page, b.page_end))
    flush()

    return _dedupe(chunks)


def chunk_fixed(doc: ParsedDoc, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Baseline: ignore structure, slide a window of `size` words over the text."""
    words, pages = [], []
    for b in doc.blocks:
        for w in b.text.split():
            words.append(w)
            pages.append(b.page)
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, max(1, len(words) - overlap), step):
        w = words[i : i + size]
        if not w:
            break
        p = pages[i : i + size]
        chunks.append(
            Chunk(
                id=f"{doc.doc_id}:{len(chunks)}",
                doc=doc.name,
                text=" ".join(w),
                page_start=min(p),
                page_end=max(p),
            )
        )
    return chunks


def _dedupe(chunks: list[Chunk]) -> list[Chunk]:
    # boilerplate (licence text, repeated disclaimers) shows up more than once in some reports
    seen, out = set(), []
    for c in chunks:
        key = hashlib.md5(_WS.sub(" ", c.text.lower()).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def load_pdf(data: bytes, name: str, size=200, overlap=40, strategy="structured", **kw) -> tuple[ParsedDoc, list[Chunk]]:
    parsed = parse_pdf(data, name, **kw)
    fn = chunk_structured if strategy == "structured" else chunk_fixed
    return parsed, fn(parsed, size=size, overlap=overlap)
