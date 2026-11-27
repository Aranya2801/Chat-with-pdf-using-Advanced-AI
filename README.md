# Chat with PDF

[![ci](https://github.com/Aranya2801/Chat-with-pdf-using-Advanced-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Aranya2801/Chat-with-pdf-using-Advanced-AI/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Ask questions about your PDFs and get answers that cite the page they came from. It runs with
OpenAI or fully locally through [Ollama](https://ollama.com).

Most "chat with PDF" projects stop at `page.get_text()` → split every 1000 characters → vector
search. I wanted to know how much each of those steps actually costs, so alongside the app
there's a small benchmark (**SQuAD-PDF**) that typesets 35 Wikipedia articles into real PDFs
and measures extraction, chunking, retrieval and "is the answer even in here?" detection on
5,928 questions. The numbers below come from that, and they changed several defaults in the app.

| Retrieval inspector | Cited passage highlighted in the PDF |
|---|---|
| ![inspector](docs/inspector.png) | ![highlight](docs/highlight.png) |

## What it does

- **Layout-aware PDF parsing** (PyMuPDF): removes running headers and page numbers, detects
  headings from font size, reads two-column pages in the right order, re-joins paragraphs and
  hyphenated words split across lines, columns and pages, and pulls ruled tables out as Markdown.
  Optional OCR for scanned pages (Tesseract).
- **Section-aware chunking**: whole paragraphs packed into ~128-word chunks, split on sentence
  boundaries, never across a heading. Every chunk keeps its page range and section title.
- **Hybrid retrieval**: BM25 (sparse matrix, no per-query Python loops) + dense embeddings
  (sentence-transformers, OpenAI or Ollama), fused by a weighted score combination or RRF,
  then an optional cross-encoder reranker.
- **Grounded answers**: the model has to cite `[n]` after each claim. A cheap check then flags
  citations to sources that don't exist and sentences that share little with the source they cite.
- **"Probably not in this document" warning**: if the best passages cover less than ~40% of the
  question's key terms, the answer is flagged. On the benchmark this catches 96% of off-topic
  questions while flagging 5% of answerable ones (section 6 below).
- Follow-up questions are rewritten into standalone ones before searching ("and the score?" → "What
  F1 score did the model reach?"); "compare" questions across several PDFs give each document
  its own slots in the context; summaries are map-reduce over the whole document in reading order.
- Embedding cache on disk, so reopening a PDF doesn't re-embed it (or re-bill you).
- Streamlit UI: chat, page viewer with the cited passage highlighted, summaries, a retrieval
  inspector that shows what BM25 / dense / hybrid each returned, and per-question timings.

## Quick start

```bash
git clone https://github.com/Aranya2801/Chat-with-pdf-using-Advanced-AI.git
cd Chat-with-pdf-using-Advanced-AI
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
copy .env.example .env            # cp on macOS / Linux, then add your OPENAI_API_KEY
streamlit run app.py
```

**Fully local:** install Ollama, `ollama pull llama3.1:8b`, then set `LLM_PROVIDER=ollama` and
`LLM_MODEL=llama3.1:8b` in `.env`. Embeddings and reranking already run locally through
sentence-transformers (first start downloads ~200 MB of models).

**Lightweight install:** skip `sentence-transformers` (it pulls in torch) and set `EMBEDDER=none`
for BM25 only, or `EMBEDDER=openai:text-embedding-3-small`.

**Docker:** `docker compose up --build`, then open http://localhost:8501. With no API key the app
still works; it just shows the best passage instead of a written answer.

Set `PDF_DIR=path/to/folder` to preload every PDF in a folder.

## How it works

```
PDF ─► PyMuPDF spans ─► split blocks on font-size jumps / gaps ─► drop running headers & page numbers
    ─► column-aware reading order ─► merge paragraphs broken by columns/pages ─► headings / paras / tables
    ─► section-aware chunks (page range + section kept)
                                    │
question ─► (rewrite follow-up) ─► BM25 ─┐
                                   dense ─┴► fusion ─► (cross-encoder) ─► top-k ─► LLM with [n] sources
                                                                                 └► citation check, coverage warning
```

| File | |
|---|---|
| `chatpdf/ingest.py` | PDF parsing and chunking |
| `chatpdf/bm25.py`, `embed.py`, `retrieve.py` | sparse / dense / hybrid retrieval, reranker |
| `chatpdf/answer.py`, `llm.py`, `prompts.py` | routing, prompts, streaming, citation check, summaries |
| `chatpdf/viewer.py` | page rendering with highlights |
| `app.py` | Streamlit UI |
| `eval/` | SQuAD-PDF benchmark and analysis |
| `tests/` | 42 tests, no API key or model download needed |

## Research: SQuAD-PDF

**Setup.** SQuAD v2.0 dev has 35 Wikipedia articles, 1,204 paragraphs and 11,873 questions
(5,928 answerable). `eval/build_squad_pdf.py` typesets each article as an A4 PDF with a title,
running header and page numbers, once single-column and once two-column. Everything then goes
through the same code path as an uploaded file. Retrieval is judged by **strict@k** (the answer
string is in a top-k chunk *and* that chunk shares a 6-word run with the gold sentence) and
**budget@300** (the answer is within the first 300 words of retrieved text, i.e. what actually
fits in the prompt, which makes different chunk sizes comparable). "doc" = searching the
question's own PDF, "library" = searching all 35 at once. All intervals are 95% bootstrap CIs, and
comparisons use paired bootstrap tests. Full tables: [`results/README.md`](results/README.md).

### 1. Extraction quietly breaks one paragraph in seven

Share of the 1,204 paragraphs that survive extraction as one contiguous piece of text:

| method | 1 column | 2 columns |
|---|---|---|
| `page.get_text()` | 86.5% | 83.2% |
| `page.get_text(sort=True)` | 86.5% | **2.7%** |
| ours without column ordering | 98.8% | 72.7% |
| **ours** | **98.8%** | **98.8%** |

With plain `get_text()`, every paragraph that crosses a page break gets the footer, page number
and next page's header spliced into the middle of it. `sort=True`, which is often recommended
for messy PDFs, sorts blocks by height and interleaves two columns line by line. The remaining
15 paragraphs (1.2%) are 14 with Chinese characters the typesetting font can't draw and one with
right-to-left Arabic.

In retrieval terms, wrong column order costs 1.5 points of strict@5 (93.0 → 91.5, library,
BM25). That's less than the extraction numbers suggest, because a chunk only needs the
answer's own sentence to be intact.

### 2. Structure-aware chunks beat fixed windows at every size

![chunking](results/figures/chunking.png)

At the same chunk size, packing whole paragraphs and sentences beats a sliding word window by
+0.6 to +2.4 points of budget@300 in all 12 comparisons (all p < 0.05). For a fixed prompt
budget, smaller chunks win: 256-word chunks waste most of the budget on text around the answer.
That's why the default is now 128 words instead of the usual 1000 characters.

### 3. Rank fusion can make hybrid search *worse* than BM25

Library setting, 128-word chunks. Dense = SIF-weighted GloVe (see limitations).

| system | strict@5 | Δ vs BM25 | p |
|---|---|---|---|
| BM25 | 93.0 [92.3, 93.6] | | |
| dense | 63.4 [62.1, 64.6] | −29.6 | <0.001 |
| hybrid, RRF | 84.6 [83.7, 85.5] | **−8.4** | <0.001 |
| hybrid, convex α=0.3 | **93.3** [92.7, 93.9] | +0.4 | 0.05 |
| hybrid, convex α=0.5 | 92.1 [91.5, 92.8] | −0.8 | <0.001 |

RRF only looks at ranks, so a weak retriever gets the same vote as a strong one, and here it
drags BM25 down by 8 points. A weighted sum of normalised scores degrades gracefully as the dense
model gets worse. I switched the app's default to the weighted sum and expose the weight in the UI.
RRF is the usual default in RAG tutorials. These numbers say to check that your dense model is
actually good before using it.

### 4. SQuAD is easy for BM25, and its failures are where dense models should help

![overlap](results/figures/overlap.png)

Splitting questions into thirds by how many of their words appear in the gold paragraph: BM25
gets 99% on the top two thirds and 84% on the low-overlap third. Nearly all of its misses are
paraphrased questions. This is a known bias of SQuAD (annotators wrote questions while looking
at the paragraph), and it's the subset where a trained dense retriever should earn its place.

### 5. Retrieval scores can tell "wrong document" but not "trick question"

![abstention](results/figures/abstention.png)

| negatives | best signal | AUROC | caught at 5% false refusals |
|---|---|---|---|
| answerable question asked against a *different* PDF | idf-weighted term coverage | **0.991** | **96.5%** |
| SQuAD v2 unanswerable (written to look answerable) | BM25 top score | 0.570 | 8.0% |

A simple statistic (what share of the question's idf-weighted terms appear in the top passage)
almost perfectly detects questions about something the document doesn't cover; that's the
warning in the app. On adversarial unanswerable questions every retrieval signal is close to
chance (AUROC 0.52–0.57), because those questions are deliberately about the same paragraph. That
kind of abstention has to come from the reader (the LLM), not the retriever.

### Limitations

- The dense baseline in these tables is GloVe + SIF, not a modern trained retriever. I ran this
  on a CPU machine without HuggingFace access. `NEURAL=1 ./scripts/run_benchmark.sh` (or
  `.\scripts\run_benchmark.ps1 -Neural`) adds bge-small + a MiniLM cross-encoder and writes them
  to `results/retrieval_bge.csv`; findings 3 and 4 are the ones I'd expect to move.
- The PDFs are generated, so they're cleaner than real scans and publisher layouts. Real two-column
  papers with figures, footnotes and equations will be harder.
- Only retrieval is measured. Answer quality (faithfulness, citation precision) needs an LLM judge
  or human labels and is the obvious next step.

### Reproduce

```bash
pip install -r requirements-dev.txt
./scripts/run_benchmark.sh          # Windows: .\scripts\run_benchmark.ps1
```

This downloads SQuAD v2 dev (4 MB) and GloVe (130 MB), builds both PDF sets, runs every
experiment and regenerates `results/`. It takes 20-30 minutes on a laptop CPU.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests build their own PDFs with reportlab (headers, two columns, a table, a paragraph that
crosses a page break, a hyphenated word) and use a toy embedder and a scripted LLM, so they need
no network or API keys. CI runs them on Python 3.10 and 3.12.

## License

MIT
