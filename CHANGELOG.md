# Changelog

## 0.3.0

Rewrite. The previous version didn't start: `app.py` imported `src.agents.*`, `src.utils.*`
etc., but all files sat in the repo root, so every import failed. Beyond that:

- "Hybrid BM25 + dense" retrieval never used BM25; RRF was run over a single ranked list.
  Now there's a real sparse BM25 index, dense search, RRF or weighted fusion, and a reranker.
- The cross-encoder was re-loaded from disk on every question. Now it's loaded once.
- Streaming was simulated (the full answer was split on spaces and replayed with `sleep`).
  Now OpenAI and Ollama tokens are streamed as they arrive.
- Summaries were built from 20 chunks picked by similarity to the string "main content overview
  introduction conclusion". Now it's map-reduce over the whole document in reading order.
- The PDF viewer never displayed the PDF. Now pages are rendered with the cited passage highlighted.
- Text extraction kept running headers and page numbers inside paragraphs and had no idea about
  columns (see results: 86% / 2.7% of paragraphs intact vs 98.8% now).
- `text-embedding-3-large` was hard-coded with `dimensions=3072`, which broke any other model.
- Dockerfile installed packages into `/root/.local` and then ran as a non-root user that couldn't
  read them; the health check used `curl`, which wasn't installed. CI pointed at `src/` and
  lived in the repo root instead of `.github/workflows/`.
- The benchmark table in the README and the notebook were hard-coded numbers, not measurements.
  Replaced with the SQuAD-PDF benchmark (`eval/`), and every number in the README now comes from it.
- Removed features that only existed in the README (Pinecone, "Tree of Thought",
  self-consistency voting, spaCy pipeline).

Added: Ollama support, follow-up question rewriting, per-document slots for comparison
questions, citation checking, an off-topic warning, an embedding cache, OCR fallback, table
extraction, a retrieval inspector, and 42 tests.
