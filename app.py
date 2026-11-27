"""Streamlit front end.  Run with:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace

import pandas as pd
import streamlit as st

from chatpdf.answer import Assistant
from chatpdf.config import Settings
from chatpdf.embed import make_embedder
from chatpdf.ingest import load_pdf
from chatpdf.llm import EchoLLM, make_llm
from chatpdf.retrieve import CrossEncoderReranker, Retriever
from chatpdf.viewer import page_count, render_page

st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="wide")


# ----------------------------------------------------------------- resources

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(spec: str, ollama_url: str):
    return make_embedder(spec, ollama_url)


@st.cache_resource(show_spinner="Loading reranker...")
def get_reranker(name: str):
    return CrossEncoderReranker(name)


def state():
    ss = st.session_state
    if "settings" not in ss:
        ss.settings = Settings()
        ss.files = {}  # name -> bytes
        ss.parsed = {}  # name -> ParsedDoc
        ss.retriever = None
        ss.index_key = None
        ss.messages = []
        ss.view = None  # (doc, page, highlight text)
        ss.log = []  # per-question timings for the stats tab
        # PDF_DIR=some/folder preloads every PDF in it (handy for a fixed set of papers)
        folder = os.getenv("PDF_DIR")
        if folder and os.path.isdir(folder):
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith(".pdf"):
                    with open(os.path.join(folder, fn), "rb") as f:
                        ss.files[fn] = f.read()
    return ss


ss = state()


# ----------------------------------------------------------------- sidebar

def sidebar():
    s: Settings = ss.settings
    st.sidebar.header("Documents")
    ups = st.sidebar.file_uploader("PDF files", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    for f in ups or []:
        if f.name not in ss.files:
            ss.files[f.name] = f.getvalue()

    if ss.files:
        for name in list(ss.files):
            c1, c2 = st.sidebar.columns([5, 1])
            info = ss.parsed.get(name)
            c1.caption(f"**{name}**" + (f" - {info.n_pages} pages" if info else ""))
            if c2.button("", icon=":material/close:", key=f"rm_{name}", help="Remove", type="tertiary"):
                ss.files.pop(name)
                ss.parsed.pop(name, None)
                if ss.retriever is not None:
                    ss.retriever.remove_doc(name)
                st.rerun()

    with st.sidebar.expander("Model", expanded=False):
        provider = st.selectbox("LLM backend", ["openai", "ollama"], index=["openai", "ollama"].index(s.llm_provider)
                                if s.llm_provider in ("openai", "ollama") else 0)
        default_model = s.llm_model if provider == s.llm_provider else ("gpt-4o-mini" if provider == "openai" else "llama3.1:8b")
        model = st.text_input("Model", default_model)
        temperature = st.slider("Temperature", 0.0, 1.0, s.temperature, 0.05)
        embedder = st.text_input("Embedder", s.embedder,
                                 help="sbert:<hf model>, openai:<model>, ollama:<model>, or none for BM25 only")

    with st.sidebar.expander("Retrieval", expanded=False):
        mode = st.radio("Mode", ["hybrid", "bm25", "dense"], index=["hybrid", "bm25", "dense"].index(s.retrieval_mode), horizontal=True)
        fusion = st.radio("Fusion", ["convex", "rrf"], index=0 if s.fusion == "convex" else 1, horizontal=True,
                          help="See results/README section on fusion: convex with a low dense weight was more robust in my runs")
        alpha = st.slider("Dense weight (convex)", 0.0, 1.0, s.alpha, 0.1)
        top_k = st.slider("Passages per answer", 2, 12, s.top_k)
        use_rr = st.toggle("Cross-encoder rerank", s.use_reranker)
        size = st.select_slider("Chunk size (words)", [64, 128, 200, 256, 384, 512], value=s.chunk_size)

    ss.settings = replace(s, llm_provider=provider, llm_model=model, temperature=temperature, embedder=embedder,
                          retrieval_mode=mode, fusion=fusion, alpha=alpha, top_k=top_k, use_reranker=use_rr,
                          chunk_size=size, chunk_overlap=size // 5)

    if ss.messages and st.sidebar.button("Clear chat", width="stretch"):
        ss.messages = []
        st.rerun()


# ----------------------------------------------------------------- indexing

def ensure_index():
    """(Re)build the index when the files or the index-relevant settings change."""
    s: Settings = ss.settings
    key = hashlib.sha1(repr((sorted(ss.files), s.embedder, s.chunk_size)).encode()).hexdigest()
    if not ss.files or key == ss.index_key:
        return

    emb = None
    if s.embedder != "none":
        try:
            emb = get_embedder(s.embedder, s.ollama_url)
        except Exception as e:  # missing package, no network, bad name...
            st.warning(f"Couldn't load embedder `{s.embedder}` ({e}). Falling back to BM25 only.")
    rr = None
    if s.use_reranker:
        try:
            rr = get_reranker(s.reranker)
        except Exception as e:
            st.warning(f"Reranker not available ({e}); continuing without it.")

    r = Retriever(embedder=emb, reranker=rr, cache_dir=s.cache_dir)
    prog = st.progress(0.0, "Reading PDFs")
    for i, (name, data) in enumerate(ss.files.items(), 1):
        prog.progress(i / (len(ss.files) + 1), f"Reading {name}")
        try:
            parsed, chunks = load_pdf(data, name, size=s.chunk_size, overlap=s.chunk_overlap, tables=True, ocr=True)
        except Exception as e:
            st.error(f"{name}: couldn't read this PDF ({e})")
            continue
        if not chunks:
            st.warning(f"{name}: no text found. If it's a scan, install Tesseract for OCR.")
        ss.parsed[name] = parsed
        prog.progress(i / (len(ss.files) + 1), f"Indexing {name} ({len(chunks)} chunks)")
        r.add(chunks)
    prog.empty()
    ss.retriever = r
    ss.index_key = key


def get_llm():
    s: Settings = ss.settings
    if s.llm_provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        return EchoLLM()
    try:
        return make_llm(s.llm_provider, s.llm_model, s.temperature, s.ollama_url)
    except Exception as e:
        st.warning(f"LLM backend unavailable ({e}). Showing retrieved passages only.")
        return EchoLLM()


# ----------------------------------------------------------------- chat tab

def _open_in_viewer(c):
    ss.view = (c.doc, c.page_start, c.text)
    ss["tab"] = "Documents"


def show_sources(hits, key_prefix):
    for i, h in enumerate(hits, 1):
        c = h.chunk
        label = f"[{i}] {c.doc} · {c.pages}" + (f" · {c.section}" if c.section else "")
        with st.expander(label):
            st.write(c.text if len(c.text) < 1500 else c.text[:1500] + " ...")
            st.button("Show in PDF", key=f"{key_prefix}_{i}", on_click=_open_in_viewer, args=(c,))


def show_message_meta(m, idx):
    d = m.get("done") or {}
    rep = d.get("citations")
    if rep is not None and (rep.invalid or rep.weak):
        notes = []
        if rep.invalid:
            notes.append(f"cites source(s) {sorted(set(rep.invalid))} that don't exist")
        if rep.weak:
            notes.append(f"{len(rep.weak)} sentence(s) have little overlap with the source they cite")
        st.caption("⚠️ Check this answer: " + "; ".join(notes))
    cov = d.get("coverage")
    if cov is not None and cov < ss.settings.coverage_warn and not d.get("abstained"):
        st.caption(f"⚠️ The best passages only cover {cov:.0%} of the key terms in your question, "
                   "so the answer may not be in these documents.")
    t = d.get("timing") or {}
    bits = [d.get("route", "")]
    if d.get("standalone") and d["standalone"] != m.get("question"):
        bits.append(f'searched for: "{d["standalone"]}"')
    if t.get("total_s"):
        bits.append(f"{t['total_s']:.1f}s")
    st.caption(" · ".join(b for b in bits if b))
    if d.get("hits"):
        show_sources(d["hits"], f"src{idx}")


def chat_tab(assistant: Assistant | None):
    for idx, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                show_message_meta(m, idx)

    if assistant is None:
        st.info("Upload one or more PDFs in the sidebar to start.")
        return
    if isinstance(assistant.llm, EchoLLM):
        st.caption("No LLM configured (set OPENAI_API_KEY or switch to Ollama). Answers will just show the best passage.")

    doc_names = assistant.docs()
    scope = None
    if len(doc_names) > 1:
        picked = st.multiselect("Ask about", doc_names, default=doc_names, label_visibility="collapsed")
        scope = set(picked) if picked and len(picked) < len(doc_names) else None

    q = st.chat_input("Ask something about your documents")
    if not q:
        return
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        status = st.empty()
        box = st.empty()
        text, done = "", {}
        try:
            for ev in assistant.ask(q, history, docs=scope):
                if ev.type == "status":
                    status.caption(ev.data + "...")
                elif ev.type == "token":
                    text += ev.data
                    box.markdown(text + "▌")
                elif ev.type == "done":
                    done = ev.data
        except Exception as e:
            text = f"Something went wrong: `{e}`"
        status.empty()
        box.markdown(text)
    ss.messages.append({"role": "assistant", "content": text, "done": done, "question": q})
    if done.get("timing"):
        ss.log.append({"question": q, "route": done.get("route"), "passages": len(done.get("hits") or []),
                       **{k: round(v, 2) for k, v in done["timing"].items() if v is not None}})
    st.rerun()


# ----------------------------------------------------------------- other tabs

def documents_tab():
    if not ss.files:
        st.info("No documents yet.")
        return
    names = list(ss.files)
    doc0, page0, hl = ss.view if ss.view and ss.view[0] in ss.files else (names[0], 1, None)
    c1, c2 = st.columns([3, 1])
    doc = c1.selectbox("Document", names, index=names.index(doc0))
    n = page_count(ss.files[doc])
    page = c2.number_input("Page", 1, n, value=min(page0, n) if doc == doc0 else 1)
    st.image(render_page(ss.files[doc], int(page), hl if (doc == doc0 and page == page0) else None), width="stretch")


def summary_tab(assistant: Assistant | None):
    if assistant is None:
        st.info("Upload a PDF first.")
        return
    c1, c2 = st.columns([3, 2])
    doc = c1.selectbox("Document", assistant.docs(), key="sum_doc")
    style = c2.selectbox("Style", ["overview", "key points", "study notes"])
    if st.button("Summarise", type="primary"):
        box, status, out = st.empty(), st.empty(), ""
        for ev in assistant.summarize(doc, style):
            if ev.type == "status":
                status.caption(ev.data)
            elif ev.type == "token":
                out += ev.data
                box.markdown(out + "▌")
        status.empty()
        box.markdown(out)
        st.download_button("Download .md", out, file_name=f"{doc.rsplit('.', 1)[0]}_{style.replace(' ', '_')}.md")


def inspector_tab(assistant: Assistant | None):
    """Shows why a passage was retrieved. Mostly for me while tuning, but handy."""
    if assistant is None:
        st.info("Upload a PDF first.")
        return
    q = st.text_input("Query", placeholder="type a question to see what each retriever returns")
    if not q:
        return
    s = ss.settings
    r = assistant.retriever
    for mode in ["bm25", "dense", "hybrid"]:
        if mode != "bm25" and r.E is None:
            st.caption(f"{mode}: no embedder loaded")
            continue
        hits = r.search(q, k=s.top_k, mode=mode, fusion=s.fusion, alpha=s.alpha, rerank=False)
        st.markdown(f"**{mode}**" + (f" ({s.fusion}, dense weight {s.alpha})" if mode == "hybrid" else ""))
        st.dataframe(pd.DataFrame([{"score": round(h.score, 3), "where": f"{h.chunk.doc} {h.chunk.pages}",
                                    "text": h.chunk.text[:220]} for h in hits]), hide_index=True, width="stretch",
                     column_config={"text": st.column_config.TextColumn(width="large")})
    if r.reranker is not None:
        st.markdown("**hybrid + rerank**")
        hits = r.search(q, k=s.top_k, mode="hybrid", fusion=s.fusion, alpha=s.alpha, rerank=True)
        st.dataframe(pd.DataFrame([{"rerank": round(h.rerank_score, 2), "bm25 rank": h.bm25_rank, "dense rank": h.dense_rank,
                                    "where": f"{h.chunk.doc} {h.chunk.pages}", "text": h.chunk.text[:160]} for h in hits]),
                     hide_index=True, width="stretch")


def stats_tab():
    if ss.retriever is not None:
        r = ss.retriever
        c = st.columns(4)
        c[0].metric("Documents", len(ss.parsed))
        c[1].metric("Pages", sum(p.n_pages for p in ss.parsed.values()))
        c[2].metric("Chunks", len(r))
        c[3].metric("Tables found", sum(ch.kind == "table" for ch in r.chunks))
    if ss.log:
        df = pd.DataFrame(ss.log)
        st.dataframe(df, hide_index=True, width="stretch")
        if "total_s" in df:
            st.line_chart(df[[c for c in ("retrieval_s", "first_token_s", "total_s") if c in df]])
    else:
        st.caption("Timings show up here after you ask something.")


# ----------------------------------------------------------------- main

sidebar()
ensure_index()
assistant = Assistant(ss.retriever, get_llm(), ss.settings) if ss.retriever is not None and len(ss.retriever) else None

st.title("Chat with PDF")
TABS = ["Chat", "Documents", "Summary", "Retrieval inspector", "Stats"]
try:
    # stateful tabs (newer Streamlit): stay on the current tab across reruns
    tabs = st.tabs(TABS, key="tab", on_change="rerun")
except TypeError:
    tabs = st.tabs(TABS)
with tabs[0]:
    chat_tab(assistant)
with tabs[1]:
    documents_tab()
with tabs[2]:
    summary_tab(assistant)
with tabs[3]:
    inspector_tab(assistant)
with tabs[4]:
    stats_tab()
