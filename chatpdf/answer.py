from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from . import prompts
from .config import Settings
from .ingest import Chunk, split_sentences
from .llm import LLM
from .retrieve import Hit, Retriever
from .text import tokenize

_SUMMARY = re.compile(r"\b(summar(y|ise|ize)|overview|tl;?dr|gist|key (points|takeaways)|what is (this|the) (document|paper|pdf|report) about)\b", re.I)
_COMPARE = re.compile(r"\b(compare|comparison|differ(ence|ent)?|versus|vs\.?|contrast|both)\b", re.I)
_FOLLOWUP = re.compile(r"^(and|but|so|also|what about|how about|why|then)\b|\b(it|its|they|them|their|this|that|these|those|he|she|the (former|latter))\b", re.I)
_CITE = re.compile(r"\[(\d{1,2})\]")


def route(question: str, n_docs: int) -> str:
    if _SUMMARY.search(question) and len(question.split()) <= 14:
        return "summary"
    if n_docs > 1 and _COMPARE.search(question):
        return "compare"
    return "qa"


def needs_condense(question: str, history: list[dict]) -> bool:
    return bool(history) and (len(question.split()) <= 6 or bool(_FOLLOWUP.search(question)))


@dataclass
class CitationReport:
    cited: list[int] = field(default_factory=list)  # 1-based source numbers actually used
    invalid: list[int] = field(default_factory=list)  # numbers that don't exist
    weak: list[str] = field(default_factory=list)  # cited sentences with little overlap with their source
    uncited: list[str] = field(default_factory=list)  # longer sentences with no citation at all

    @property
    def ok(self):
        return not self.invalid and not self.weak


def check_citations(answer: str, hits: list[Hit], min_support: float = 0.5) -> CitationReport:
    """Cheap, model-free groundedness check.

    For each sentence that cites [n], measure what fraction of its content words
    appear in source n. It can't catch a fluent paraphrase that changes the
    meaning, but it does catch the common failure where the model cites [1] for
    something it made up or pulled from a different source.
    """
    rep = CitationReport()
    n = len(hits)
    src_toks = [set(tokenize(h.chunk.text)) for h in hits]
    for sent in split_sentences(answer.replace("\n", " ")):
        nums = [int(x) for x in _CITE.findall(sent)]
        body = _CITE.sub("", sent)
        toks = [t for t in tokenize(body) if not t.isdigit() or len(t) > 1]
        if not nums:
            if len(toks) >= 8:
                rep.uncited.append(sent.strip())
            continue
        valid = [x for x in nums if 1 <= x <= n]
        rep.invalid.extend(x for x in nums if not 1 <= x <= n)
        rep.cited.extend(x for x in valid if x not in rep.cited)
        if valid and toks:
            pool = set().union(*(src_toks[x - 1] for x in valid))
            support = sum(t in pool for t in toks) / len(toks)
            if support < min_support:
                rep.weak.append(sent.strip())
    rep.cited.sort()
    return rep


def format_sources(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        head = f"[{i}] {c.doc}, {c.pages}" + (f" - {c.section}" if c.section else "")
        parts.append(f"{head}\n{c.text}")
    return "\n\n".join(parts)


@dataclass
class Event:
    type: str  # status | sources | token | done
    data: object = None


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings | None = None):
        self.retriever = retriever
        self.llm = llm
        self.s = settings or Settings()

    def docs(self) -> list[str]:
        seen = []
        for c in self.retriever.chunks:
            if c.doc not in seen:
                seen.append(c.doc)
        return seen

    def _search(self, q, k=None, docs=None):
        s = self.s
        return self.retriever.search(
            q, k=k or s.top_k, mode=s.retrieval_mode, fusion=s.fusion, alpha=s.alpha,
            candidates=s.candidates, rerank=s.use_reranker, docs=docs,
        )

    def condense(self, question: str, history: list[dict]) -> str:
        if not self.llm.real:
            return question
        turns = history[-2 * self.s.history_turns :]
        h = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in turns)
        try:
            out = self.llm.complete([{"role": "user", "content": prompts.CONDENSE.format(history=h, question=question)}],
                                    temperature=0.0, max_tokens=80).strip().strip('"')
            return out if 3 <= len(out.split()) <= 60 else question
        except Exception:
            return question

    def ask(self, question: str, history: list[dict] | None = None, docs: set[str] | None = None) -> Iterator[Event]:
        history = history or []
        t0 = time.perf_counter()
        all_docs = self.docs()
        mode = route(question, len(docs or all_docs))

        if mode == "summary":
            target = sorted(docs)[0] if docs else all_docs[0] if len(all_docs) == 1 else None
            if target:
                yield from self.summarize(target)
                return
            mode = "qa"  # several docs and no selection - fall back to normal QA

        standalone = question
        if needs_condense(question, history):
            yield Event("status", "Rewriting follow-up question")
            standalone = self.condense(question, history)

        yield Event("status", "Searching")
        if mode == "compare":
            # make sure every document gets a voice, otherwise one doc tends to take all k slots
            targets = sorted(docs) if docs else all_docs
            per = max(2, self.s.top_k // len(targets))
            hits = [h for d in targets for h in self._search(standalone, k=per, docs={d})]
        else:
            hits = self._search(standalone, docs=docs)
        t_ret = time.perf_counter() - t0
        yield Event("sources", hits)
        cov = max((self.retriever.coverage(standalone, h.chunk) for h in hits[:3]), default=0.0)

        top = hits[0].rerank_score if hits and hits[0].rerank_score is not None else None
        if not hits or (self.s.abstain_threshold and top is not None and top < self.s.abstain_threshold):
            msg = "I couldn't find anything in the uploaded documents that answers this."
            yield Event("token", msg)
            yield Event("done", {"answer": msg, "hits": hits, "route": mode, "standalone": standalone,
                                 "abstained": True, "citations": CitationReport(), "coverage": cov,
                                 "timing": {"retrieval_s": t_ret, "total_s": time.perf_counter() - t0}})
            return

        messages = [{"role": "system", "content": prompts.ANSWER_SYSTEM}]
        for m in history[-2 * self.s.history_turns :]:
            messages.append({"role": m["role"], "content": m["content"][:1500]})
        messages.append({"role": "user", "content": prompts.ANSWER_USER.format(sources=format_sources(hits), question=standalone)})

        yield Event("status", "Writing answer")
        answer, t_first = [], None
        for tok in self.llm.stream(messages):
            if t_first is None:
                t_first = time.perf_counter() - t0
            answer.append(tok)
            yield Event("token", tok)
        text = "".join(answer)
        yield Event("done", {
            "answer": text, "hits": hits, "route": mode, "standalone": standalone, "abstained": False,
            "citations": check_citations(text, hits), "coverage": cov,
            "timing": {"retrieval_s": t_ret, "first_token_s": t_first, "total_s": time.perf_counter() - t0},
        })

    # ---------------------------------------------------------------- summaries

    def summarize(self, doc: str, style: str = "overview", group_words: int = 1200) -> Iterator[Event]:
        """Map-reduce over the whole document in reading order.

        The previous version picked 20 chunks by similarity to the string
        "main content overview introduction conclusion", which mostly returned
        the intro and the conclusion and skipped everything in between.
        """
        chunks = [c for c in self.retriever.chunks if c.doc == doc]
        groups, cur, n = [], [], 0
        for c in chunks:
            cur.append(c)
            n += len(c.text.split())
            if n >= group_words:
                groups.append(cur)
                cur, n = [], 0
        if cur:
            groups.append(cur)

        notes = []
        for i, g in enumerate(groups, 1):
            yield Event("status", f"Reading part {i}/{len(groups)}")
            pages = _page_span(g)
            text = "\n\n".join(c.text for c in g)
            note = self.llm.complete([{"role": "user", "content": prompts.SUMMARY_MAP.format(doc=doc, pages=pages, text=text)}],
                                     temperature=0.0, max_tokens=300)
            notes.append(f"({pages}) {note.strip()}")

        yield Event("status", "Combining")
        sys = prompts.SUMMARY_REDUCE.get(style, prompts.SUMMARY_REDUCE["overview"])
        msgs = [{"role": "system", "content": sys},
                {"role": "user", "content": prompts.SUMMARY_REDUCE_USER.format(doc=doc, notes="\n\n".join(notes))}]
        out = []
        for tok in self.llm.stream(msgs):
            out.append(tok)
            yield Event("token", tok)
        yield Event("done", {"answer": "".join(out), "hits": [], "route": "summary", "standalone": None,
                             "abstained": False, "citations": CitationReport(), "timing": {}})


def _page_span(chunks: list[Chunk]) -> str:
    a = min(c.page_start for c in chunks)
    b = max(c.page_end for c in chunks)
    return f"p. {a}" if a == b else f"pp. {a}-{b}"
