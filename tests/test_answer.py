from chatpdf.answer import Assistant, check_citations, needs_condense, route
from chatpdf.config import Settings
from chatpdf.ingest import Chunk
from chatpdf.llm import LLM, parse_json
from chatpdf.retrieve import Hit, Retriever


class Scripted(LLM):
    """Returns canned replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def stream(self, messages, **kw):
        self.seen.append(messages)
        reply = self.replies.pop(0) if self.replies else "ok [1]"
        for i in range(0, len(reply), 7):
            yield reply[i : i + 7]


def _hit(text, doc="a.pdf", page=1):
    return Hit(Chunk(id=text[:8], doc=doc, text=text, page_start=page, page_end=page), 1.0)


def test_route():
    assert route("Summarize this paper", 1) == "summary"
    assert route("give me the tl;dr", 1) == "summary"
    assert route("What is the learning rate?", 1) == "qa"
    assert route("Compare the two methods", 2) == "compare"
    assert route("Compare the two methods", 1) == "qa"  # nothing to compare across
    # a long question that merely mentions a summary is still a question
    assert route("In the summary table on page 4, what was the recall of the hybrid model with reranking?", 1) == "qa"


def test_needs_condense():
    h = [{"role": "user", "content": "x"}]
    assert needs_condense("and why?", h)
    assert needs_condense("What did they find about it?", h)
    assert not needs_condense("What dataset was used for evaluation in the paper?", h)
    assert not needs_condense("and why?", [])


def test_check_citations():
    hits = [_hit("BM25 reached a recall of 0.81 on the test set."), _hit("The hybrid retriever reached 0.86.")]
    ans = "BM25 reached a recall of 0.81 [1]. The hybrid retriever reached 0.86 [2]. Dense models are always better [1]. See [5]."
    rep = check_citations(ans, hits)
    assert rep.cited == [1, 2]
    assert rep.invalid == [5]
    assert rep.weak == ["Dense models are always better [1]."]
    assert not rep.ok


def test_parse_json_strips_fences():
    assert parse_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert parse_json('Sure! Here it is: [{"q": 1}]') == [{"q": 1}]


def _assistant(llm, **kw):
    r = Retriever()
    r.add([
        Chunk("1", "paper.pdf", "We trained for 30 epochs with a learning rate of 3e-4.", 2, 2, "Training"),
        Chunk("2", "paper.pdf", "The model reached 91.2 F1 on the held-out set.", 5, 5, "Results"),
        Chunk("3", "other.pdf", "The other report studies crop yields in 2019.", 1, 1),
    ])
    return Assistant(r, llm, Settings(embedder="none", use_reranker=False, **kw))


def _run(gen):
    events = list(gen)
    return events, next(e.data for e in events if e.type == "done")


def test_ask_streams_and_reports():
    llm = Scripted("The learning rate was 3e-4 [1].")
    events, done = _run(_assistant(llm).ask("What learning rate was used?", docs={"paper.pdf"}))
    tokens = "".join(e.data for e in events if e.type == "token")
    assert tokens == done["answer"] == "The learning rate was 3e-4 [1]."
    assert done["hits"][0].chunk.id == "1"
    assert done["citations"].cited == [1]
    prompt = llm.seen[0][-1]["content"]
    assert "[1] paper.pdf, p. 2 - Training" in prompt


def test_followup_is_rewritten_before_search():
    llm = Scripted("What F1 score did the model reach?", "91.2 F1 [1].")
    a = _assistant(llm)
    history = [{"role": "user", "content": "How was it trained?"}, {"role": "assistant", "content": "30 epochs [1]."}]
    _, done = _run(a.ask("and the score?", history, docs={"paper.pdf"}))
    assert done["standalone"] == "What F1 score did the model reach?"
    assert done["hits"][0].chunk.id == "2"


def test_compare_gives_each_doc_a_slot():
    _, done = _run(_assistant(Scripted("x [1]"), top_k=2).ask("Compare what the two documents are about"))
    assert {h.chunk.doc for h in done["hits"]} == {"paper.pdf", "other.pdf"}


def test_summary_reads_document_in_order():
    llm = Scripted("note one", "final summary")
    events, done = _run(_assistant(llm).ask("summarize", docs={"paper.pdf"}))
    assert done["route"] == "summary"
    assert done["answer"] == "final summary"
    map_prompt = llm.seen[0][0]["content"]
    assert map_prompt.index("learning rate") < map_prompt.index("91.2 F1")
    assert "crop yields" not in map_prompt


def test_abstains_below_threshold():
    class LowScore:
        def rerank(self, q, hits):
            for h in hits:
                h.rerank_score = -9.0
            return hits

    a = _assistant(Scripted("should not be called"), abstain_threshold=-5.0)
    a.s.use_reranker = True
    a.retriever.reranker = LowScore()
    _, done = _run(a.ask("What is the capital of Peru?"))
    assert done["abstained"]
    assert a.llm.seen == []


def test_coverage_reported():
    _, on = _run(_assistant(Scripted("x [1]")).ask("What learning rate was used for training?", docs={"paper.pdf"}))
    _, off = _run(_assistant(Scripted("x [1]")).ask("Who won the football world cup?", docs={"paper.pdf"}))
    assert on["coverage"] > 0.6
    assert off["coverage"] < 0.4
