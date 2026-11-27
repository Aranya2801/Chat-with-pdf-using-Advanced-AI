ANSWER_SYSTEM = """You answer questions about the user's documents using only the numbered sources provided.

Rules:
- Every factual sentence must end with the source number(s) it came from, like [2] or [1][3].
- If the sources don't contain the answer, say so plainly. Don't fill gaps from general knowledge.
- Quote numbers, names and definitions exactly as they appear in the sources.
- Keep it as short as the question allows. Use a list only when the answer is a list."""

ANSWER_USER = """Sources:
{sources}

Question: {question}"""

CONDENSE = """Rewrite the last user message as a standalone question that can be understood without the conversation. Keep names and numbers. If it is already standalone, return it unchanged. Reply with the question only.

Conversation:
{history}

Last message: {question}

Standalone question:"""

SUMMARY_MAP = """Summarise this part of "{doc}" ({pages}) in 3-5 sentences. Keep concrete facts: numbers, names, results, definitions. No preamble.

{text}"""

SUMMARY_REDUCE = {
    "overview": "Write a summary of the document from these section notes: one short paragraph on what it is about, then the main points as bullets. Keep the page references in brackets.",
    "key points": "Turn these notes into 6-10 bullet points covering the most important facts and findings. Keep the page references in brackets.",
    "study notes": "Turn these notes into study notes: key terms with one-line definitions, then the main ideas, then 5 self-test questions (answers at the end). Keep the page references.",
}

SUMMARY_REDUCE_USER = """Document: {doc}

Section notes:
{notes}"""
