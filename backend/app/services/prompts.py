"""The three prompts, and the layout of the text sent with them.

`parse_documents` reads the same layout back. The tests' fake model uses it to recognise
a call, so the nodes never ask which provider they use.
"""

import re

from app.schemas.query import Chunk

GRADE_SYSTEM = (
    "You grade retrieved text for a question. Decide whether the documents contain what is needed "
    "to answer the question. Reply with JSON only: "
    '{"relevant": true or false, "reason": "one short sentence"}.'
)
REWRITE_SYSTEM = (
    "You rewrite a search query that returned weak results. "
    "Use other words that the documents might use. "
    "Reply with the new query only."
)
GENERATE_SYSTEM = (
    "Answer the question using only the numbered documents. "
    "Cite each fact inline as [1], [2] using the "
    "document numbers. If the documents do not answer the question, say so."
)


def format_documents(documents: list[Chunk]) -> str:
    return "\n".join(
        f"[{i}] ({d.source}) {' '.join(d.text.split())}" for i, d in enumerate(documents, 1)
    )


def format_input(
    question: str, documents: list[Chunk] | None = None, query: str | None = None
) -> str:
    """`question` is what the user asked. `query` is the search text, when a rewrite changed it."""
    text = f"QUESTION: {question}"
    if query is not None and query != question:
        text += f"\nSEARCH QUERY: {query}"
    if documents is not None:
        text += f"\n\nDOCUMENTS:\n{format_documents(documents)}"
    return text


def parse_question(human_text: str) -> tuple[str, str]:
    """Return (question, search query). The two are equal unless a rewrite changed the query."""
    head = human_text.split("\n\nDOCUMENTS:")[0]
    match = re.match(r"QUESTION: (.*?)(?:\nSEARCH QUERY: (.*))?$", head, re.S)
    if not match:
        return head.strip(), head.strip()
    question = match.group(1).strip()
    return question, (match.group(2) or question).strip()


def parse_documents(human_text: str) -> list[tuple[int, str, str]]:
    """Return (number, source, text) for each document in a prompt built by `format_input`."""
    _, _, block = human_text.partition("DOCUMENTS:\n")
    return [
        (int(n), src, txt) for n, src, txt in re.findall(r"^\[(\d+)\] \((.+?)\) (.*)$", block, re.M)
    ]
