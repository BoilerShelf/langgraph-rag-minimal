"""The feature: one LangGraph StateGraph with four nodes.

    START -> retrieve -> grade_documents --relevant--------------> generate -> END
                 ^               |
                 |               +--weak, rewrites left--> rewrite_query
                 +---------------------------------------------------+
                                 +--weak, no rewrites left--> END (not found)

When the rewrite limit is reached without relevant context the graph ends
without a `generate` step, so no answer is ever written from weak context.
"""

import json
import logging
import re
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.schemas.query import Chunk, Citation
from app.services import prompts
from app.services.retrieval import Retriever

logger = logging.getLogger("app.graph")

NOT_FOUND_MESSAGE = "I could not find an answer to this question in the sample documents."


class RagState(TypedDict, total=False):
    question: str  # the query used for the next search: the user's question, then each rewrite
    original_question: str
    documents: list[Chunk]
    is_relevant: bool
    grading_reason: str
    retry_count: int
    max_retries: int
    generation: str
    citations: list[Citation]
    found: bool


def initial_state(question: str, max_retries: int) -> RagState:
    return RagState(
        question=question,
        original_question=question,
        documents=[],
        is_relevant=False,
        grading_reason="",
        retry_count=0,
        max_retries=max_retries,
        generation="",
        citations=[],
        found=False,
    )


def route_after_grade(state: RagState) -> Literal["generate", "rewrite_query", "not_found"]:
    """The conditional edge. Pure, so it can be tested without a model or a database."""
    if state["is_relevant"]:
        return "generate"
    if state["retry_count"] < state["max_retries"]:
        return "rewrite_query"
    return "not_found"


def parse_grade(raw: str) -> tuple[bool, str]:
    """Read the grader's JSON reply. Anything unreadable counts as not relevant."""
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
        return bool(data["relevant"]), str(data.get("reason", ""))
    except (ValueError, KeyError, TypeError):
        logger.warning("grader reply was not valid JSON")
        return False, "The grader reply could not be read."


def extract_citations(text: str, documents: list[Chunk]) -> tuple[str, list[Citation]]:
    """Keep only [n] markers that point at a retrieved chunk. Remove the others from the text."""
    seen: list[int] = []

    def keep(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= len(documents):
            if n not in seen:
                seen.append(n)
            return match.group(0)
        return ""

    cleaned = re.sub(r"\[(\d+)\]", keep, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    citations = [
        Citation(n=n, source=documents[n - 1].source, text=documents[n - 1].text)
        for n in sorted(seen)
    ]
    return cleaned, citations


def build_graph(retriever: Retriever, model: BaseChatModel):
    async def retrieve(state: RagState) -> RagState:
        return {"documents": await retriever.search(state["question"])}

    async def grade_documents(state: RagState) -> RagState:
        reply = await model.ainvoke(
            [
                SystemMessage(prompts.GRADE_SYSTEM),
                HumanMessage(
                    prompts.format_input(
                        state["original_question"], state["documents"], state["question"]
                    )
                ),
            ]
        )
        relevant, reason = parse_grade(reply.text)
        return {"is_relevant": relevant, "grading_reason": reason}

    async def rewrite_query(state: RagState) -> RagState:
        reply = await model.ainvoke(
            [
                SystemMessage(prompts.REWRITE_SYSTEM),
                HumanMessage(prompts.format_input(state["question"])),
            ]
        )
        new_query = reply.text.strip() or state["question"]
        return {"question": new_query, "retry_count": state["retry_count"] + 1}

    async def generate(state: RagState) -> RagState:
        reply = await model.ainvoke(
            [
                SystemMessage(prompts.GENERATE_SYSTEM),
                HumanMessage(
                    prompts.format_input(
                        state["original_question"], state["documents"], state["question"]
                    )
                ),
            ]
        )
        text, citations = extract_citations(reply.text, state["documents"])
        return {"generation": text, "citations": citations, "found": True}

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query", "not_found": END},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile()
