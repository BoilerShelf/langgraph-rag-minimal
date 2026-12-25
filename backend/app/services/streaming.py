"""Run the graph and turn each finished node into one SSE event."""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from app.services.graph import NOT_FOUND_MESSAGE, RagState, initial_state

logger = logging.getLogger("app.stream")


def sse_event(event: str, data: dict[str, Any]) -> str:
    """One SSE frame. json.dumps escapes line breaks, so data is always a single line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunks_summary(count: int) -> str:
    return f"{count} chunk" if count == 1 else f"{count} chunks"


def step_data(node: str, state: RagState) -> dict[str, Any]:
    """The `step` payload for a node that just finished. `state` already includes its update."""
    retries = state["retry_count"]
    if node == "retrieve":
        return {
            "node": node,
            "attempt": retries + 1,
            "summary": _chunks_summary(len(state["documents"])),
            "query": state["question"],
        }
    if node == "grade_documents":
        return {
            "node": node,
            "attempt": retries + 1,
            "relevant": state["is_relevant"],
            "reason": state["grading_reason"],
        }
    if node == "rewrite_query":
        # retry_count was already raised by this node, so it is the attempt that just failed
        return {"node": node, "attempt": retries, "query": state["question"]}
    count = len(state["citations"])
    return {
        "node": node,
        "attempt": retries + 1,
        "summary": f"{count} citation" if count == 1 else f"{count} citations",
    }


def answer_data(state: RagState) -> dict[str, Any]:
    if state["found"]:
        text = state["generation"]
        citations = [c.model_dump() for c in state["citations"]]
    else:
        text, citations = NOT_FOUND_MESSAGE, []
    return {
        "text": text,
        "found": state["found"],
        "attempts": state["retry_count"] + 1,
        "citations": citations,
    }


async def stream_query(
    graph, question: str, *, provider: str, model_name: str, max_retries: int
) -> AsyncIterator[str]:
    """Always ends with `end`, also when a node raises."""
    state = initial_state(question, max_retries)  # our own copy, rebuilt from each node's update
    finished = False
    try:
        yield sse_event("start", {"provider": provider, "model": model_name})
        async for update in graph.astream(
            initial_state(question, max_retries), stream_mode="updates"
        ):
            for node, changes in update.items():
                state.update(changes)
                data = step_data(node, state)
                logger.info("step node=%s attempt=%s", node, data["attempt"])
                yield sse_event("step", data)
        yield sse_event("answer", answer_data(state))
        yield sse_event("end", {"status": "completed"})
        finished = True
    except Exception:  # a node failed: report it as events, never as a broken connection
        logger.exception("query failed")
        yield sse_event("error", {"code": "QUERY_FAILED", "message": "The query failed."})
        yield sse_event("end", {"status": "failed"})
        finished = True
    finally:
        if not finished:  # the client left, or the task was cancelled
            logger.info("run cancelled")
