"""The three sample questions, end to end: fake model, fake embedder, real Qdrant."""

import httpx
import pytest

from tests.conftest import Q_DIRECT, Q_NOT_FOUND, Q_REWRITE, ask, make_app, node_order


async def test_direct_question_answers_on_first_attempt(client):
    events = await ask(client, Q_DIRECT)
    assert node_order(events) == ["retrieve", "grade_documents", "generate"]
    answer = dict(events)["answer"]
    assert answer["found"] is True and answer["attempts"] == 1
    assert "3 to 5 working days" in answer["text"]
    assert events[0] == ("start", {"provider": "fake", "model": "fake-chat"})
    assert events[-1] == ("end", {"status": "completed"})


async def test_rewrite_question_answers_after_one_rewrite(client):
    events = await ask(client, Q_REWRITE)
    assert node_order(events) == [
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "retrieve",
        "grade_documents",
        "generate",
    ]
    steps = [d for n, d in events if n == "step"]
    assert [s["attempt"] for s in steps] == [1, 1, 1, 2, 2, 2]
    assert steps[1]["relevant"] is False and steps[4]["relevant"] is True
    assert steps[2]["query"] == steps[3]["query"] != Q_REWRITE  # the second search used the rewrite
    answer = dict(events)["answer"]
    assert answer["found"] is True and answer["attempts"] == 2
    assert "30 days written notice" in answer["text"]


@pytest.mark.parametrize("limit", [0, 1, 2, 3])
async def test_unanswerable_question_stops_at_the_limit(settings, limit):
    app = make_app(settings.model_copy(update={"max_retries": limit}))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        events = await ask(c, Q_NOT_FOUND)
    assert node_order(events).count("rewrite_query") == limit
    assert node_order(events).count("retrieve") == limit + 1
    assert "generate" not in node_order(events)  # nothing is written from weak context
    answer = dict(events)["answer"]
    assert (
        answer["found"] is False and answer["citations"] == [] and answer["attempts"] == limit + 1
    )
    assert events[-1] == ("end", {"status": "completed"})


async def test_answer_citations_match_the_retrieved_chunks(client):
    events = await ask(client, Q_REWRITE)
    answer = dict(events)["answer"]
    assert [c["n"] for c in answer["citations"]] == [1]
    assert answer["citations"][0]["source"] == "contract.txt"
    assert "terminate" in answer["citations"][0]["text"]
    assert "[1]" in answer["text"]


async def test_steps_in_the_log_match_the_events(client, caplog):
    caplog.set_level("INFO", logger="app.stream")
    events = await ask(client, Q_REWRITE)
    logged = [
        r.getMessage().split()[1].removeprefix("node=")
        for r in caplog.records
        if "step node=" in r.getMessage()
    ]
    assert logged == node_order(events)


async def test_sample_documents_are_loaded_once(settings):
    for _ in range(2):  # a second start finds the collection filled and loads nothing
        app = make_app(settings)
        async with app.router.lifespan_context(app):
            count = (
                await app.state.retriever.client.count(settings.qdrant_collection, exact=True)
            ).count
    assert count == 10


async def test_a_filled_collection_is_not_loaded_again(settings):
    own = settings.model_copy(update={"qdrant_collection": settings.qdrant_collection + "_reload"})
    app = make_app(own)
    async with app.router.lifespan_context(app):
        client = app.state.retriever.client
        point = (await client.scroll(own.qdrant_collection, limit=1))[0][0]
        await client.set_payload(
            own.qdrant_collection, payload={"text": "EDITED"}, points=[point.id], wait=True
        )
    app = make_app(own)
    async with app.router.lifespan_context(app):  # second start: the collection is not empty
        stored = await app.state.retriever.client.retrieve(own.qdrant_collection, ids=[point.id])
    assert stored[0].payload["text"] == "EDITED"
