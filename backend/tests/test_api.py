"""Routes, errors, health and failure handling."""

import logging

import httpx
import pytest

from app.routers.query import get_model
from app.services.graph import build_graph
from app.services.streaming import stream_query
from tests.conftest import Q_DIRECT, Q_REWRITE, ask, node_order, parse_events
from tests.fakes import FakeChatModel


class BrokenRetriever:
    async def search(self, query: str):
        raise RuntimeError("qdrant exploded")

    async def ping(self) -> bool:
        return False


async def test_stream_ends_with_end_when_a_node_raises(client, app):
    app.state.retriever = BrokenRetriever()
    response = await client.post("/api/v1/query/stream", json={"question": Q_DIRECT})
    events = parse_events(response.text)
    assert [n for n, _ in events] == ["start", "error", "end"]
    assert events[1][1]["code"] == "QUERY_FAILED"
    assert "exploded" not in response.text  # details stay in the server log
    assert events[-1] == ("end", {"status": "failed"})


async def test_stream_ends_with_end_when_the_model_raises(client, app, monkeypatch):
    from tests import fakes

    def boom(*_a, **_k):
        raise RuntimeError("model down")

    monkeypatch.setattr(fakes, "grade", boom)
    events = await ask(client, Q_DIRECT)
    assert events[-1] == ("end", {"status": "failed"})
    assert ("retrieve" in node_order(events)) and events[-2][0] == "error"


async def test_response_headers(client):
    response = await client.post("/api/v1/query/stream", json={"question": Q_DIRECT})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


@pytest.mark.parametrize(
    "body", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 1001}, {"question": 5}]
)
async def test_invalid_question_is_422_in_the_error_shape(client, body):
    response = await client.post("/api/v1/query/stream", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR" and "fields" in error["details"]
    assert "event:" not in response.text  # refused before any stream starts


async def test_question_of_1000_characters_is_accepted(client):
    events = await ask(client, "delivery " * 111 + "x")  # 1000 characters
    assert events[-1][0] == "end"


async def test_openai_without_key_is_400_before_any_stream(app, settings, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app.dependency_overrides.pop(get_model)
    app.state.settings = settings.model_copy(update={"model_provider": "openai"})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/api/v1/query/stream", json={"question": Q_DIRECT})
        assert r.status_code == 400 and r.json()["error"]["code"] == "PROVIDER_KEY_MISSING"
        assert "event:" not in r.text
        # A bad question is refused with 422 first, even though the model is not configured.
        r = await c.post("/api/v1/query/stream", json={"question": "   "})
        assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_health_reports_qdrant(client):
    response = await client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok", "qdrant": "ok"}


async def test_health_503_when_qdrant_is_unreachable(client, app):
    app.state.retriever = BrokenRetriever()
    response = await client.get("/health")
    assert response.status_code == 503 and response.json() == {
        "status": "error",
        "qdrant": "unreachable",
    }


async def test_cors_allows_any_origin(client):
    response = await client.options(
        "/api/v1/query/stream",
        headers={
            "Origin": "http://anywhere.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.headers["access-control-allow-origin"] == "*"


async def test_closing_the_stream_early_logs_a_cancelled_run(app, settings, caplog):
    caplog.set_level(logging.INFO, logger="app.stream")
    graph = build_graph(app.state.retriever, FakeChatModel())
    events = stream_query(graph, Q_REWRITE, provider="fake", model_name="fake-chat", max_retries=2)
    await events.__anext__()  # start
    await events.__anext__()  # first step
    await events.aclose()  # the client left
    assert any("run cancelled" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("question", [Q_DIRECT, Q_REWRITE])
async def test_replies_made_of_content_blocks_are_read_as_text(client, app, question):
    plain = await ask(client, question)
    app.dependency_overrides[get_model] = lambda: FakeChatModel(content_blocks=True)
    blocks = await ask(client, question)
    # Same grades, same rewritten query, same answer and citations as with plain strings.
    assert blocks == plain
    assert dict(blocks)["answer"]["found"] is True
