import json
import os
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.routers.query import get_model
from main import create_app
from tests.fakes import FakeChatModel, HashEmbedder

# Locally: `docker compose up -d qdrant` publishes Qdrant on 127.0.0.1:6335.
# CI sets TEST_QDRANT_URL.
QDRANT_URL = os.environ.get("TEST_QDRANT_URL", "http://127.0.0.1:6335")

# The three sample questions, and what each one must do.
Q_DIRECT = "How many days does standard delivery take?"
Q_REWRITE = "What is the notice period for cancelling?"
Q_NOT_FOUND = "What is the CEO's favourite colour?"


def parse_events(raw: str) -> list[tuple[str, dict]]:
    """Decode an SSE body into (event, data) pairs. Comment lines are skipped."""
    events = []
    for frame in raw.split("\n\n"):
        name, data = None, None
        for line in frame.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        if name:
            events.append((name, data))
    return events


def node_order(events: list[tuple[str, dict]]) -> list[str]:
    return [data["node"] for name, data in events if name == "step"]


@pytest.fixture(scope="session")
def collection_prefix() -> str:
    """A collection of its own, so tests never touch a developer's data. Removed after the run."""
    prefix = f"test_{uuid.uuid4().hex[:8]}"
    try:
        QdrantClient(url=QDRANT_URL).get_collections()
    except Exception as exc:  # fail loudly: a run without Qdrant must not look like a pass
        pytest.exit(
            f"Qdrant is not reachable at {QDRANT_URL}. Start it with `docker compose up -d qdrant` "
            f"or set TEST_QDRANT_URL. ({exc.__class__.__name__})",
            returncode=2,
        )
    yield prefix
    client = QdrantClient(url=QDRANT_URL)
    for name in (c.name for c in client.get_collections().collections):
        if name.startswith(prefix):
            client.delete_collection(name)


@pytest.fixture
def settings(collection_prefix: str) -> Settings:
    # _env_file=None and empty keys: a developer's own .env must not change the result.
    return Settings(
        _env_file=None,
        model_api_key="",
        openai_api_key="",
        model_provider="fake",
        model_name="fake-chat",
        qdrant_url=QDRANT_URL,
        qdrant_collection=collection_prefix,
    )


def make_app(settings: Settings) -> FastAPI:
    """The app with a fake embedder and a fake model, so no download and no key is needed."""
    app = create_app(settings, embedder=HashEmbedder())
    app.dependency_overrides[get_model] = lambda: FakeChatModel(delay_ms=0)
    return app


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    app = make_app(settings)
    async with app.router.lifespan_context(
        app
    ):  # starts Qdrant access and loads the sample documents
        yield app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


async def ask(client: httpx.AsyncClient, question: str) -> list[tuple[str, dict]]:
    response = await client.post("/api/v1/query/stream", json={"question": question})
    assert response.status_code == 200
    return parse_events(response.text)
