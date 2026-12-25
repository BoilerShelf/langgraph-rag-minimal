import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.embeddings import Embeddings
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.routers import query
from app.services.embeddings import build_embedder
from app.services.retrieval import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None, embedder: Embeddings | None = None) -> FastAPI:
    """`embedder` is for tests, which pass a fake. Otherwise the local bge embedder is built."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = AsyncQdrantClient(url=settings.qdrant_url)
        retriever = Retriever(
            client, embedder or build_embedder(), settings.qdrant_collection, settings.top_k
        )
        await (
            retriever.ensure_loaded()
        )  # loads the three sample documents when the collection is empty
        app.state.retriever = retriever
        yield
        await client.close()

    app = FastAPI(title="langgraph-rag-minimal", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)
    app.include_router(query.router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> JSONResponse:
        if await app.state.retriever.ping():
            return JSONResponse({"status": "ok", "qdrant": "ok"})
        return JSONResponse({"status": "error", "qdrant": "unreachable"}, status_code=503)

    return app


app = create_app()
