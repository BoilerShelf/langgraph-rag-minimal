from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.providers import build_chat_model, describe
from app.schemas.query import QueryRequest
from app.services.graph import build_graph
from app.services.retrieval import Retriever
from app.services.streaming import stream_query

router = APIRouter(prefix="/query", tags=["query"])


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


def get_model(body: QueryRequest, settings: Settings = Depends(get_settings)) -> BaseChatModel:
    """Dependency so tests can swap the model.

    Configuration errors such as PROVIDER_KEY_MISSING are raised here, before any stream starts.
    `body` is declared so FastAPI validates the request first: an invalid question gets 422
    even when the model is not configured. FastAPI shares it with the route's `body`.
    """
    return build_chat_model(settings)


@router.post("/stream")
async def query_stream(
    body: QueryRequest,
    settings: Settings = Depends(get_settings),
    retriever: Retriever = Depends(get_retriever),
    model: BaseChatModel = Depends(get_model),
) -> StreamingResponse:
    graph = build_graph(retriever, model)
    provider, model_name = describe(settings, model)
    events = stream_query(
        graph,
        body.question,
        provider=provider,
        model_name=model_name,
        max_retries=settings.max_retries,
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
