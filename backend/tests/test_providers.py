import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers import build_chat_model, langchain_provider
from app.routers.query import get_model
from tests.conftest import Q_DIRECT, parse_events


def settings(**values) -> Settings:
    base = {"model_api_key": "", "openai_api_key": "", "model_factory": ""}
    return Settings(_env_file=None, **{**base, **values})


def test_openai_with_a_key_builds_a_chat_model_without_network():
    model = build_chat_model(settings(model_provider="openai", openai_api_key="sk-test"))
    assert isinstance(model, BaseChatModel)


def test_model_api_key_works_for_any_provider():
    model = build_chat_model(settings(model_provider="openai", model_api_key="sk-test"))
    assert isinstance(model, BaseChatModel)


def test_openai_without_a_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="openai"))
    assert error.value.code == "PROVIDER_KEY_MISSING" and error.value.status_code == 400
    assert "OPENAI_API_KEY" in error.value.message


def test_missing_provider_package_names_the_extra(monkeypatch):
    def not_installed(*args, **kwargs):
        raise ImportError("No module named langchain_anthropic")

    monkeypatch.setattr(langchain_provider, "init_chat_model", not_installed)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="anthropic", model_api_key="k"))
    assert error.value.code == "PROVIDER_PACKAGE_MISSING"
    assert "uv sync --extra anthropic" in error.value.message


def test_unknown_provider_is_a_clear_error():
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="nope", model_api_key="k"))
    assert error.value.code == "PROVIDER_UNKNOWN"


def test_the_key_is_not_in_the_settings_repr():
    assert "sk-secret" not in repr(settings(openai_api_key="sk-secret", model_api_key="sk-secret"))


@pytest.mark.parametrize(
    "path",
    [
        "nonexistent_module:build",
        "tests.factory_models:missing",
        "tests.factory_models:build_not_a_model",
        "nocolon",
    ],
)
def test_bad_factory_is_a_clear_error(path):
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="custom", model_factory=path))
    assert error.value.code == "MODEL_FACTORY_INVALID"


async def test_factory_model_runs_the_loop_through_the_route(app):
    app.dependency_overrides.pop(get_model)
    app.state.settings = settings(
        model_provider="custom",
        model_factory="tests.factory_models:build_fake",
        qdrant_url=app.state.settings.qdrant_url,
        qdrant_collection=app.state.settings.qdrant_collection,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/query/stream", json={"question": Q_DIRECT})
    events = parse_events(response.text)
    assert events[0] == ("start", {"provider": "custom", "model": "fake-chat"})
    assert dict(events)["answer"]["found"] is True
    assert events[-1] == ("end", {"status": "completed"})


async def test_llamaindex_llm_answers_ainvoke():
    """The graph calls `ainvoke`, so the wrapper must give one full reply, not only a stream."""
    pytest.importorskip("llama_index.core")
    model = build_chat_model(
        settings(model_provider="custom", model_factory="tests.factory_models:build_llamaindex_llm")
    )
    reply = await model.ainvoke([HumanMessage(content="hi")])
    assert reply.content.strip() == "one two three"
