"""LlamaIndex providers: `MODEL_PROVIDER=llamaindex:openai`, and the wrapper all LlamaIndex
models use.

llama-index-core is imported only when a message is sent, so the rest of the app does not
need it installed. Install it with: uv sync --extra llamaindex
"""

import importlib
import inspect
import os
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers.base import Provider, api_key, require_key

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}

# choice -> (module, class). Add a line here to support another LlamaIndex LLM class.
LLAMAINDEX_LLMS = {"openai": ("llama_index.llms.openai", "OpenAI")}


class LlamaIndexChatModel(BaseChatModel):
    """Presents a LlamaIndex LLM as a LangChain chat model."""

    llm: Any
    name_hint: str = "llamaindex"

    @property
    def _llm_type(self) -> str:
        return "llamaindex"

    @property
    def model_name(self) -> str:
        try:
            return self.llm.metadata.model_name or self.name_hint
        except Exception:  # some LLMs raise from metadata for a model name they do not know
            return self.name_hint

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use the async methods: this wrapper wraps an async LLM.")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """One full reply, for callers that use `ainvoke` (the graph's grade, rewrite, generate)."""
        text = ""
        async for chunk in self._astream(messages, stop, run_manager, **kwargs):
            text += chunk.message.text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        from llama_index.core.llms import ChatMessage

        converted = [ChatMessage(role=_ROLES.get(m.type, "user"), content=m.text) for m in messages]
        stream = self.llm.astream_chat(converted)
        if inspect.isawaitable(
            stream
        ):  # most LlamaIndex LLMs return a coroutine that gives the stream
            stream = await stream
        try:
            async for response in stream:
                if response.delta:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=response.delta))
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", response_metadata={"finish_reason": "stop"})
            )
        finally:
            # A cancelled run must stop the LlamaIndex call too.
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()


class LlamaIndexProvider(Provider):
    def build(self, settings: Settings) -> BaseChatModel:
        target = LLAMAINDEX_LLMS.get(self.choice)
        if target is None:
            raise AppError(
                "PROVIDER_UNKNOWN",
                f"MODEL_PROVIDER={settings.model_provider} is not supported. "
                f"Use llamaindex:{' or llamaindex:'.join(LLAMAINDEX_LLMS)}, "
                "or MODEL_PROVIDER=custom.",
                status_code=400,
            )
        key = api_key(settings, self.choice)
        require_key(key, self.choice, os.environ)
        try:
            module_name, class_name = target
            llm_class = getattr(importlib.import_module(module_name), class_name)
        except ImportError as error:
            raise AppError(
                "PROVIDER_PACKAGE_MISSING",
                "LlamaIndex is not installed. Run: uv sync --extra llamaindex",
                status_code=400,
            ) from error
        options = {"api_key": key} if key else {}
        return LlamaIndexChatModel(
            llm=llm_class(model=settings.model_name, **options), name_hint=settings.model_name
        )
