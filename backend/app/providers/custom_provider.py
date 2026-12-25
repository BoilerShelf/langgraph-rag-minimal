"""Your own model: `MODEL_PROVIDER=custom` and `MODEL_FACTORY=module:function`.

The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM.
Put the module in backend/ (or mount it into /app in Docker).
"""

import importlib

from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers.base import Provider
from app.providers.llamaindex_provider import LlamaIndexChatModel


class CustomProvider(Provider):
    def build(self, settings: Settings) -> BaseChatModel:
        path = settings.model_factory
        if not path:
            raise AppError(
                "MODEL_FACTORY_INVALID",
                "MODEL_PROVIDER=custom needs MODEL_FACTORY=module:function.",
                status_code=400,
            )
        module_name, _, function_name = path.partition(":")
        try:
            model = getattr(importlib.import_module(module_name), function_name)()
        except Exception as error:  # the message names the setting, the cause goes to the log
            raise AppError(
                "MODEL_FACTORY_INVALID",
                f"MODEL_FACTORY={path} could not be loaded. Use module:function.",
                status_code=400,
            ) from error
        if isinstance(model, BaseChatModel):
            return model
        if hasattr(model, "astream_chat"):
            return LlamaIndexChatModel(llm=model)
        raise AppError(
            "MODEL_FACTORY_INVALID",
            "The function must return a LangChain chat model or a LlamaIndex LLM.",
            status_code=400,
        )

    def describe(self, settings: Settings, model: BaseChatModel) -> tuple[str, str]:
        return "custom", getattr(model, "model_name", None) or "custom"
