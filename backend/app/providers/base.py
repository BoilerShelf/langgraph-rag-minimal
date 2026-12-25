"""What every provider is: a name, and a way to build a LangChain chat model from settings.

The stream code only knows LangChain's chat model interface. A provider's job is to
hand it one, whatever library the model really comes from.
"""

from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import AppError

# Provider name -> the variable that provider's own library reads for its key.
KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}


class Provider(ABC):
    """One way of getting a model. `choice` is the part of MODEL_PROVIDER after the colon."""

    def __init__(self, choice: str) -> None:
        self.choice = choice

    @abstractmethod
    def build(self, settings: Settings) -> BaseChatModel:
        """Return a chat model. Raise AppError (400) for a setup problem the user can fix."""

    def describe(self, settings: Settings, model: BaseChatModel) -> tuple[str, str]:
        """The provider and model names for the stream_start event."""
        return settings.model_provider, settings.model_name


def api_key(settings: Settings, choice: str) -> str:
    """MODEL_API_KEY, or OPENAI_API_KEY for openai. Empty if neither is set."""
    key = settings.model_api_key.get_secret_value()
    if not key and choice == "openai":
        key = settings.openai_api_key.get_secret_value()
    return key


def require_key(key: str, choice: str, environ: dict[str, str]) -> None:
    """Raise PROVIDER_KEY_MISSING, naming the variable, when a known provider has no key."""
    variable = KEY_VARIABLES.get(choice)
    if variable and not key and not environ.get(variable):
        raise AppError(
            "PROVIDER_KEY_MISSING",
            f"No API key for {choice}. Set MODEL_API_KEY or {variable} in backend/.env.",
            status_code=400,
        )
