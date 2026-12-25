"""Model factories used by the tests. MODEL_FACTORY points here as tests.factory_models:<name>."""

from tests.fakes import FakeChatModel


def build_fake() -> FakeChatModel:
    return FakeChatModel(delay_ms=0)


def build_not_a_model() -> object:
    return object()


def build_llamaindex_llm():
    """A real LlamaIndex CustomLLM. Needs llama-index-core (the llamaindex extra)."""
    from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
    from llama_index.core.llms.callbacks import llm_completion_callback

    class FakeLlamaIndexLLM(CustomLLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="fake-llamaindex")

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs):
            return CompletionResponse(text="one two three")

        @llm_completion_callback()
        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
            text = ""
            for word in ["one ", "two ", "three"]:
                text += word
                yield CompletionResponse(text=text, delta=word)

    return FakeLlamaIndexLLM()
