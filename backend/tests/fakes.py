"""Fakes for the tests. They live here only: the app has no built-in model or fake embedder.

A rule-based chat model that needs no key. It shows the control flow, not judgment.

It answers the loop's three kinds of call with fixed rules:
- grade: relevant when enough of the search query's key words appear in one retrieved chunk
- rewrite: swaps words using the synonym table shipped with the sample documents
- generate: builds the answer from the best sentences of the retrieved chunks and cites them

Judgment quality comes from a real model. The same input always gives the same output.
"""

import asyncio
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.services import prompts
from app.services.embeddings import DIMENSIONS
from tests.text import sentences, stems, words

MIN_COVERAGE = 0.6  # share of the question's key words that one chunk must contain
ANSWER_SENTENCES = 2
ANSWER_MIN_SHARE = (
    0.8  # a second sentence must match at least this share of the best sentence's hits
)


@lru_cache
def synonym_table() -> dict[str, list[str]]:
    return json.loads((Path(__file__).parent / "data" / "synonyms.json").read_text("utf-8"))


def _coverage(question_stems: set[str], text: str) -> tuple[int, set[str]]:
    present = question_stems & set(stems(text))
    return len(present), present


def grade(question: str, documents: list[tuple[int, str, str]]) -> dict[str, Any]:
    wanted = set(stems(question))
    best = max((_coverage(wanted, text)[0] for _, _, text in documents), default=0)
    share = best / len(wanted) if wanted else 0.0
    relevant = share >= MIN_COVERAGE
    verdict = "enough" if relevant else f"fewer than {round(MIN_COVERAGE * 100)}%"
    reason = (
        f"The best chunk has {best} of {len(wanted)} key words of the search query ({verdict})."
    )
    return {"relevant": relevant, "reason": reason}


def rewrite(question: str) -> str:
    table = synonym_table()
    out: list[str] = []
    for word in words(question):
        out.extend(table.get(word, [word]))
    return " ".join(dict.fromkeys(out))  # drop repeats, keep order


def generate(wanted: set[str], documents: list[tuple[int, str, str]]) -> str:
    scored = []
    for n, _, text in documents:
        for position, sentence in enumerate(sentences(text)):
            hits = len(wanted & set(stems(sentence)))
            if hits:
                scored.append((hits, -n, -position, n, sentence))
    scored.sort(reverse=True)
    if not scored:
        return "The documents do not say."
    # Keep the best sentences, and only those close to the best one.
    top = scored[0][0]
    chosen = [row for row in scored if row[0] >= top * ANSWER_MIN_SHARE][:ANSWER_SENTENCES]
    return " ".join(f"{sentence} [{n}]" for _, _, _, n, sentence in chosen)


class FakeChatModel(BaseChatModel):
    delay_ms: int = 0
    # Some real models (Gemini) reply with a list of content blocks instead of a string.
    content_blocks: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    @property
    def model_name(self) -> str:
        return "fake-chat"

    def _answer(self, messages: list[BaseMessage]) -> str:
        system = str(messages[0].content)
        human = str(messages[-1].content)
        question, query = prompts.parse_question(human)
        documents = prompts.parse_documents(human)
        if system == prompts.GRADE_SYSTEM:
            return json.dumps(
                grade(query, documents)
            )  # judges the search query, so a rewrite can help
        if system == prompts.REWRITE_SYSTEM:
            return rewrite(question)
        if system == prompts.GENERATE_SYSTEM:
            return generate(set(stems(question)) | set(stems(query)), documents)
        raise ValueError("The fake model only answers the three prompts of this kit.")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        content: str | list = self._answer(messages)
        if self.content_blocks:
            content = [{"type": "text", "text": content, "extras": {"signature": "abc"}}]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_ms:
            await asyncio.sleep(self.delay_ms / 1000)
        return self._generate(messages)


class HashEmbedder(Embeddings):
    """A fake embedder: a vector from word hashes. It matches shared words, not meaning."""

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in stems(text):
            # blake2b, not hash(): Python's built-in hash changes between runs.
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % DIMENSIONS
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
