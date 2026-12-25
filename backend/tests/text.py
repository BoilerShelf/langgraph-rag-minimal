"""Small word helpers for the fake embedder and the fake model in the tests.

Both treat a text as a set of lower-case word stems with common words removed.
That is why the fakes behave like keyword overlap, not like semantic search.
"""

import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "did",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "me",
        "much",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "s",
        "long",
    ]
)

_WORD = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ing", "ion", "ed", "es", "e", "s")


def stem(word: str) -> str:
    """Strip common endings so 'terminate' and 'termination' meet. Crude on purpose."""
    changed = True
    while changed and len(word) > 3:
        changed = False
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                changed = True
                break
    if len(word) > 3 and word[-1] == word[-2]:  # 'cancell' -> 'cancel'
        word = word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lower-case words without common words, in order. Falls back to all words, then '_'."""
    found = _WORD.findall(text.lower())
    kept = [w for w in found if w not in STOPWORDS]
    return kept or found or ["_"]


def stems(text: str) -> list[str]:
    return [stem(w) for w in words(text)]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip())
    return [" ".join(p.split()) for p in parts if p.strip()]
