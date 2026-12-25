from typing import Annotated

from pydantic import BaseModel, StringConstraints

MAX_QUESTION_LENGTH = 1000


class QueryRequest(BaseModel):
    # Surrounding spaces are removed, so a blank question has length 0 and is refused.
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)
    ]


class Chunk(BaseModel):
    """One retrieved piece of a sample document."""

    source: str
    chunk_index: int
    text: str
    score: float = 0.0


class Citation(BaseModel):
    n: int
    source: str
    text: str
