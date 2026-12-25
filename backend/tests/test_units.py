"""Pieces that need neither Qdrant nor a server."""

import pytest

from app.core.config import Settings
from app.schemas.query import Chunk
from app.services.embeddings import DIMENSIONS
from app.services.graph import extract_citations, initial_state, parse_grade, route_after_grade
from tests.fakes import HashEmbedder, generate, grade, rewrite
from tests.text import stem, stems


def state(relevant: bool, retries: int, limit: int = 2):
    s = initial_state("q", limit)
    s.update(is_relevant=relevant, retry_count=retries)
    return s


def test_route_relevant_goes_to_generate():
    assert route_after_grade(state(True, 0)) == "generate"
    assert route_after_grade(state(True, 2)) == "generate"  # relevant wins even at the limit


def test_route_weak_with_retries_left_rewrites():
    assert route_after_grade(state(False, 0)) == "rewrite_query"
    assert route_after_grade(state(False, 1)) == "rewrite_query"


def test_route_weak_at_the_limit_stops():
    assert route_after_grade(state(False, 2)) == "not_found"
    assert route_after_grade(state(False, 0, limit=0)) == "not_found"


def chunks(n: int) -> list[Chunk]:
    return [Chunk(source=f"f{i}.txt", chunk_index=i, text=f"text {i}") for i in range(n)]


def test_citations_keep_only_numbers_that_map_to_a_chunk():
    text, citations = extract_citations("A [1]. B [3]. C [9]. D [0]. E [1].", chunks(3))
    assert [c.n for c in citations] == [1, 3]
    assert "[9]" not in text and "[0]" not in text
    assert citations[1].source == "f2.txt"


def test_citations_none_when_text_cites_nothing():
    text, citations = extract_citations("No markers here.", chunks(2))
    assert citations == [] and text == "No markers here."


def test_parse_grade_reads_json_and_survives_noise():
    assert parse_grade('{"relevant": true, "reason": "ok"}') == (True, "ok")
    assert parse_grade('```json\n{"relevant": false, "reason": "no"}\n```') == (False, "no")
    assert parse_grade("I think yes")[0] is False
    assert parse_grade('{"reason": "no key"}')[0] is False


def test_hash_embedder_is_deterministic_with_384_dimensions():
    a, b = HashEmbedder().embed_query("notice period"), HashEmbedder().embed_query("notice period")
    assert a == b and len(a) == DIMENSIONS == 384
    assert HashEmbedder().embed_query("") != [0.0] * DIMENSIONS  # never a zero vector
    assert HashEmbedder().embed_query("the") != [0.0] * DIMENSIONS


def test_hash_embedder_gives_the_same_vector_in_every_process():
    # Fixed values. Python's built-in hash() changes between runs, so it would break these.
    vector = HashEmbedder().embed_query("notice")
    assert [(i, v) for i, v in enumerate(vector) if v] == [(228, 1.0)]
    pair = HashEmbedder().embed_query("terminate contract")
    assert [(i, round(v, 3)) for i, v in enumerate(pair) if v] == [(8, 0.707), (172, -0.707)]


def test_hash_embedder_matches_words_not_meaning():
    e = HashEmbedder()

    def cos(x, y):
        return sum(i * j for i, j in zip(x, y, strict=True))

    q = e.embed_query("terminate contract")
    assert cos(q, e.embed_query("terminate the contract")) > cos(
        q, e.embed_query("cancel the agreement")
    )


def test_stem_joins_word_forms():
    assert stem("terminate") == stem("termination") == stem("terminates")
    assert stem("cancelling") == stem("cancel")
    assert stems("Standard delivery takes days") == stems("standard delivery take day")


def test_fake_grade_threshold():
    docs = [
        (1, "a.txt", "Either party may terminate this contract by giving 30 days written notice.")
    ]
    assert grade("notice days contract termination", docs)["relevant"] is True
    assert grade("notice period cancelling", docs)["relevant"] is False
    assert grade("anything", [])["relevant"] is False


def test_fake_rewrite_uses_the_synonym_table():
    assert (
        rewrite("What is the notice period for cancelling?") == "notice days contract termination"
    )
    assert rewrite("zebra") == "zebra"


def test_fake_generate_cites_the_chunk_it_used():
    docs = [(1, "a.txt", "Unrelated words here."), (2, "b.txt", "Standard delivery takes 3 days.")]
    assert generate({"delivery", "standard"}, docs).endswith("[2]")
    assert generate({"zebra"}, docs) == "The documents do not say."


def test_settings_reject_bad_limits():
    with pytest.raises(ValueError):
        Settings(max_retries=-1)
    with pytest.raises(ValueError):
        Settings(top_k=0)
    assert Settings(qdrant_collection="c").qdrant_collection == "c"
    assert "sk-" not in repr(Settings(model_api_key="sk-secret-value"))
