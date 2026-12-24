"""Hybrid search (D73) with Qdrant in memory and a toy embedder, so no model is loaded."""

import hashlib
import math

import pytest
from qdrant_client import QdrantClient

from app.analysis.pipeline import lexical_tokens
from app.search.embed import embed_query
from app.search.hybrid import Hybrid, rrf
from app.search.sqlite_bm25 import SqliteBM25
from tests.search.helpers import make_book
from tests.search.test_search import check_contract

DIM = 32


def toy_vector(text: str) -> list[float]:
    """Bag of word hashes: texts sharing words point the same way."""
    v = [0.0] * DIM
    for token in lexical_tokens(text):
        v[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


@pytest.fixture
def hybrid(tmp_path):
    calls = []

    def passages(texts):
        calls.append(len(texts))
        return [toy_vector(t) for t in texts]

    engine = Hybrid(SqliteBM25(tmp_path / "lumen.db"), QdrantClient(":memory:"), passages, toy_vector, "test", DIM)
    engine.calls = calls
    return engine


def test_rrf_rewards_agreement():
    fused = dict(rrf(["a", "b", "c"], ["c", "a"]))
    assert list(fused)[:2] == ["a", "c"]  # in both lists beats first in one
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)


def test_contract(hybrid, tmp_path):
    hybrid.load_book(make_book(tmp_path))
    check_contract(hybrid, "b1", "پیام عصبی")


def test_load_skips_an_unchanged_book_and_redoes_missing_vectors(hybrid, tmp_path):
    book = make_book(tmp_path)
    assert hybrid.load_book(book) == "loaded"
    assert hybrid.load_book(book) == "unchanged"
    assert len(hybrid.calls) == 1
    hybrid.client.delete_collection("test")  # vectors lost, SQLite still has the book
    assert hybrid.load_book(book) == "loaded"
    assert len(hybrid.calls) == 2


def test_delete_removes_the_vectors(hybrid, tmp_path):
    hybrid.load_book(make_book(tmp_path))
    assert hybrid._vector_count("b1") > 0
    assert hybrid.delete_book("b1")
    assert hybrid._vector_count("b1") == 0


@pytest.mark.parametrize("down", ["embed", "qdrant"])
def test_search_uses_bm25_alone_when_a_service_is_down(hybrid, tmp_path, monkeypatch, caplog, down):
    hybrid.load_book(make_book(tmp_path))
    nobody = "http://127.0.0.1:9"  # nothing listens there: a real refused connection
    if down == "embed":
        monkeypatch.setenv("EMBED_URL", nobody)
        hybrid.embed_query = embed_query
    else:
        hybrid.client = QdrantClient(url=nobody, check_compatibility=False)
    question = "پیام عصبی"
    assert hybrid.search("b1", question, 3) == hybrid.bm25.search("b1", question, 3) != []
    assert "BM25 alone" in caplog.text


def test_a_bug_in_the_embedder_is_not_hidden_as_an_outage(hybrid, tmp_path):
    hybrid.load_book(make_book(tmp_path))
    hybrid.embed_query = lambda question: 1 / 0
    with pytest.raises(ZeroDivisionError):
        hybrid.search("b1", "پیام", 3)
