"""Search (D53): the contract every engine must keep, checked on the SQLite BM25 engine.

check_contract() is written so that a future engine (Qdrant, D30) can be run
through the same checks.
"""

import json
import sqlite3
import threading

import pytest

from app.analysis.pipeline import ANALYSIS_VERSION
from app.ingest.chunker import CHUNKER_VERSION, Chunker, Config, chunks_file
from app.search import BookNotLoaded, Hit, open_search
from app.search.sqlite_bm25 import SqliteBM25, match_expression
from tests.search.helpers import MARKDOWN, make_book, words

@pytest.fixture
def engine(tmp_path):
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))
    return engine


def check_contract(backend, book_id, question):
    """What the agent relies on, whatever engine answers."""
    hits = backend.search(book_id, question, k=3)
    assert 1 <= len(hits) <= 3
    assert all(isinstance(h, Hit) and h.book_id == book_id for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(h.text and h.core in h.text and h.path and h.pages for h in hits)
    assert backend.search(book_id, "و در از", k=3) == []  # nothing to look for
    assert book_id in backend.books()
    with pytest.raises(BookNotLoaded):
        backend.search("no_such_book", question)


def test_contract(engine):
    check_contract(engine, "b1", "پیام عصبی")


# --- what is found -------------------------------------------------------------


def test_finds_a_chunk_by_a_word_of_its_text(engine):
    hit = engine.search("b1", "حلزون")[0]
    assert "حلزون" in hit.text and hit.path[-1] == "گفتار ۳ شنوایی"


def test_finds_a_chunk_by_a_word_that_is_only_in_its_heading(engine):
    # "گیرنده" is in the heading of the first section, not in its text
    hit = engine.search("b1", "گیرنده‌ها چطور پیام می‌فرستند؟")[0]
    assert hit.path[-1] == "گفتار ۱ گیرنده‌های حسی" and "گیرنده" not in hit.text


def test_other_forms_and_other_typing_of_a_word(engine):
    assert engine.search("b1", "جانور")[0].text == engine.search("b1", "جانوران")[0].text  # stem
    arabic = "شبكيه"  # Arabic kaf and yeh as typed on an Arabic keyboard
    assert engine.search("b1", arabic)[0].path[-1] == "گفتار ۲ بینایی"
    assert engine.search("b1", "چشم های مرکب")[0].path[-1] == "گفتار ۲ بینایی"  # half-space typed as a space


def test_hit_has_the_pages_and_the_path_of_the_chunk(engine):
    first = engine.search("b1", "مغز")[0]
    assert first.pages == [5] and first.path == ["فصل ۲ حواس", "گفتار ۱ گیرنده‌های حسی"]
    assert engine.search("b1", "حلزون")[0].pages == [6]


def test_the_overlap_is_not_searched(tmp_path):
    # core 8 words, overlap 3: the last sentence of chunk 0 is the overlap of chunk 1
    markdown = "<!-- page 1 -->\n\n# الف\n\nیک دو سه چهار. یگانه پنج شش. هفت هشت نه ده. یازده دوازده.\n"
    config = Config(core_tokens=8, overlap_tokens=3, max_tokens=100, path_tokens=10)
    engine = SqliteBM25(tmp_path / "db")
    engine.load_book(make_book(tmp_path, "b2", markdown, config), config=config)
    hits = engine.search("b2", "یگانه")
    assert [h.chunk_id for h in hits] == ["b2:0:0"]
    assert "یگانه" in hits[0].core
    chunk_1 = engine.search("b2", "هفت")[0]  # it holds "یگانه" in its overlap, which is not searched
    assert chunk_1.chunk_id == "b2:0:1" and "یگانه" in chunk_1.text and "یگانه" not in chunk_1.core


def test_only_the_asked_book_answers(tmp_path):
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path, "b1"))
    engine.load_book(make_book(tmp_path, "b2", MARKDOWN.replace("حلزون", "دلفین")))
    assert {h.book_id for h in engine.search("b1", "حلزون گوش")} == {"b1"}
    assert [h for h in engine.search("b2", "حلزون")] == []
    assert engine.books() == ["b1", "b2"]


# --- questions that must not break it ---------------------------------------------


@pytest.mark.parametrize(
    "question",
    ['AND OR NOT "پیام" (مغز) * - NEAR(a b) :', 'پیام" OR "', "'; DROP TABLE chunks; --", "؟؟؟", "", "   "],
)
def test_odd_questions_do_not_raise(engine, question):
    assert isinstance(engine.search("b1", question), list)
    with sqlite3.connect(engine.db_path) as con:
        assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0


def test_match_expression_quotes_every_token():
    assert match_expression("و در از") is None
    assert match_expression('پیام "x"') == '"پیام" OR "x"'


def test_k_and_book_id_are_checked(engine):
    with pytest.raises(ValueError):
        engine.search("b1", "پیام", k=0)
    with pytest.raises(ValueError):
        engine.search("b1; drop", "پیام")


# --- loading ---------------------------------------------------------------------


def test_load_is_repeatable_and_replaces_a_changed_book(tmp_path):
    engine = SqliteBM25(tmp_path / "lumen.db")
    book = make_book(tmp_path)
    assert engine.load_book(book) == "loaded"
    assert engine.load_book(book) == "unchanged"
    assert engine.load_book(book, force=True) == "loaded"
    changed = make_book(tmp_path / "other", "b1", MARKDOWN.replace("حلزون", "دلفین"))
    assert engine.load_book(changed) == "loaded"
    assert engine.search("b1", "حلزون") == [] and engine.search("b1", "دلفین")
    with sqlite3.connect(engine.db_path) as con:
        assert con.execute("SELECT count(*) FROM chunks WHERE book_id = 'b1'").fetchone()[0] == len(
            json.loads((changed / "chunks.json").read_text(encoding="utf-8"))["chunks"]
        )


def test_load_refuses_chunks_that_do_not_match_book_md(tmp_path):
    book = make_book(tmp_path)
    (book / "book.md").write_text(MARKDOWN + "\nمتن تازه.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of date"):
        SqliteBM25(tmp_path / "lumen.db").load_book(book)
    assert not (tmp_path / "lumen.db").exists()


def test_a_missing_database_is_a_clear_error(tmp_path):
    with pytest.raises(BookNotLoaded, match="app.search.index"):
        SqliteBM25(tmp_path / "nothing.db").search("b1", "پیام")


# --- choosing the engine -----------------------------------------------------------


def test_open_search_reads_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMEN_DB", str(tmp_path / "x.db"))
    monkeypatch.delenv("SEARCH_BACKEND", raising=False)
    engine = open_search()
    assert isinstance(engine, SqliteBM25) and engine.db_path == tmp_path / "x.db"
    monkeypatch.setenv("SEARCH_BACKEND", "qdrant")
    with pytest.raises(ValueError, match="unknown SEARCH_BACKEND"):
        open_search()


# --- ids and damaged files (review fixes) ----------------------------------------


def test_book_ids_that_differ_only_by_case_do_not_share_a_table(tmp_path):
    engine = SqliteBM25(tmp_path / "lumen.db")
    # Two folders: on Windows the file names Book1 and book1 are the same folder (README, known problems);
    # what is tested here is the database, where the two ids must stay apart.
    engine.load_book(make_book(tmp_path / "a", "Book1"))
    engine.load_book(make_book(tmp_path / "b", "book1", MARKDOWN.replace("حلزون", "دلفین")))
    assert [h.chunk_id.split(":")[0] for h in engine.search("Book1", "حلزون")] == ["Book1"]
    assert engine.search("Book1", "دلفین") == []
    assert [h.chunk_id.split(":")[0] for h in engine.search("book1", "دلفین")] == ["book1"]


@pytest.mark.parametrize("content", [b"", b"this is not a database " * 20])
def test_an_empty_or_damaged_database_is_book_not_loaded(tmp_path, content):
    (tmp_path / "lumen.db").write_bytes(content)
    engine = SqliteBM25(tmp_path / "lumen.db")
    with pytest.raises(BookNotLoaded, match="app.search.index"):
        engine.search("b1", "پیام")
    with pytest.raises(BookNotLoaded, match="app.search.index"):
        engine.books()


def test_a_database_with_an_older_layout_is_rebuilt(tmp_path):
    # What the first version wrote: the FTS table is named after the id, no user_version.
    db = tmp_path / "lumen.db"
    with sqlite3.connect(db) as con:
        con.executescript(
            "CREATE TABLE books (book_id TEXT PRIMARY KEY, source_sha256, chunker_version, analysis_version,"
            " chunk_count, loaded_at);"
            "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, book_id TEXT, section, idx, path, pages, text, core, tokens);"
            "CREATE VIRTUAL TABLE fts_b1 USING fts5(chunk_id UNINDEXED, tokens);"
        )
    engine = SqliteBM25(db)
    with pytest.raises(BookNotLoaded, match="older version"):
        engine.search("b1", "پیام")  # not "no such table"
    book = make_book(tmp_path)
    data = json.loads((book / "chunks.json").read_text(encoding="utf-8"))
    with sqlite3.connect(db) as con:  # the old book is in the table, with the same hash as the new one
        con.execute("INSERT INTO books VALUES ('b1', ?, ?, ?, 0, '')", (data["source_sha256"], CHUNKER_VERSION, ANALYSIS_VERSION))
    assert engine.load_book(book) == "loaded"  # "unchanged" would leave the old tables in place
    assert engine.search("b1", "حلزون")
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT 1 FROM sqlite_master WHERE name = 'fts_b1'").fetchone() is None


def test_searches_go_on_while_a_book_is_loaded_again_and_again(tmp_path):
    # Many worker processes search while another one ingests: nobody may get "database is locked".
    engine = SqliteBM25(tmp_path / "lumen.db")
    book = make_book(tmp_path)
    engine.load_book(book)
    errors, stop = [], threading.Event()

    def search():
        while not stop.is_set():
            try:
                assert engine.search("b1", "حلزون")
            except Exception as error:  # noqa: BLE001
                errors.append(repr(error))

    readers = [threading.Thread(target=search) for _ in range(4)]
    [r.start() for r in readers]
    for _ in range(25):
        engine.load_book(book, force=True)
    stop.set()
    [r.join() for r in readers]
    assert errors == []
