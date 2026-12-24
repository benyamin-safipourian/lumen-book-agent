"""BM25 search in SQLite (FTS5).

* One row per chunk in `chunks` holds everything the agent needs to show.
* One FTS5 table per book (`fts_<hex of the id>`) holds the search tokens of its chunks.
  A table per book gives the right IDF: a word that is rare in this book is
  rare, even if it is common in another book.
* The tokens come from the core of the chunk (no overlap) and its heading path,
  made by the same analysis as the question (layer 2, D44), so a student's
  typing and the book's typing give the same tokens.
* FTS5 bm25() has k1 = 1.2 and b = 0.75 built in.
"""

import json
import logging
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from app.analysis.pipeline import ANALYSIS_VERSION, lexical_tokens
from app.dbutil import enable_wal
from app.ingest.book_format import BOOK_ID
from app.ingest.chunker import CHUNKER_VERSION, Config, chunks_are_current
from app.search.base import BookNotLoaded, Hit

log = logging.getLogger("lumen.search")

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY, source_sha256 TEXT, chunker_version INTEGER,
    analysis_version INTEGER, chunk_count INTEGER, loaded_at TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, book_id TEXT NOT NULL, section INTEGER, idx INTEGER,
    path TEXT, pages TEXT, text TEXT, core TEXT, tokens TEXT);
CREATE INDEX IF NOT EXISTS chunks_book ON chunks(book_id);
"""
# The layout of the database (tables, names of the FTS tables). Raise it when that changes:
# a database with another number is wiped and rebuilt by app.search.index (PRAGMA user_version).
# 1 = fts_<id>, 2 = fts_<hex of the id>
SCHEMA_VERSION = 2


def _wipe(con: sqlite3.Connection) -> None:
    """Drop every table: the database is only a copy of the chunks and can be rebuilt."""
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'").fetchall():
        if sql and sql.startswith("CREATE VIRTUAL TABLE"):
            con.execute(f'DROP TABLE "{name}"')  # also drops the shadow tables of the FTS table
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
        con.execute(f'DROP TABLE "{name}"')


def _fts(book_id: str) -> str:
    """FTS table of a book. SQLite table names ignore case, so 'Book1' and 'book1' must
    not share one: the name is the hex of the id."""
    if not BOOK_ID.match(book_id):
        raise ValueError(f"book id must be letters, digits or _: {book_id!r}")
    return f"fts_{book_id.encode().hex()}"


def index_tokens(path: list[str], core: str) -> str:
    """The search tokens of a chunk: heading path + core, never the overlap."""
    return " ".join(lexical_tokens(" ".join(path) + " " + core))


def match_expression(question: str) -> str | None:
    """An FTS5 query from a question: its tokens, each quoted, joined by OR."""
    tokens = list(dict.fromkeys(lexical_tokens(question)))
    if not tokens:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def _hits(con: sqlite3.Connection, book_id: str, ranked: list[tuple[str, float]]) -> list[Hit]:
    hits = []
    for chunk_id, score in ranked:
        row = con.execute(
            "SELECT text, core, path, pages FROM chunks WHERE chunk_id = ? AND book_id = ?", (chunk_id, book_id)
        ).fetchone()
        if row:  # a vector whose chunk is gone (the book was reloaded meanwhile) is skipped
            text, core, path, pages = row
            hits.append(Hit(chunk_id, book_id, text, core, json.loads(path), json.loads(pages), score))
    return hits


class SqliteBM25:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def _write_connection(self) -> sqlite3.Connection:
        """WAL: the searches of the other processes go on while a book is loaded or deleted."""
        con = sqlite3.connect(self.db_path, timeout=30)  # a second writer waits its turn
        enable_wal(con)
        return con

    # --- loading ----------------------------------------------------------------

    def load_book(self, book_dir: Path, force: bool = False, config: Config = Config()) -> str:
        """Put the chunks of data/books/<id>/chunks.json into the index.

        Returns "unchanged" when the book is already there from the same
        book.md, chunker and analysis, otherwise "loaded". chunks.json must have
        been made from this book.md with `config` (the chunker defaults).
        """
        book_id = book_dir.name
        table = _fts(book_id)
        if not chunks_are_current(book_dir, config):
            raise ValueError(f"{book_dir}/chunks.json is missing or out of date: run `python -m app.ingest.chunker {book_id}`")
        data = json.loads((book_dir / "chunks.json").read_text(encoding="utf-8"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._write_connection()) as con:
            if con.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                log.warning("%s has another layout: rebuilding it (reload the other books too)", self.db_path)
                _wipe(con)
                con.commit()
            con.executescript(SCHEMA)
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            row = con.execute(
                "SELECT source_sha256, chunker_version, analysis_version FROM books WHERE book_id = ?", (book_id,)
            ).fetchone()
            same = (data["source_sha256"], CHUNKER_VERSION, ANALYSIS_VERSION)
            if row == same and not force:
                return "unchanged"
            with con:  # one transaction: a failed load leaves the old book in place
                con.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
                con.execute(f"DROP TABLE IF EXISTS {table}")
                con.execute(
                    f"CREATE VIRTUAL TABLE {table} USING fts5(chunk_id UNINDEXED, tokens, "
                    "tokenize = 'unicode61 remove_diacritics 0')"
                )
                for c in data["chunks"]:
                    tokens = index_tokens(c["path"], c["core"])
                    con.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                        (c["id"], book_id, c["section"], c["index"], json.dumps(c["path"], ensure_ascii=False),
                         json.dumps(c["pages"]), c["text"], c["core"], tokens),
                    )
                    con.execute(f"INSERT INTO {table}(chunk_id, tokens) VALUES (?, ?)", (c["id"], tokens))
                con.execute(
                    "INSERT OR REPLACE INTO books VALUES (?,?,?,?,?,?)",
                    (book_id, *same, len(data["chunks"]), datetime.now(timezone.utc).isoformat(timespec="seconds")),
                )
        return "loaded"

    def delete_book(self, book_id: str) -> bool:
        table = _fts(book_id)
        if not self.db_path.exists():
            return False
        with closing(self._write_connection()) as con:
            if con.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                return False  # an old layout holds no book of ours; app.index rebuilds it
            with con:
                found = con.execute("DELETE FROM books WHERE book_id = ?", (book_id,)).rowcount > 0
                con.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
                con.execute(f"DROP TABLE IF EXISTS {table}")
        return found

    # --- searching --------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise BookNotLoaded(f"{self.db_path} does not exist: run `python -m app.search.index`")
        con = sqlite3.connect(self.db_path, timeout=30)
        con.execute("PRAGMA query_only=ON")  # a search never writes (mode=ro cannot open a WAL database that is idle)
        try:
            con.execute("SELECT 1 FROM books LIMIT 0")
            version = con.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.Error as error:  # an empty file, or not a database at all
            con.close()
            raise BookNotLoaded(f"{self.db_path} is empty or damaged ({error}): run `python -m app.search.index`") from error
        if version != SCHEMA_VERSION:
            con.close()
            raise BookNotLoaded(f"{self.db_path} was made by an older version: run `python -m app.search.index`")
        return con

    def hits(self, book_id: str, ranked: list[tuple[str, float]]) -> list[Hit]:
        """The chunks of (chunk_id, score) pairs, in that order; for an engine that ranks them elsewhere."""
        with closing(self._connect()) as con:
            return _hits(con, book_id, ranked)

    def books(self) -> list[str]:
        with closing(self._connect()) as con:
            return [r[0] for r in con.execute("SELECT book_id FROM books ORDER BY book_id")]

    def search(self, book_id: str, question: str, k: int = 6) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        table = _fts(book_id)
        started = time.perf_counter()
        with closing(self._connect()) as con:
            if not con.execute("SELECT 1 FROM books WHERE book_id = ?", (book_id,)).fetchone():
                raise BookNotLoaded(f"{book_id} is not in {self.db_path}: run `python -m app.search.index {book_id}`")
            match = match_expression(question)
            if match is None:
                return []
            ranked = con.execute(
                f"SELECT chunk_id, -bm25({table}) FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}), rowid LIMIT ?",
                (match, k),
            ).fetchall()
            hits = _hits(con, book_id, ranked)
        log.debug("search %s %r: %d hits in %.1f ms", book_id, question, len(hits), 1000 * (time.perf_counter() - started))
        return hits
