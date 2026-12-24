"""Search over the chunks of a book. `open_search()` gives the engine named in SEARCH_BACKEND."""

import os
from pathlib import Path

from app.search.base import BookNotLoaded, Hit, SearchBackend

DEFAULT_DB = Path("data/lumen.db")

__all__ = ["BookNotLoaded", "Hit", "SearchBackend", "db_path", "open_search"]


def db_path() -> Path:
    """The search database: LUMEN_DB, or data/lumen.db. Used by the loader and the search alike."""
    return Path(os.environ.get("LUMEN_DB", DEFAULT_DB))


def open_search() -> SearchBackend:
    """The search engine chosen by the environment (SEARCH_BACKEND, LUMEN_DB)."""
    backend = os.environ.get("SEARCH_BACKEND", "sqlite")
    if backend == "sqlite":
        from app.search.sqlite_bm25 import SqliteBM25

        return SqliteBM25(db_path())
    if backend == "hybrid":  # BM25 + vectors in Qdrant (D73)
        from app.search.hybrid import Hybrid
        from app.search.sqlite_bm25 import SqliteBM25

        return Hybrid(SqliteBM25(db_path()))
    raise ValueError(f"unknown SEARCH_BACKEND {backend!r} (sqlite or hybrid)")
