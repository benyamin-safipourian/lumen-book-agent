"""The contract of the search: what the agent sees, whatever engine is behind it.

The first engine is BM25 in SQLite (app/search/sqlite_bm25.py). A later one
(BM25 + embeddings in Qdrant, D12/D30) must give the same answer in the same
shape, so the agent and the API never change.
"""

from dataclasses import dataclass
from typing import Protocol


class BookNotLoaded(LookupError):
    """The book is not in the search index (run `python -m app.search.index`)."""


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    book_id: str
    text: str  # what the model and the student read (core + the overlap)
    core: str  # the chunk without the overlap
    path: list[str]  # headings above it, biggest first
    pages: list[int]  # PDF pages it covers
    score: float  # bigger is better; only comparable inside one answer


class SearchBackend(Protocol):
    def search(self, book_id: str, question: str, k: int = 6) -> list[Hit]:
        """The k best chunks of one book for a question, best first; [] when nothing matches."""
        ...

    def books(self) -> list[str]:
        """The books that can be searched."""
        ...
