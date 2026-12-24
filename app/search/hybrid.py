"""Hybrid search (D73): BM25 in SQLite + e5 vectors in Qdrant, fused by their ranks (RRF).

* SQLite stays the home of the chunks (text, pages, headings) and of the BM25 tokens; Qdrant holds
  only one vector per chunk, with its book id, in one collection per embedding model.
* Qdrant runs as its own server (QDRANT_URL, a container in docker-compose.yml): the API and the
  worker use it at once. Without QDRANT_URL it opens data/qdrant in this process, which locks the
  folder: fine for one process (eval, app.search.index), not for the API and the worker together.
* RRF: each list gives a chunk 1 / (60 + rank); the sums decide. Ranks, not scores, because a
  BM25 score and a cosine cannot be compared.
* When Qdrant or the embedding server is down, a search answers with BM25 alone and logs a warning
  (the owner's choice): a weaker answer beats an error. Loading a book still fails, so its job says so.
"""

import logging
import os
import uuid
from collections.abc import Callable
from pathlib import Path

from app.analysis.pipeline import lexical_tokens
from app.search.base import BookNotLoaded, Hit
from app.search.sqlite_bm25 import SqliteBM25

log = logging.getLogger("lumen.search")

CANDIDATES = 20  # from each list, before fusing
RRF_K = 60  # the constant of the RRF paper; damps the weight of the very first ranks
DEFAULT_PATH = Path("data/qdrant")


def open_qdrant():
    from qdrant_client import QdrantClient

    url = os.environ.get("QDRANT_URL")
    # 60 s, not 5: storing a whole book at once can take longer on a slow disk.
    # shortcut: a frozen (not stopped) Qdrant holds a search for 60 s too, give searches their own client if it happens
    return QdrantClient(url=url, timeout=60) if url else QdrantClient(path=os.environ.get("QDRANT_PATH", str(DEFAULT_PATH)))


def rrf(*rankings: list[str], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one, best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # Qdrant ids must be numbers or UUIDs


class Hybrid:
    def __init__(self, bm25: SqliteBM25, client=None,
                 embed_passages: Callable[[list[str]], list[list[float]]] | None = None,
                 embed_query: Callable[[str], list[float]] | None = None,
                 collection: str | None = None, dim: int | None = None):
        from app.search import embed

        self.bm25 = bm25
        self.client = client if client is not None else open_qdrant()
        self.embed_passages = embed_passages or embed.embed_passages
        self.embed_query = embed_query or embed.embed_query
        self.collection = collection or "chunks_" + embed.MODEL.split("/")[-1].replace("-", "_")  # a new model, a new collection
        self.dim = dim or embed.DIM

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))
            self.client.create_payload_index(self.collection, "book_id", models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _of_book(book_id: str):
        from qdrant_client import models

        return models.Filter(must=[models.FieldCondition(key="book_id", match=models.MatchValue(value=book_id))])

    def _vector_count(self, book_id: str) -> int:
        return self.client.count(self.collection, count_filter=self._of_book(book_id), exact=True).count

    # --- loading ----------------------------------------------------------------

    def load_book(self, book_dir: Path, force: bool = False) -> str:
        """BM25 first (it checks chunks.json), then the vectors when the book changed or they are missing."""
        import json

        from qdrant_client import models

        status = self.bm25.load_book(book_dir, force=force)
        chunks = json.loads((book_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]
        book_id = book_dir.name
        self._ensure_collection()
        if status == "unchanged" and self._vector_count(book_id) == len(chunks):
            return "unchanged"
        vectors = self.embed_passages([" ".join(c["path"]) + "\n" + c["core"] for c in chunks])  # what BM25 indexes too
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._of_book(book_id)))
        self.client.upsert(self.collection, points=[
            models.PointStruct(id=_point_id(c["id"]), vector=v, payload={"book_id": book_id, "chunk_id": c["id"]})
            for c, v in zip(chunks, vectors)
        ])
        return "loaded"

    def delete_book(self, book_id: str) -> bool:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._of_book(book_id)))
        return self.bm25.delete_book(book_id)

    # --- searching --------------------------------------------------------------

    def books(self) -> list[str]:
        return self.bm25.books()

    def search(self, book_id: str, question: str, k: int = 6) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        lexical = self.bm25.search(book_id, question, CANDIDATES)  # also raises BookNotLoaded
        if not lexical_tokens(question):
            return []  # only stopwords: nothing to look for, the same answer as BM25 alone
        from qdrant_client.http.exceptions import ApiException

        from app.search.embed import EmbedServiceDown

        try:
            if not self.client.collection_exists(self.collection):
                raise BookNotLoaded(f"{book_id} has no vectors: run `python -m app.search.index {book_id}`")
            dense = self.client.query_points(self.collection, query=self.embed_query(question),
                                             query_filter=self._of_book(book_id), limit=CANDIDATES).points
        except (EmbedServiceDown, ApiException) as error:  # only these: a bug must not pass for an outage
            log.warning("search %s: BM25 alone, the vector search is down: %s", book_id, str(error) or repr(error))
            return lexical[:k]
        fused = rrf([h.chunk_id for h in lexical], [p.payload["chunk_id"] for p in dense])[:k]
        return self.bm25.hits(book_id, fused)
