"""A small web page to try the search by hand (development tool, not the product API).

Usage:
    uv run python -m app.dev_ui              # http://127.0.0.1:8000
    uv run python -m app.dev_ui --port 8100

It only listens on this computer (127.0.0.1) because the books are copyrighted.
The page asks two JSON endpoints: /api/books and /api/search?book=&q=&k=.
Standard library only; the real API of the product (phase 6) is a separate thing.
"""

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from app.analysis.pipeline import query_tokens
from app.analysis.tokens import search_tokens
from app.search import BookNotLoaded, SearchBackend, open_search

PAGE = Path(__file__).with_name("dev_ui.html")
BOOKS = Path("data/books")
MAX_K = 20
WORD_EDGES = ".،؛:؟!()«»\"'[]{}؟?!"


def book_title(book_id: str) -> str:
    """The first heading of the book (its cover title), or the id."""
    try:
        outline = json.loads((BOOKS / book_id / "structure.json").read_text(encoding="utf-8"))["outline"]
        return outline[0]["text"] if outline else book_id
    except (OSError, KeyError, ValueError):
        return book_id


def marked_words(text: str, tokens: set[str]) -> list[str]:
    """The words of `text` that the question found (same search tokens), to highlight them."""
    found = []
    for word in dict.fromkeys(text.split()):
        stripped = word.strip(WORD_EDGES)
        if stripped and tokens & set(search_tokens(stripped)):
            found.append(stripped)
    return found


def search_response(engine: SearchBackend, book: str, question: str, k: int) -> dict:
    started = time.perf_counter()
    hits = engine.search(book, question, k)
    tokens = list(dict.fromkeys(query_tokens(question)))
    wanted = set(tokens)
    return {
        "book": book,
        "question": question,
        "tokens": tokens,
        "ms": round(1000 * (time.perf_counter() - started), 1),
        "hits": [
            {
                "rank": rank,
                "chunk_id": h.chunk_id,
                "score": round(h.score, 2),
                "pages": h.pages,
                "path": h.path,
                "core": h.core,
                "text": h.text,
                "marks": marked_words(h.core, wanted),
            }
            for rank, h in enumerate(hits, start=1)
        ],
    }


def make_handler(engine: SearchBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # no line per request
            pass

        def send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, data: dict) -> None:
            self.send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/books":
                try:
                    ids = engine.books()
                except BookNotLoaded as error:
                    return self.send_json(404, {"error": str(error)})
                self.send_json(200, {"books": [{"id": i, "title": book_title(i)} for i in ids]})
            elif url.path == "/api/search":
                book = (query.get("book") or [""])[0]
                question = (query.get("q") or [""])[0].strip()
                try:
                    k = max(1, min(MAX_K, int((query.get("k") or ["6"])[0])))
                except ValueError:
                    return self.send_json(400, {"error": "k must be a number"})
                if not re.fullmatch(r"[A-Za-z0-9_]+", book):
                    return self.send_json(400, {"error": "choose a book"})
                try:
                    self.send_json(200, search_response(engine, book, question, k))
                except BookNotLoaded as error:
                    self.send_json(404, {"error": str(error)})
            else:
                self.send_json(404, {"error": "not found"})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: the page shows copyrighted book text; do not open it to a network you do not trust")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(open_search()))
    print(f"search page: http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
