"""A small web page to try the search by hand (development tool, not the product API).

Usage:
    uv run python -m app.dev_ui              # http://127.0.0.1:8000
    uv run python -m app.dev_ui --port 8100

It only listens on this computer (127.0.0.1) because the books are copyrighted.
The page asks three JSON endpoints: /api/books, /api/search?book=&q=&k= and /api/ask?book=&q=
(the agent: it calls the LLM of .env and takes about a minute).
Standard library only; the real API of the product (phase 6) is a separate thing.
"""

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from app.agent.agent import answer
from app.agent.config import load_config
from app.agent.llm import LLM, openai_llm
from app.analysis.pipeline import query_tokens
from app.analysis.tokens import search_tokens
from app.search import BookNotLoaded, SearchBackend, open_search

PAGE = Path(__file__).with_name("index.html")
BOOKS = Path("data/books")
MAX_K = 20
WORD_EDGES = ".،؛:؟!()«»\"'[]{}؟?!"


def book_info(book_id: str) -> dict:
    """What the page shows for a book: the first heading (the cover title) and the PDF it came from."""
    try:
        structure = json.loads((BOOKS / book_id / "structure.json").read_text(encoding="utf-8"))
        outline = structure["outline"]
        return {"id": book_id, "title": outline[0]["text"] if outline else book_id, "source": structure.get("source", book_id)}
    except (OSError, KeyError, ValueError):
        return {"id": book_id, "title": book_id, "source": book_id}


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


def ask_response(engine: SearchBackend, llm: LLM, book: str, question: str) -> dict:
    started = time.perf_counter()
    result = answer(question, book, engine, llm)
    return {
        "book": book,
        "question": question,
        "answer": result.text,
        "found": result.found,
        "queries": result.queries,
        "ms": round(1000 * (time.perf_counter() - started)),
        "sources": [
            {"number": s.number, "chunk_id": s.hit.chunk_id, "pages": s.hit.pages, "path": s.hit.path, "text": s.hit.text}
            for s in result.sources
        ],
    }


def _clean_error(error: Exception) -> str:
    """The error for the page: short, and without the API key even if a library put it there."""
    text = f"{type(error).__name__}: {error}"[:300]
    try:
        key = load_config().api_key
    except RuntimeError:
        return text
    return text.replace(key, "***")


def make_handler(engine: SearchBackend, llm_factory=openai_llm):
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
            # A web page from elsewhere must not use this server: not by name (DNS rebinding), and not
            # to spend LLM calls (a cross-site request cannot set a custom header without a preflight).
            host = self.headers.get("Host", "").rsplit(":", 1)[0].strip("[]")
            if host not in ("127.0.0.1", "localhost", "::1"):
                return self.send_json(403, {"error": "forbidden host"})
            url = urlparse(self.path)
            if url.path == "/api/ask" and self.headers.get("X-Ask") != "1":
                return self.send_json(403, {"error": "forbidden"})
            query = parse_qs(url.query)
            if url.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/books":
                try:
                    ids = engine.books()
                except BookNotLoaded as error:
                    return self.send_json(404, {"error": str(error)})
                self.send_json(200, {"books": [book_info(i) for i in ids]})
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
            elif url.path == "/api/ask":
                book = (query.get("book") or [""])[0]
                question = (query.get("q") or [""])[0].strip()
                if not re.fullmatch(r"[A-Za-z0-9_]+", book) or not question:
                    return self.send_json(400, {"error": "choose a book and write a question"})
                try:
                    self.send_json(200, ask_response(engine, llm_factory(), book, question))
                except BookNotLoaded as error:
                    self.send_json(404, {"error": str(error)})
                except RuntimeError as error:  # the settings of the LLM are missing
                    self.send_json(503, {"error": str(error)})
                except Exception as error:  # the LLM did not answer: say so, never crash the page
                    self.send_json(502, {"error": _clean_error(error)})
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
