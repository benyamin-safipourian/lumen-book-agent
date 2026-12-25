"""The search page for development (app/dev_ui/server.py): its two JSON endpoints and the page."""

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import app.dev_ui.server as ui
from app.agent.llm import Reply, ToolCall
from app.search.sqlite_bm25 import SqliteBM25
from tests.agent.test_agent import search_call, streaming
from tests.search.helpers import MARKDOWN, make_book


@pytest.fixture
def server(tmp_path, monkeypatch):
    structure = tmp_path / "shown" / "b1"
    structure.mkdir(parents=True)
    (structure / "structure.json").write_text(json.dumps({"outline": [{"text": "کتاب نمونه"}], "source": "my book.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ui, "BOOKS", tmp_path / "shown")
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler(engine))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def get(base, path, headers=None, **params):
    url = base + path + ("?" + urllib.parse.urlencode(params) if params else "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def get_json(base, path, headers=None, **params):
    status, headers, body = get(base, path, headers, **params)
    assert "application/json" in headers["Content-Type"]
    return status, json.loads(body)


def test_the_page_is_right_to_left_and_reads_the_two_endpoints(server):
    status, headers, body = get(server, "/")
    page = body.decode("utf-8")
    assert status == 200 and "text/html" in headers["Content-Type"]
    assert 'dir="rtl"' in page and "/api/books" in page and "/api/search" in page
    assert "http://" not in page.replace("http://127", "")  # nothing is loaded from outside


def test_books_have_a_title_or_their_id(server):
    status, data = get_json(server, "/api/books")
    assert status == 200 and data["books"] == [{"id": "b1", "title": "کتاب نمونه", "source": "my book.pdf"}]


def test_search_returns_hits_with_the_words_to_highlight(server):
    status, data = get_json(server, "/api/search", book="b1", q="حلزون صدا", k=2)
    assert status == 200 and 1 <= len(data["hits"]) <= 2
    first = data["hits"][0]
    assert first["rank"] == 1 and first["path"][-1] == "گفتار ۳ شنوایی" and first["pages"] == [6]
    assert "حلزون" in first["marks"] and "حلزون" in first["core"]
    assert data["tokens"] == ["حلزون", "صدا"] and data["ms"] >= 0


def test_a_question_with_nothing_to_search_gives_no_hits_not_an_error(server):
    status, data = get_json(server, "/api/search", book="b1", q="و در از")
    assert status == 200 and data["hits"] == [] and data["tokens"] == []


def test_k_is_limited_and_must_be_a_number(server):
    status, data = get_json(server, "/api/search", book="b1", q="پیام", k=999)
    assert status == 200 and len(data["hits"]) <= ui.MAX_K
    assert get_json(server, "/api/search", book="b1", q="پیام", k="x")[0] == 400
    assert get_json(server, "/api/search", book="b1", q="پیام", k=0)[0] == 200  # at least 1


@pytest.mark.parametrize("params, status", [({"q": "پیام"}, 400), ({"book": "b1; drop", "q": "پیام"}, 400), ({"book": "nope", "q": "پیام"}, 404)])
def test_wrong_requests_get_a_clear_error(server, params, status):
    code, data = get_json(server, "/api/search", **params)
    assert code == status and data["error"]


def test_unknown_path_is_404(server):
    assert get_json(server, "/api/other")[0] == 404


def test_marked_words_use_the_same_tokens_as_the_search():
    assert ui.marked_words("جانوران چشم‌های مرکب دارند.", {"جانور"}) == ["جانوران"]
    assert ui.marked_words("هیچ چیز", {"جانور"}) == []


def test_book_info_falls_back_to_the_id(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "BOOKS", tmp_path)
    assert ui.book_info("missing") == {"id": "missing", "title": "missing", "source": "missing"}


# --- the agent (/api/ask) ----------------------------------------------------------

ASK = {"X-Ask": "1"}  # what the page sends; a web page from elsewhere cannot


def fake_llm(*replies):
    queue = list(replies)
    return lambda messages, tools, timeout: queue.pop(0)


@pytest.fixture
def ask_server(tmp_path):
    """A server whose LLM is whatever the test puts in `llm[0]`."""
    llm = [None]
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))

    def factory(stream=False):
        if isinstance(llm[0], Exception):
            raise llm[0]
        return llm[0]

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler(engine, factory))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", llm
    httpd.shutdown()
    httpd.server_close()


def get_answer(base, **params):
    status, headers, body = get(base, "/api/ask", ASK, **params)
    assert "application/x-ndjson" in headers["Content-Type"]
    return status, [json.loads(line) for line in body.decode("utf-8").splitlines()]


def test_ask_gives_the_answer_with_its_sources_and_pages(ask_server):
    base, llm = ask_server
    llm[0] = fake_llm(Reply("", [ToolCall("1", "search_book", {"query": "حلزون"})]), Reply("حلزون پیام صدا را می‌فرستد [1]."))
    status, events = get_answer(base, book="b1", q="حلزون چیست؟")
    data = events[-1]["done"]
    assert [e["stage"] for e in events if "stage" in e] == ["thinking", "searching"]
    assert status == 200 and data["found"] and data["queries"] == ["حلزون"]
    assert data["answer"].endswith("[1].") and [s["number"] for s in data["sources"]] == [1]
    assert data["sources"][0]["pages"] == [6] and "حلزون" in data["sources"][0]["text"]


def test_ask_says_when_the_book_has_no_answer(ask_server):
    base, llm = ask_server
    llm[0] = fake_llm(Reply("", [ToolCall("1", "search_book", {"query": "هیچی"})]), Reply("این موضوع در این کتاب پیدا نشد."))
    status, events = get_answer(base, book="b1", q="چیزی")
    data = events[-1]["done"]
    assert status == 200 and data["found"] is False and data["sources"] == []


@pytest.mark.parametrize("params, status", [({"q": "پیام"}, 400), ({"book": "b1"}, 400), ({"book": "b1", "q": "  "}, 400), ({"book": "nope", "q": "پیام"}, 404)])
def test_ask_wrong_requests(ask_server, params, status):
    base, llm = ask_server
    llm[0] = fake_llm(Reply("", [ToolCall("1", "search_book", {"query": "پیام"})]))
    assert get_json(base, "/api/ask", ASK, **params)[0] == status


def test_ask_without_llm_settings_is_503_and_a_failing_llm_is_502_without_the_key(ask_server, monkeypatch):
    base, llm = ask_server
    llm[0] = RuntimeError("missing in .env or the environment: DEEPSEEK_MODEL")
    status, data = get_json(base, "/api/ask", ASK, book="b1", q="پیام")
    assert status == 503 and "DEEPSEEK_MODEL" in data["error"]
    monkeypatch.setattr("app.agent.llm.load_config", lambda: type("C", (), {"api_key": "sk-secret"})())
    llm[0] = ConnectionError("failed with key sk-secret at the server")
    status, data = get_json(base, "/api/ask", ASK, book="b1", q="پیام")
    assert status == 502 and "sk-secret" not in data["error"] and "ConnectionError" in data["error"]


def test_ask_writes_the_answer_piece_by_piece_and_tells_when_the_llm_breaks_off(ask_server):
    base, llm = ask_server
    llm[0] = streaming(search_call("حلزون"), Reply("حلزون پیام صدا را می‌فرستد [1]. تمام."))
    events = get_answer(base, book="b1", q="حلزون چیست؟")[1]
    assert "".join(e.get("text", "") for e in events) == events[-1]["done"]["answer"] and sum("text" in e for e in events) > 3
    llm[0] = streaming(search_call("حلزون"))  # nothing left for the second call
    assert "error" in get_answer(base, book="b1", q="حلزون چیست؟")[1][-1]


def test_the_page_has_the_ask_button_and_the_answer_with_source_links():
    page = ui.PAGE.read_text(encoding="utf-8")
    assert 'id="ask"' in page and "/api/ask" in page and "src-" in page


def test_a_page_from_elsewhere_cannot_use_the_server(ask_server):
    base, llm = ask_server
    llm[0] = fake_llm(Reply("", [ToolCall("1", "search_book", {"query": "پیام"})]))
    evil = {"Host": "evil.example"}
    assert get(base, "/", evil)[0] == 403
    assert get_json(base, "/api/books", evil)[0] == 403
    assert get_json(base, "/api/search", evil, book="b1", q="پیام")[0] == 403
    assert get_json(base, "/api/ask", {**evil, **ASK}, book="b1", q="پیام")[0] == 403
    assert get_json(base, "/api/ask", None, book="b1", q="پیام")[0] == 403  # no X-Ask: a blind cross-site request
    assert get_json(base, "/api/books", {"Host": "localhost:8000"})[0] == 200
