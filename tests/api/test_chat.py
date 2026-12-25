"""POST /v1/chat and GET /health (D26): the contract, the key, the log. No LLM key, no network."""

import asyncio
import gc
import json
import logging
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.agent.agent import NOT_FOUND, OFF_TOPIC, Answer, Source
from app.agent.llm import Reply, ToolCall
from app.api.main import ChatRequest, create_app, to_response
from app.api.questions import QuestionStore
from app.search import Hit
from app.search.sqlite_bm25 import SqliteBM25
from tests.agent.test_agent import scripted, search_call, streaming
from tests.search.helpers import make_book

KEY = {"X-Internal-Key": "secret-key"}
BODY = {"book_id": "b1", "question": "حلزون چیست؟"}


@pytest.fixture
def api(tmp_path):
    """(client, llm): the LLM is whatever the test puts in llm[0]."""
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))
    llm = [None]

    def factory(stream=False):
        if isinstance(llm[0], Exception):
            raise llm[0]
        return llm[0]

    return TestClient(create_app(engine, factory, internal_key="secret-key")), llm


def good_llm():
    return scripted(search_call("حلزون"), Reply("حلزون پیام صدا را می‌فرستد [1]."))


def test_the_answer_has_exactly_the_fields_of_the_contract(api):
    client, llm = api
    llm[0] = good_llm()
    response = client.post("/v1/chat", json=BODY, headers=KEY)  # no history, no reader
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"answer_md", "citations", "case", "trace_id"}
    assert data["case"] == "in_book" and len(data["trace_id"]) == 12
    assert "[ص ۶]" in data["answer_md"] and "[1]" not in data["answer_md"]  # the page, in Persian digits
    assert [set(c) for c in data["citations"]] == [{"page", "snippet"}]
    assert data["citations"][0]["page"] == 6 and "حلزون" in data["citations"][0]["snippet"]


def test_a_source_on_two_pages_is_cited_as_a_range_and_with_its_first_page():
    hit = Hit("b:1:0", "b", "متن", "هسته", ["ف"], [28, 29], 1.0)
    result = Answer("جواب [1].", [Source(1, hit)], ["q"])
    data = to_response(result, "t").model_dump()
    assert data["answer_md"] == "جواب [ص ۲۸–۲۹]." and data["citations"] == [{"page": 28, "snippet": "هسته"}]


def test_a_formula_is_not_cut_in_the_snippet_and_a_cube_root_is_not_a_citation():
    formula = r"$x=\sqrt[1]{y}$"
    hit = Hit("b:1:0", "b", "متن", "الف" * 48 + formula + " ادامه", ["ف"], [28], 1.0)  # the formula stands on the 150th letter
    data = to_response(Answer(formula + " [1]", [Source(1, hit)], ["q"]), "t")
    assert data.answer_md == formula + " [ص ۲۸]" and data.citations[0].snippet.endswith(formula)


def test_history_and_the_selected_text_reach_the_model(api):
    client, llm = api
    llm[0] = good_llm()
    body = {**BODY, "history": [{"role": "user", "content": "سؤال قبلی"}, {"role": "assistant", "content": "جواب قبلی"}],
            "reader": {"current_page": 6, "selected_text": "حلزون گوش"}}
    assert client.post("/v1/chat", json=body, headers=KEY).status_code == 200
    first_call = llm[0].asked[0][0]
    assert [m["content"] for m in first_call[1:3]] == ["سؤال قبلی", "جواب قبلی"]
    assert "حلزون گوش" in first_call[-1]["content"] and first_call[-1]["content"].startswith("حلزون چیست؟")


def test_not_in_the_book_and_an_answer_without_a_citation_are_both_not_in_book(api):
    client, llm = api
    llm[0] = scripted(search_call("هیچ"), Reply(NOT_FOUND))
    data = client.post("/v1/chat", json=BODY, headers=KEY).json()
    assert data["case"] == "not_in_book" and data["answer_md"] == NOT_FOUND and data["citations"] == []
    llm[0] = scripted(search_call("حلزون"), Reply("یک جواب از خودم، بدون منبع."))
    data = client.post("/v1/chat", json=BODY, headers=KEY).json()
    assert data["case"] == "not_in_book" and "از خودم" not in data["answer_md"]  # an ungrounded answer is not shown


def test_a_question_to_the_student_is_shown_as_the_case_clarify(api):
    client, llm = api
    llm[0] = scripted(Reply("", [ToolCall("a", "ask_student", {"question": "منظورت کدام جمله است؟"})]))
    data = client.post("/v1/chat", json=BODY, headers=KEY).json()
    assert data["case"] == "clarify" and data["answer_md"] == "منظورت کدام جمله است؟" and data["citations"] == []


def test_an_answer_with_a_part_from_outside_the_book_has_its_own_case(api):
    client, llm = api
    llm[0] = scripted(search_call("حلزون"), Reply("کتاب این را می\u200cگوید [1].\n\n**خارج از متن کتاب:** توضیح کوتاه."))
    data = client.post("/v1/chat", json=BODY, headers=KEY).json()
    assert data["case"] == "prerequisite" and len(data["citations"]) == 1 and "خارج از متن کتاب" in data["answer_md"]


def test_an_off_topic_question_is_refused_politely(api):
    client, llm = api
    llm[0] = scripted(search_call("فوتبال"), Reply("", [ToolCall("o", "off_topic", {})]))
    data = client.post("/v1/chat", json=BODY, headers=KEY).json()
    assert data["case"] == "off_topic" and data["answer_md"] == OFF_TOPIC.format(book="همین کتاب") and data["citations"] == []


# --- who may ask ------------------------------------------------------------------


def test_without_the_right_key_nobody_is_let_in_but_health_is_open(api):
    client, llm = api
    llm[0] = good_llm()
    assert client.post("/v1/chat", json=BODY).status_code == 401
    assert client.post("/v1/chat", json=BODY, headers={"X-Internal-Key": "wrong"}).status_code == 401
    assert llm[0].asked == []  # the LLM was never called
    health = client.get("/health")
    assert health.status_code == 200 and health.json() == {"status": "ok", "books": 1, "queued_jobs": 0}


def test_an_agent_without_INTERNAL_KEY_refuses_everyone(tmp_path):
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))
    client = TestClient(create_app(engine, lambda: None, internal_key=""))
    assert client.post("/v1/chat", json=BODY, headers={"X-Internal-Key": ""}).status_code == 503
    assert client.post("/v1/chat", json=BODY, headers=KEY).status_code == 503


def test_health_works_before_any_book_is_indexed(tmp_path):
    client = TestClient(create_app(SqliteBM25(tmp_path / "nothing.db"), lambda: None, internal_key="k"))
    assert client.get("/health").json() == {"status": "ok", "books": 0, "queued_jobs": 0}


def test_the_swagger_page_is_there(api):
    assert api[0].get("/docs").status_code == 200


# --- bad requests and failures ----------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"book_id": "b1"},
        {**BODY, "question": "   "},
        {**BODY, "question": "ا" * 2001},
        {**BODY, "book_id": "b1; drop"},
        {**BODY, "history": [{"role": "system", "content": "x"}]},
        {**BODY, "history": [{"role": "user", "content": "x"}] * 21},
    ],
)
def test_wrong_requests_are_422_and_never_reach_the_llm(api, body):
    client, llm = api
    llm[0] = good_llm()
    assert client.post("/v1/chat", json=body, headers=KEY).status_code == 422
    assert llm[0].asked == []


def test_a_wrong_book_is_404_without_a_call_to_the_llm(api):
    client, llm = api
    llm[0] = good_llm()
    response = client.post("/v1/chat", json={**BODY, "book_id": "nope"}, headers=KEY)
    assert response.status_code == 404 and "app.search.index" in response.json()["detail"]
    assert llm[0].asked == []


def test_llm_settings_missing_is_503_and_a_failing_llm_is_502_without_the_key(api, monkeypatch):
    client, llm = api
    llm[0] = RuntimeError("missing in .env or the environment: DEEPSEEK_MODEL")
    assert client.post("/v1/chat", json=BODY, headers=KEY).status_code == 503
    monkeypatch.setattr("app.agent.llm.load_config", lambda: type("C", (), {"api_key": "sk-secret"})())
    llm[0] = ConnectionError("failed with sk-secret")
    response = client.post("/v1/chat", json=BODY, headers=KEY)
    assert response.status_code == 502 and "sk-secret" not in response.text


# --- the log ----------------------------------------------------------------------


def test_every_question_leaves_one_json_line_with_the_trace_id_and_not_the_question(api, caplog):
    client, llm = api
    llm[0] = good_llm()
    with caplog.at_level(logging.INFO, logger="lumen.api"):
        data = client.post("/v1/chat", json=BODY, headers=KEY).json()
        llm[0] = RuntimeError("missing in .env")
        client.post("/v1/chat", json=BODY, headers=KEY)
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "lumen.api"]
    assert len(lines) == 2
    assert lines[0]["trace_id"] == data["trace_id"] and lines[0]["case"] == "in_book" and lines[0]["status"] == 200
    assert lines[0]["searches"] == 1 and lines[0]["book_id"] == "b1" and lines[0]["ms"] >= 0
    assert [s["tools"] for s in lines[0]["steps"]] == [["search_book"], []]  # which step was slow
    assert lines[1]["status"] == 503 and lines[1]["case"] is None
    assert "حلزون" not in json.dumps(lines, ensure_ascii=False)  # the question belongs to the student


# --- the answer while it is written (D84) ---------------------------------------------------------

GOOD = search_call("حلزون"), Reply("حلزون پیام صدا را می‌فرستد [1]. تمام.")


def read_events(response):
    """[(event, data)] of a stream; the comments sent while the model thinks are left out."""
    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = [b.split("\n") for b in response.text.split("\n\n") if b.startswith("event: ")]
    return [(name.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for name, data in blocks]


def test_the_stream_tells_the_stages_then_the_text_then_the_same_answer_as_chat(api):
    client, llm = api
    llm[0] = streaming(*GOOD)
    response = client.post("/v1/chat/stream", json=BODY, headers=KEY)
    events = read_events(response)
    assert [d["stage"] for e, d in events if e == "stage"] == ["thinking", "searching", "writing"]
    text = "".join(d["text"] for e, d in events if e == "text")
    assert text == "حلزون پیام صدا را می‌فرستد [ص ۶]. تمام."
    assert response.text.count(": \n\n") >= 2  # signs of life while the model thinks
    llm[0] = scripted(*GOOD)
    same = client.post("/v1/chat", json=BODY, headers=KEY).json()
    name, done = events[-1]
    assert name == "done" and {**done, "trace_id": 0} == {**same, "trace_id": 0} and done["answer_md"] == text


def test_an_answer_without_a_source_is_not_even_seen_for_a_moment(api):
    client, llm = api
    llm[0] = streaming(search_call("حلزون"), Reply("یک جواب از خودم، بدون منبع."))
    response = client.post("/v1/chat/stream", json=BODY, headers=KEY)
    assert "از خودم" not in response.text and read_events(response)[-1][1]["case"] == "not_in_book"


def test_what_is_refused_before_the_start_has_its_own_status(api):
    client, llm = api
    llm[0] = streaming(*GOOD)
    assert client.post("/v1/chat/stream", json=BODY).status_code == 401
    assert client.post("/v1/chat/stream", json={**BODY, "question": " "}, headers=KEY).status_code == 422
    assert client.post("/v1/chat/stream", json={**BODY, "book_id": "nope"}, headers=KEY).status_code == 404
    llm[0] = RuntimeError("missing in .env")
    assert client.post("/v1/chat/stream", json=BODY, headers=KEY).status_code == 503


def test_an_llm_that_breaks_off_ends_the_stream_with_an_error_without_the_key(api, monkeypatch):
    client, llm = api
    monkeypatch.setattr("app.agent.llm.load_config", lambda: type("C", (), {"api_key": "sk-secret"})())

    def breaks(messages, tools, timeout):
        yield ""
        raise ConnectionError("failed with sk-secret")

    llm[0] = breaks
    response = client.post("/v1/chat/stream", json=BODY, headers=KEY)
    name, error = read_events(response)[-1]
    assert name == "error" and error["status"] == 502 and "sk-secret" not in response.text


@pytest.mark.parametrize("moment", ["thinking", "searching", "writing"])
def test_a_student_who_leaves_stops_the_llm_at_once_and_the_question_is_still_noted(api, moment):
    client, llm = api
    closed, sent = [], []
    llm[0] = streaming(search_call("حلزون"), Reply("حلزون [1] " + "ا" * 5000), closed=closed)
    endpoint = next(r.endpoint for r in client.app.routes if r.path == "/v1/chat/stream")

    async def leave():
        gone = asyncio.Event()

        async def receive():
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message.get("body", b"").decode("utf-8"))
            if f'"{moment}"' in sent[-1]:
                gone.set()

        await endpoint(ChatRequest(**BODY, user_id="u1"))({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)

    gc.disable()  # it must not be the garbage collector that stops the LLM
    try:
        asyncio.run(leave())
        assert len(closed) in {"thinking": (0, 1), "searching": (1, 2), "writing": (2,)}[moment] and len(sent) < 1000
        noted = client.get("/v1/questions", headers=KEY).json()[0]
    finally:
        gc.enable()
    assert noted["status"] == 499 and noted["answer"] is None and noted["ms"] is not None


# --- the limit of a user and the record of the questions (D85) ------------------------------------


def limited(tmp_path, llm, per_day):
    engine = SqliteBM25(tmp_path / "lumen.db")
    engine.load_book(make_book(tmp_path))
    return TestClient(create_app(engine, lambda stream=False: llm[0], internal_key="secret-key", questions=QuestionStore(tmp_path / "q.db", per_day)))


@pytest.mark.parametrize("path", ["/v1/chat", "/v1/chat/stream"])
def test_a_user_over_the_daily_limit_gets_429_in_persian_and_costs_nothing(tmp_path, path):
    llm = [None]
    client = limited(tmp_path, llm, 2)
    ask = lambda **who: client.post(path, json={**BODY, **who}, headers=KEY)  # noqa: E731
    for _ in range(2):
        llm[0] = good_llm()
        assert ask(user_id="u1").status_code == 200
    llm[0] = good_llm()
    refused = ask(user_id="u1")
    assert refused.status_code == 429 and "سقف ۲ سؤال" in refused.json()["detail"] and llm[0].asked == []
    assert ask(user_id="u2").status_code == 200  # another student
    llm[0] = good_llm()
    assert ask().status_code == 200  # the backend sent no user: no limit


def test_the_limit_comes_from_the_environment_and_is_30(monkeypatch, tmp_path):
    monkeypatch.setattr("app.api.main.read_env_file", dict)
    seen = []
    monkeypatch.setattr("app.api.main.QuestionStore", lambda path, per_day: seen.append(per_day))
    for value in (None, "", "50", "0"):
        monkeypatch.delenv("MAX_QUESTIONS_PER_DAY", raising=False)
        if value is not None:
            monkeypatch.setenv("MAX_QUESTIONS_PER_DAY", value)
        create_app(SqliteBM25(tmp_path / "x.db"), internal_key="k")
    assert seen == [30, 30, 50, 0]


def test_the_owner_sees_the_path_of_a_question_and_what_it_cost(api):
    client, llm = api
    llm[0] = scripted(search_call("حلزون"), Reply("حلزون پیام صدا را می‌فرستد [1].", [], 1000, 100))
    trace_id = client.post("/v1/chat", json={**BODY, "user_id": "u1"}, headers=KEY).json()["trace_id"]
    (row,) = client.get("/v1/questions", params={"trace_id": trace_id}, headers=KEY).json()
    assert (row["question"], row["user_id"], row["status"], row["kind"]) == ("حلزون چیست؟", "u1", 200, "in_book") and "[ص ۶]" in row["answer"]
    assert row["path"]["queries"] == ["حلزون"] and row["path"]["sources"][0]["pages"] == [6] and row["path"]["sources"][0]["cited"]
    assert [s["tools"] for s in row["path"]["steps"]] == [["search_book"], []]
    assert client.get("/v1/usage", headers=KEY).json() == [
        {"user_id": "u1", "book_id": "b1", "questions": 1, "tokens_in": 1000, "tokens_out": 100, "dollars": 0.000195}]
    assert client.get("/v1/questions", params={"user_id": "u2"}, headers=KEY).json() == []


def test_the_questions_need_the_key_and_the_page_itself_holds_nothing(api):
    client, _ = api
    assert client.get("/v1/questions").status_code == client.get("/v1/usage").status_code == 401
    page = client.get("/admin")
    assert page.status_code == 200 and 'dir="rtl"' in page.text and "default-src 'none'" in page.headers["content-security-policy"]
    assert "innerHTML" not in page.text and "://" not in page.text  # questions are shown as text; nothing comes from outside


@pytest.mark.parametrize("step", ["start", "finish"])
@pytest.mark.parametrize("path", ["/v1/chat", "/v1/chat/stream"])
def test_a_broken_record_does_not_take_the_answer_from_the_student(api, monkeypatch, path, step):
    client, llm = api
    llm[0] = good_llm()
    monkeypatch.setattr(QuestionStore, step, lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("disk is full")))
    response = client.post(path, json={**BODY, "user_id": "u1"}, headers=KEY)
    assert response.status_code == 200 and "in_book" in response.text and "disk is full" not in response.text
