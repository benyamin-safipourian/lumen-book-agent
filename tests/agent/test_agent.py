"""The agent loop with a scripted LLM: no key, no network (D: pytest passes without an API key)."""

import asyncio
import json
import socket
import threading
import time
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from app.agent import agent as ag
from app.agent.agent import NOT_FOUND, OFF_TOPIC, answer, answer_events
from app.agent.config import LLMConfig, load_config
from app.agent import llm as adapter
from app.agent.llm import Reply, ToolCall, openai_llm
from app.search import BookNotLoaded, Hit


class Engine:
    """Two chunks for the word 'سازش', nothing for anything else."""

    def __init__(self):
        self.calls = []

    def search(self, book_id, question, k=6):
        self.calls.append((book_id, question, k))
        if "سازش" not in question:
            return []
        return [
            Hit("b:1:0", book_id, "سازش گیرنده\u200cها یعنی کم شدن پیام.", "core1", ["فصل ۲", "گفتار ۱"], [28, 29], 5.0),
            Hit("b:2:0", book_id, "گیرنده\u200cهای فشار سازش پیدا می\u200cکنند.", "core2", ["فصل ۲"], [30], 3.0),
        ]

    def books(self):
        return ["b"]


def scripted(*replies):
    """An LLM that gives the replies one by one and remembers what it was asked."""
    asked = []
    queue = list(replies)

    def llm(messages, tools, timeout):
        llm.timeouts.append(timeout)
        asked.append((json.loads(json.dumps(messages)), tools))
        return queue.pop(0)

    llm.asked, llm.timeouts = asked, []
    return llm


def search_call(query, id="c1"):
    return Reply("", [ToolCall(id, "search_book", {"query": query})])


def test_searches_then_answers_with_the_pages_of_the_cited_sources():
    llm = scripted(search_call("سازش گیرنده"), Reply("گیرنده\u200cها با گذشت زمان کمتر پیام می\u200cفرستند [1]."))
    result = answer("سازش گیرنده\u200cها چیست؟", "b", Engine(), llm)
    assert result.found and result.queries == ["سازش گیرنده"]
    assert [(s.number, s.hit.pages) for s in result.sources] == [(1, [28, 29])]  # only [1] is cited
    tool_message = llm.asked[1][0][-1]
    assert tool_message["role"] == "tool" and "[1] (صفحه 28 تا 29" in tool_message["content"] and "[2] (صفحه 30" in tool_message["content"]


def test_a_cube_root_in_latex_is_not_a_citation():
    llm = scripted(search_call("سازش گیرنده"), Reply(r"ریشه $\sqrt[2]{x}$ است [1]."))
    assert [s.number for s in answer("؟", "b", Engine(), llm).sources] == [1]


def test_the_model_may_search_again_with_other_words_and_numbers_go_on():
    engine = Engine()
    llm = scripted(search_call("بو چرا"), search_call("سازش", "c2"), Reply("پاسخ [1] و [2]."))
    result = answer("چرا بو را حس نمی\u200cکنم؟", "b", engine, llm)
    assert result.queries == ["بو چرا", "سازش"] and [s.number for s in result.sources] == [1, 2]
    assert "پیدا نشد" in llm.asked[1][0][-1]["content"]  # the first search found nothing


def test_after_the_last_allowed_search_no_tools_are_offered(monkeypatch):
    monkeypatch.setattr(ag, "MAX_SEARCHES", 3)
    monkeypatch.setattr(ag, "MAX_ROUNDS", 9)
    llm = scripted(search_call("a"), search_call("b", "2"), search_call("c", "3"), Reply(NOT_FOUND))
    result = answer("؟", "b", Engine(), llm)
    assert len(result.queries) == 3 and not result.found and result.text == NOT_FOUND
    assert llm.asked[3][1] is None and llm.asked[2][1] is not None


def test_several_searches_in_one_turn_count_as_one_round():
    both = Reply("", [ToolCall("1", "search_book", {"query": "سازش"}), ToolCall("2", "search_book", {"query": "بو"})])
    llm = scripted(both, search_call("گیرنده", "3"), Reply("پاسخ [1]."))
    result = answer("؟", "b", Engine(), llm)
    assert result.found and result.queries == ["سازش", "بو", "گیرنده"]
    assert llm.asked[1][1] is not None and llm.asked[2][1] is None  # the student does not wait for a third round


def test_a_slow_model_gets_no_new_search_in_the_second_half_of_the_time(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(ag.time, "monotonic", lambda: clock[0])
    replies = scripted(search_call("سازش"), Reply("پاسخ [1].", [], 900, 50))

    def slow(messages, tools, timeout):
        clock[0] += ag.TIME_LIMIT * 0.6
        return replies(messages, tools, timeout)

    result = answer("؟", "b", Engine(), slow)
    assert result.found and replies.asked[1][1] is None  # only time to answer
    assert replies.timeouts == [ag.TIME_LIMIT, pytest.approx(ag.TIME_LIMIT * 0.4)]  # what is left, never more
    assert [s["tools"] for s in result.steps] == [["search_book"], []] and (result.steps[1]["in"], result.steps[1]["out"]) == (900, 50)


def test_a_model_that_keeps_asking_for_tools_still_ends():
    llm = scripted(*[search_call("سازش", str(i)) for i in range(10)])
    result = answer("سازش", "b", Engine(), llm)
    assert len(result.queries) == ag.MAX_ROUNDS and not result.found


def test_answering_without_searching_is_sent_back_once():
    llm = scripted(Reply("از خودم جواب می\u200cدهم."), search_call("سازش"), Reply("از منبع [2]."))
    result = answer("سازش؟", "b", Engine(), llm)
    assert result.found and [s.number for s in result.sources] == [2]
    assert llm.asked[1][0][-1]["content"] == ag.NO_TOOL
    # a model that never searches gets no grounded answer
    stubborn = answer("سازش؟", "b", Engine(), scripted(Reply("الف"), Reply("ب")))
    assert not stubborn.found and stubborn.queries == []


def test_not_in_the_book_and_an_answer_without_citation_are_not_found():
    nothing = answer("چیزی", "b", Engine(), scripted(search_call("هیچ"), Reply(NOT_FOUND)))
    assert not nothing.found and nothing.text == NOT_FOUND and nothing.sources == []
    uncited = answer("سازش", "b", Engine(), scripted(search_call("سازش"), Reply("جواب بدون شماره.")))
    assert not uncited.found and uncited.text == "جواب بدون شماره."
    assert answer("سازش", "b", Engine(), scripted(search_call("سازش"), Reply("منبع [9].")), ).sources == []  # [9] does not exist


def test_wrong_tool_calls_do_not_search():
    engine = Engine()
    bad = Reply("", [ToolCall("x", "delete_book", {"query": "سازش"}), ToolCall("y", "search_book", {"query": "  "})])
    llm = scripted(bad, search_call("سازش"), Reply("[1]"))
    result = answer("سازش", "b", engine, llm)
    assert result.queries == ["سازش"] and [c[1] for c in engine.calls] == ["سازش"]


def test_an_empty_question_is_refused():
    with pytest.raises(ValueError):
        answer("   ", "b", Engine(), scripted())


def test_an_answer_that_also_says_not_found_is_kept_but_the_bare_sentence_with_a_number_is_not():
    half = answer("چیزی", "b", Engine(), scripted(search_call("سازش"), Reply(f"کتاب این را می\u200cگوید [1]. درباره\u200cی بقیه: {NOT_FOUND}")))
    assert half.found and [s.number for s in half.sources] == [1]
    bare = answer("چیزی", "b", Engine(), scripted(search_call("سازش"), Reply(f"{NOT_FOUND} [1].")))
    assert not bare.found


def test_a_vague_question_is_answered_with_a_question_to_the_student():
    def ask(text):
        return Reply("", [ToolCall("a", "ask_student", {"question": text})])

    result = answer("این یعنی چی؟", "b", Engine(), scripted(ask("منظورت کدام جمله است؟")))
    assert result.case == "clarify" and not result.found and result.text == "منظورت کدام جمله است؟" and result.sources == []
    empty = answer("این یعنی چی؟", "b", Engine(), scripted(ask(" "), search_call("سازش"), Reply("جواب [1].")))
    assert empty.found  # an empty question is refused, the model goes on


def test_off_topic_gets_the_fixed_sentence_but_only_after_a_search():
    refuse = Reply("یک شعر", [ToolCall("o", "off_topic", {"text": "یک شعر"})])
    result = answer("یک شعر بگو", "b", Engine(), scripted(search_call("شعر"), refuse))
    assert result.case == "off_topic" and result.text == OFF_TOPIC.format(book="همین کتاب") and result.sources == [] and not result.found
    hasty = answer("سازش؟", "b", Engine(), scripted(refuse, search_call("سازش"), Reply("جواب [1].")))
    assert hasty.found and hasty.queries == ["سازش"]  # refused before looking: sent to the search


def test_a_part_from_outside_the_book_is_kept_only_next_to_a_cited_answer():
    outside = f"**{ag.OUTSIDE}:** توضیح کوتاه."
    result = answer("چیزی", "b", Engine(), scripted(search_call("سازش"), Reply(f"کتاب این را می\u200cگوید [1].\n\n{outside}")))
    assert result.case == "prerequisite" and result.found and [s.number for s in result.sources] == [1]
    alone = answer("چیزی", "b", Engine(), scripted(search_call("سازش"), Reply(outside)))
    assert alone.case == "not_in_book"  # nothing of the book in it: it may be invented


def test_the_model_is_told_the_title_of_the_book(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "BOOKS", tmp_path)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "structure.json").write_text(json.dumps({"title": "شیمی {۲}"}), encoding="utf-8")
    llm = scripted(search_call("شعر"), Reply("", [ToolCall("o", "off_topic", {})]))
    result = answer("یک شعر بگو", "b", Engine(), llm)
    assert "«شیمی {۲}»" in llm.asked[0][0][0]["content"] and "کتاب «شیمی {۲}»" in result.text


def test_the_model_is_told_the_not_found_sentence_and_the_limit():
    assert NOT_FOUND in ag.SYSTEM_PROMPT and f"{ag.MAX_SEARCHES} جست\u200cوجو" in ag.TOOLS[0]["function"]["description"]


# --- settings ---------------------------------------------------------------------


def test_config_comes_from_the_environment_and_never_shows_the_key():
    config = load_config({"GENERAL_API_KEY": "sk-secret", "DEEPSEEK_MODEL": "m1", "base_url": "https://x/v1"})
    assert config.model == "m1" and config.api_base == "https://x/v1"
    assert "sk-secret" not in repr(config)


def test_config_names_what_is_missing_without_showing_values():
    with pytest.raises(RuntimeError) as error:
        load_config({"GENERAL_API_KEY": "sk-secret"})
    assert "DEEPSEEK_MODEL" in str(error.value) and "base_url" in str(error.value) and "sk-secret" not in str(error.value)


def test_a_second_search_that_finds_only_known_chunks_says_so():
    llm = scripted(search_call("سازش"), search_call("سازش گیرنده", "c2"), Reply("[1]"))
    answer("سازش", "b", Engine(), llm)
    assert "قبلا\u064b" in llm.asked[2][0][-1]["content"]


def test_an_unknown_book_costs_no_llm_call():
    llm = scripted()  # it would raise IndexError if it were asked
    with pytest.raises(BookNotLoaded, match="app.search.index"):
        answer("سازش", "wrong", Engine(), llm)
    assert llm.asked == []


# --- the adapter of the openai library (a fake client) --------------------------------


def fake_client(monkeypatch, message, *errors):
    """Replace openai.OpenAI by a client that returns `message` (after the errors) and remembers how it was made and asked."""
    seen = {"tries": 0}
    errors = list(errors)
    adapter._client.cache_clear()
    monkeypatch.setattr(adapter.time, "sleep", lambda s: None)

    class Client:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.chat = NS(completions=NS(create=self.create))

        def create(self, **kwargs):
            seen["request"] = kwargs
            seen["tries"] += 1
            if errors:
                raise errors.pop(0)
            return NS(choices=[NS(message=message)], usage=NS(prompt_tokens=7, completion_tokens=3))

    monkeypatch.setattr("openai.OpenAI", Client)
    return seen


def tool(arguments, id="t1", name="search_book"):
    return NS(id=id, function=NS(name=name, arguments=arguments))


CONFIG = LLMConfig(model="m1", api_base="https://x/v1", api_key="k")


def test_adapter_reads_a_normal_reply_in_the_time_it_is_given_and_sends_no_tools_key(monkeypatch):
    seen = fake_client(monkeypatch, NS(content="سلام", tool_calls=None))
    reply = openai_llm(CONFIG)([{"role": "user", "content": "x"}], None, 40)
    assert reply == Reply("سلام", [], 7, 3)
    assert seen["client"] == {"base_url": "https://x/v1", "api_key": "k", "max_retries": 0} and 39 < seen["request"]["timeout"] <= 40
    assert seen["request"]["model"] == "m1" and "tools" not in seen["request"]  # tools=None is not sent


def test_adapter_sends_a_failed_call_once_more_but_not_one_that_ran_out_of_time(monkeypatch):
    from openai import APIConnectionError, APITimeoutError

    seen = fake_client(monkeypatch, NS(content="سلام", tool_calls=None), APIConnectionError(request=None))
    assert openai_llm(CONFIG)([], None, 40).content == "سلام" and seen["tries"] == 2
    seen = fake_client(monkeypatch, None, APITimeoutError(request=None))
    with pytest.raises(APITimeoutError):
        openai_llm(CONFIG)([], None, 40)
    assert seen["tries"] == 1  # the student has waited long enough


def test_all_calls_share_one_connection(monkeypatch):
    fake_client(monkeypatch, NS(content="سلام", tool_calls=None))
    openai_llm(CONFIG)([], None)
    first = adapter._client(CONFIG.api_base, CONFIG.api_key)
    openai_llm(CONFIG)([], None)
    assert adapter._client(CONFIG.api_base, CONFIG.api_key) is first


def test_adapter_reads_tool_calls_and_survives_bad_arguments(monkeypatch):
    message = NS(content=None, tool_calls=[tool('{"query": "سازش"}'), tool("{not json", "t2"), tool("[1, 2]", "t3"), tool(None, "t4")])
    seen = fake_client(monkeypatch, message)
    reply = openai_llm(CONFIG)([], ag.TOOLS)
    assert seen["request"]["tools"] == ag.TOOLS
    assert reply.content == ""
    assert reply.tool_calls == [ToolCall("t1", "search_book", {"query": "سازش"}), ToolCall("t2", "search_book", {}),
                                ToolCall("t3", "search_book", {}), ToolCall("t4", "search_book", {})]


# --- told while it happens (D84) -------------------------------------------------------------------


def streaming(*replies, closed=None):
    """An LLM that writes each reply letter by letter, after a moment of thinking; `closed` gets a mark for every call that ended."""
    queue = list(replies)

    def llm(messages, tools, timeout):
        reply = queue.pop(0)
        try:
            yield ""
            yield from reply.content
            yield reply
        finally:
            if closed is not None:
                closed.append(reply)

    return llm


def test_the_events_of_an_answer_come_in_order_and_end_with_the_same_answer():
    replies = search_call("سازش گیرنده"), Reply("پیام کم می\u200cشود [1]. همین.")
    events = list(answer_events("سازش؟", "b", Engine(), streaming(*replies)))
    assert [v for k, v in events if k == "stage"] == [
        {"stage": "thinking"}, {"stage": "searching", "queries": ["سازش گیرنده"]}, {"stage": "writing"}]
    text = [v for k, v in events if k == "text" and v]
    assert text[0] == "پیام کم می\u200cشود [1]" and "".join(text) == "پیام کم می\u200cشود [1]. همین."
    kind, result = events[-1]
    same = answer("سازش؟", "b", Engine(), scripted(*replies))
    assert kind == "answer" and (result.text, result.sources, result.queries, result.case) == (same.text, same.sources, same.queries, same.case)
    assert [k for k, _ in events if k in ("step", "sources")] == ["step", "sources", "step"]


@pytest.mark.parametrize("text", ["یک جواب از خودم، بدون منبع.", "منبع ساختگی [9].", "نیمه [1"])
def test_text_without_a_real_citation_is_never_shown(text):
    events = list(answer_events("سازش؟", "b", Engine(), streaming(search_call("سازش"), Reply(text))))
    assert not any(v for k, v in events if k == "text") and not events[-1][1].found


def test_a_citation_is_never_shown_half_written():
    llm = streaming(search_call("سازش"), Reply("یک [1] دو [2] سه."))
    for piece in [v for k, v in answer_events("سازش؟", "b", Engine(), llm) if k == "text"]:
        assert piece.count("[") == piece.count("]")


def test_closing_the_events_stops_the_llm():
    closed = []
    events = answer_events("سازش؟", "b", Engine(), streaming(search_call("سازش"), Reply("پیام [1] " + "ا" * 500), closed=closed))
    for kind, value in events:
        if kind == "text" and value:
            break
    assert len(closed) == 1  # the first call is over, the second is still writing
    events.close()
    assert len(closed) == 2


def stream_client(monkeypatch, *tries):
    """openai.AsyncOpenAI that streams the chunks of each try; an exception among them is raised there, a number is a wait in seconds.
    `seen["closed"]` counts the connections that were closed."""
    seen = {"tries": 0, "closed": 0}
    adapter._async_client.cache_clear()
    monkeypatch.setattr(adapter, "BEAT", 0.05)

    class Stream:
        def __init__(self, chunks):
            self.chunks = chunks

        async def __aenter__(self):
            return self.read()

        async def read(self):
            for item in self.chunks:
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, (int, float)):
                    await asyncio.sleep(item)
                else:
                    yield item

        async def __aexit__(self, *error):
            seen["closed"] += 1

    class Client:
        def __init__(self, **kwargs):
            async def create(**request):
                seen["request"] = request
                seen["tries"] += 1
                return Stream(tries[seen["tries"] - 1])

            self.chat = NS(completions=NS(create=create))

    monkeypatch.setattr("openai.AsyncOpenAI", Client)
    return seen


def chunk(content=None, calls=None, finish=None, usage=None):
    return NS(usage=usage, choices=[NS(finish_reason=finish, delta=NS(content=content, tool_calls=calls))])


def part(index, id=None, name=None, arguments=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=arguments))


END = NS(usage=NS(prompt_tokens=7, completion_tokens=3), choices=[])


def test_the_streaming_adapter_gives_the_pieces_and_then_the_whole_reply(monkeypatch):
    seen = stream_client(monkeypatch, [chunk(), chunk("سلا"), chunk("م", finish="stop"), END])
    assert list(openai_llm(CONFIG, stream=True)([], None, 40)) == ["", "سلا", "م", "", Reply("سلام", [], 7, 3)]
    assert seen["request"]["stream"] and seen["request"]["temperature"] == 0 and "tools" not in seen["request"] and seen["closed"]


def test_the_streaming_adapter_puts_the_parts_of_two_tool_calls_together(monkeypatch):
    stream_client(monkeypatch, [chunk(calls=[part(0, "a", "search_book", '{"que')]), chunk(calls=[part(1, "b", "search_book", '{"query": "دو"}')]),
                                chunk(calls=[part(0, arguments='ry": "یک"}')], finish="tool_calls"), END])
    *_, reply = openai_llm(CONFIG, stream=True)([], ag.TOOLS, 40)
    assert reply.tool_calls == [ToolCall("a", "search_book", {"query": "یک"}), ToolCall("b", "search_book", {"query": "دو"})]


def test_a_stream_that_breaks_off_in_the_middle_is_an_error_not_half_an_answer(monkeypatch):
    seen = stream_client(monkeypatch, [chunk("نصف جواب")])
    with pytest.raises(ConnectionError):
        list(openai_llm(CONFIG, stream=True)([], None, 40))
    assert seen["tries"] == 1  # the student may have read it: a second answer would not go on from there


def api_error(kind, status=None):
    request = httpx.Request("POST", "http://x")
    return kind("x", response=httpx.Response(status, request=request), body=None) if status else kind(message="x", request=request)


@pytest.mark.parametrize("drop", [api_error(openai.APIConnectionError), api_error(openai.InternalServerError, 502), None])
def test_a_stream_that_drops_before_it_wrote_anything_is_sent_once_more(monkeypatch, drop):
    broken = [chunk(), drop] if drop else [chunk()]  # None: it just ends, without a finish_reason
    good = [chunk("سلام", finish="stop"), END]
    seen = stream_client(monkeypatch, broken, good)
    assert list(openai_llm(CONFIG, stream=True)([], None, 40))[-1].content == "سلام" and seen["tries"] == seen["closed"] == 2
    seen = stream_client(monkeypatch, broken, broken, good)
    with pytest.raises((openai.APIError, ConnectionError)):
        list(openai_llm(CONFIG, stream=True)([], None, 40))
    assert seen["tries"] == 2


def test_a_refused_stream_is_not_sent_again(monkeypatch):
    seen = stream_client(monkeypatch, [api_error(openai.AuthenticationError, 401)], [])
    with pytest.raises(openai.AuthenticationError):
        list(openai_llm(CONFIG, stream=True)([], None, 40))
    assert seen["tries"] == 1


def test_a_silent_llm_still_gives_signs_of_life_and_ends_when_its_time_is_over(monkeypatch):
    seen = stream_client(monkeypatch, [chunk(), 60])
    started, pieces = time.monotonic(), []
    with pytest.raises(TimeoutError):
        for piece in openai_llm(CONFIG, stream=True)([], None, 1):
            pieces.append(piece)
    assert time.monotonic() - started < 3 and len(pieces) > 5 and not any(pieces)
    assert seen["closed"] == 1 and seen["tries"] == 1


def test_closing_a_silent_stream_cuts_the_connection_at_once():
    """With the real library and a real connection: the server must see that we are gone, or the model goes on (and costs)."""
    server = socket.create_server(("127.0.0.1", 0))
    gone = []

    def silent_llm():
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            connection.settimeout(20)
            try:
                while connection.recv(65536):
                    pass
            except ConnectionError:
                pass
            gone.append(time.monotonic())

    thread = threading.Thread(target=silent_llm, daemon=True)
    thread.start()
    config = LLMConfig("m", f"http://127.0.0.1:{server.getsockname()[1]}/v1", "k")
    pieces = openai_llm(config, stream=True)([{"role": "user", "content": "x"}], None, 60)
    assert next(pieces) == ""  # a second of silence
    left = time.monotonic()
    pieces.close()
    thread.join(5)
    server.close()
    assert gone and gone[0] - left < 1
