"""The agent loop with a scripted LLM: no key, no network (D: pytest passes without an API key)."""

import json

import pytest

from app.agent import agent as ag
from app.agent.agent import NOT_FOUND, answer
from app.agent.config import LLMConfig, load_config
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

    def llm(messages, tools):
        asked.append((json.loads(json.dumps(messages)), tools))
        return queue.pop(0)

    llm.asked = asked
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


def test_the_model_may_search_again_with_other_words_and_numbers_go_on():
    engine = Engine()
    llm = scripted(search_call("بو چرا"), search_call("سازش", "c2"), Reply("پاسخ [1] و [2]."))
    result = answer("چرا بو را حس نمی\u200cکنم؟", "b", engine, llm)
    assert result.queries == ["بو چرا", "سازش"] and [s.number for s in result.sources] == [1, 2]
    assert "پیدا نشد" in llm.asked[1][0][-1]["content"]  # the first search found nothing


def test_at_most_three_searches_then_no_tools_are_offered():
    llm = scripted(search_call("a"), search_call("b", "2"), search_call("c", "3"), Reply(NOT_FOUND))
    result = answer("؟", "b", Engine(), llm)
    assert len(result.queries) == 3 and not result.found and result.text == NOT_FOUND
    assert llm.asked[3][1] is None and llm.asked[2][1] is not None


def test_a_model_that_keeps_asking_for_tools_still_ends():
    llm = scripted(*[search_call("سازش", str(i)) for i in range(10)])
    result = answer("سازش", "b", Engine(), llm)
    assert len(result.queries) == 3 and not result.found


def test_answering_without_searching_is_sent_back_once():
    llm = scripted(Reply("از خودم جواب می\u200cدهم."), search_call("سازش"), Reply("از منبع [2]."))
    result = answer("سازش؟", "b", Engine(), llm)
    assert result.found and [s.number for s in result.sources] == [2]
    assert "اول با search_book" in llm.asked[1][0][-1]["content"]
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
    assert result.clarify and not result.found and result.text == "منظورت کدام جمله است؟" and result.sources == []
    empty = answer("این یعنی چی؟", "b", Engine(), scripted(ask(" "), search_call("سازش"), Reply("جواب [1].")))
    assert not empty.clarify and empty.found  # an empty question is refused, the model goes on


def test_the_system_prompt_names_the_not_found_sentence_and_the_limit():
    assert NOT_FOUND in ag.SYSTEM_PROMPT and str(ag.MAX_SEARCHES) in ag.SYSTEM_PROMPT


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


def fake_client(monkeypatch, message):
    """Replace openai.OpenAI by a client that returns `message` and remembers how it was made and asked."""
    from types import SimpleNamespace as NS

    seen = {}

    class Client:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.chat = NS(completions=NS(create=self.create))

        def create(self, **kwargs):
            seen["request"] = kwargs
            return NS(choices=[NS(message=message)])

    monkeypatch.setattr("openai.OpenAI", Client)
    return seen


def tool(arguments, id="t1", name="search_book"):
    from types import SimpleNamespace as NS

    return NS(id=id, function=NS(name=name, arguments=arguments))


CONFIG = LLMConfig(model="m1", api_base="https://x/v1", api_key="k")


def test_adapter_reads_a_normal_reply_with_a_long_timeout_a_retry_and_no_tools_key(monkeypatch):
    from types import SimpleNamespace as NS

    seen = fake_client(monkeypatch, NS(content="سلام", tool_calls=None))
    reply = openai_llm(CONFIG)([{"role": "user", "content": "x"}], None)
    assert reply == Reply("سلام", [])
    assert seen["client"] == {"base_url": "https://x/v1", "api_key": "k", "timeout": 120, "max_retries": 1}
    assert seen["request"]["model"] == "m1" and "tools" not in seen["request"]  # tools=None is not sent


def test_adapter_reads_tool_calls_and_survives_bad_arguments(monkeypatch):
    from types import SimpleNamespace as NS

    message = NS(content=None, tool_calls=[tool('{"query": "سازش"}'), tool("{not json", "t2"), tool("[1, 2]", "t3"), tool(None, "t4")])
    seen = fake_client(monkeypatch, message)
    reply = openai_llm(CONFIG)([], ag.TOOLS)
    assert seen["request"]["tools"] == ag.TOOLS
    assert reply.content == ""
    assert reply.tool_calls == [ToolCall("t1", "search_book", {"query": "سازش"}), ToolCall("t2", "search_book", {}),
                                ToolCall("t3", "search_book", {}), ToolCall("t4", "search_book", {})]
