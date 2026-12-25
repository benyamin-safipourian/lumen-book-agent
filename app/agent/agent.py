"""The agent of version 0: a question about one book, a search tool, an answer with pages.

The model gets three tools, and each one carries its own rules. search_book(query): it may search up to MAX_SEARCHES times
in MAX_ROUNDS turns (with other words when the first results are weak), then it answers from the sources
only and cites them as [1], [2]. The pages of the citations come from the search
results, never from the model. ask_student(question): for a question that is too vague
to search for; it ends the turn, and the student's reply comes back as a new question
with the history. off_topic(): for a question that has nothing to do with the book; the
reply is the fixed sentence OFF_TOPIC, so nobody can make the model write something else there.
"""

import json
import re
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from app.agent.llm import LLM, Reply
from app.search import BookNotLoaded, Hit, SearchBackend

Event = tuple[str, object]  # a name and its value, see answer_events
BOOKS = Path("data/books")
MAX_SEARCHES = 5  # a problem may need several things, each searched on its own (D80)
MAX_ROUNDS = 2  # turns with searches in them: every turn is a wait for the student, several searches in one turn are not
TIME_LIMIT = 120  # seconds for the whole answer; in its second half no new search starts, so there is time left to answer
MAX_HISTORY = 6  # the last messages of the chat the model sees (D5: the backend keeps the session)
SOURCES_PER_SEARCH = 6
NOT_FOUND = "این موضوع در این کتاب پیدا نشد."
OUTSIDE = "خارج از متن کتاب"  # starts the part of an answer that comes from the model, not from the book (case 2)
OFF_TOPIC = "من فقط درباره\u200cی {book} می\u200cتوانم کمکت کنم. سؤالی از درس داری؟"
# Sent when the model writes to the student without a tool. It says who is speaking: taken for the student's words,
# it made the model answer a "thank you" with "what do you mean?".
NO_TOOL = (
    "(پیام برنامه، نه دانش\u200cآموز) متن بالا به دانش\u200cآموز نرسید، چون با ابزار نبود. "
    "اگر جواب سلام، تشکر یا خداحافظی بود یا منظور دانش\u200cآموز را می\u200cپرسید، عین همان متن را با ask_student بفرست. "
    "وگرنه اول با search_book در کتاب جست\u200cوجو کن."
)

# The text the model is told lives in a file: it is Persian prose with half-spaces, easier to read and edit there.
SYSTEM_PROMPT = (
    Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip().format(not_found=NOT_FOUND, outside=OUTSIDE)
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_book",
        "description": (
            "در متن کتاب جست\u200cوجو می\u200cکند و تکه\u200cهای مرتبط را با شماره\u200cی منبع، صفحه و عنوان بخش برمی\u200cگرداند. "
            "برای هر چیزی که لازم داری یک جست\u200cوجوی جدا بفرست و همه را با هم در یک نوبت بفرست، نه یکی\u200cیکی؛ دانش\u200cآموز منتظر است. "
            "اگر نتیجه\u200cها به سؤال ربط نداشتند، با واژه\u200cهای دیگر دوباره جست\u200cوجو کن "
            f"(در کل حداکثر {MAX_ROUNDS} نوبت و {MAX_SEARCHES} جست\u200cوجو). فقط متن را می\u200cگردد: شکل\u200cها را نمی\u200cبیند و صفحه را با شماره\u200cاش پیدا نمی\u200cکند."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "دو تا پنج واژه\u200cی کلیدی، همان واژه\u200cهایی که احتمالا\u064b در کتاب آمده؛ نه زبان محاوره و نه جمله\u200cی کامل. مثال: «مقاومت سیم طول سطح مقطع»"}},
            "required": ["query"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "ask_student",
        "description": (
            "یک پیام کوتاه و گرم به دانش\u200cآموز، بدون جست\u200cوجو. فقط در دو حالت: "
            "(الف) پیامش فقط سلام، تشکر، تأیید یا خداحافظی است و چیزی نمی\u200cخواهد: جواب همان را بده و درس قبلی را تکرار نکن. "
            "مثلا\u064b برای تشکر «خواهش می\u200cکنم! سؤال دیگری از درس داری؟»، برای سلام «سلام! چه سؤالی از درس داری؟»، "
            "برای خداحافظی «خداحافظ، موفق باشی! هر وقت سؤالی از درس داشتی بپرس.» "
            "(ب) معلوم نیست سؤال درباره\u200cی چه مطلبی است (مثل «این یعنی چی؟») و از گفت\u200cوگوی قبلی یا متن انتخاب\u200cشده هم معلوم نمی\u200cشود: "
            "بپرس منظورش کدام مطلب است. اگر موضوع معلوم است، حتی اگر سؤال کلی باشد، این ابزار را به کار نبر؛ جست\u200cوجو کن."
        ),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "متن فارسی و کوتاه پیام، بدون هیچ توضیح درسی"}},
            "required": ["question"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "off_topic",
        "description": (
            "سؤال بی\u200cربط را مؤدبانه رد می\u200cکند. فقط بعد از دست\u200cکم یک جست\u200cوجو، و فقط وقتی سؤال هیچ ربطی به این درس ندارد "
            "(مثل نتیجه\u200cی یک بازی یا یک دستور آشپزی). سؤالی که به همین درس مربوط است ولی در این کتاب نیامده بی\u200cربط نیست "
            "(مثلا\u064b در کتاب فیزیک، هر سؤال فیزیک): آن را با این ابزار رد نکن."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}]


@dataclass
class Source:
    number: int
    hit: Hit


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)  # the ones the answer cites, in order of citation
    queries: list[str] = field(default_factory=list)  # what the model searched for
    steps: list[dict] = field(default_factory=list)  # one per LLM call: ms, tokens in and out, tools it called
    # in_book only when the answer cites sources of the book; prerequisite: it does, and a part marked OUTSIDE explains
    # what the book uses but does not explain (case 2); clarify: the text is a question to the student (case 5)
    case: Literal["in_book", "prerequisite", "not_in_book", "clarify", "off_topic"] = "in_book"

    @property
    def found(self) -> bool:
        return self.case in ("in_book", "prerequisite")


def _title(book_id: str) -> str | None:
    """The name the admin gave the book (D64); None when it was never given."""
    try:
        return json.loads((BOOKS / book_id / "structure.json").read_text(encoding="utf-8")).get("title")
    except (OSError, ValueError):
        return None


def _pages(hit: Hit) -> str:
    return f"صفحه {hit.pages[0]}" if len(hit.pages) == 1 else f"صفحه {hit.pages[0]} تا {hit.pages[-1]}"


def _format(sources: list[Source]) -> str:
    if not sources:
        return "نتیجه\u200cای پیدا نشد. با کلمه\u200cهای دیگر جست\u200cوجو کن."
    return "\n\n".join(f"[{s.number}] ({_pages(s.hit)} | {' › '.join(s.hit.path)})\n{s.hit.text}" for s in sources)


def answer(question: str, book_id: str, engine: SearchBackend, llm: LLM, history: list[dict] | None = None) -> Answer:
    for _, value in answer_events(question, book_id, engine, llm, history):
        pass
    return value


def answer_events(question: str, book_id: str, engine: SearchBackend, llm: LLM, history: list[dict] | None = None) -> Iterator[Event]:
    """`answer`, told while it happens (D84):

        stage    {"stage": "thinking"}, {"stage": "searching", "queries": [...]} or {"stage": "writing"};
                 a new stage takes back the text that came before it
        text     the next piece of the answer; "" while the model thinks (a streaming LLM only)
        sources  every source so far, after the searches of one turn
        step     an LLM call that ended (see Answer.steps)
        answer   the Answer: the last event, and the one that counts

    Closing the generator stops the LLM too."""
    steps: list[dict] = []
    result = yield from _run(question, book_id, engine, llm, history, steps)
    result.steps = steps
    yield "answer", result


CITATION = re.compile(r"(?<!\\sqrt)\[(\d+)\]")  # [1], but not the 3 of a cube root in LaTeX: \sqrt[3]{x} (D86)


def _showable(text: str, numbered: list[Source]) -> str:
    """The part of an unfinished answer that may be seen: nothing before the first citation of a real source, because
    an answer without one is never shown, and no half written "[1"."""
    text = re.sub(r"\[\d*$", "", text)
    cited = {int(n) for n in CITATION.findall(text)}
    return text if cited & {s.number for s in numbered} else ""


def _listen(reply: Reply | Iterator[str | Reply], numbered: list[Source]) -> Iterator[Event]:
    """Pass on what a streaming LLM writes, as far as it may be seen. Returns the whole reply."""
    if isinstance(reply, Reply):
        return reply
    text, shown = "", 0
    with closing(reply):  # when nobody listens any more, the model must stop now
        for item in reply:
            if isinstance(item, str):
                text += item
                new = _showable(text, numbered)[shown:]
                if new and not shown:
                    yield "stage", {"stage": "writing"}
                shown += len(new)
                yield "text", new
    return item


def _run(question: str, book_id: str, engine: SearchBackend, llm: LLM, history: list[dict] | None, steps: list[dict]) -> Iterator[Event]:
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")
    if book_id not in engine.books():  # before the model: a typo must not cost a whole LLM call
        raise BookNotLoaded(f"{book_id} is not in the search index: run `python -m app.search.index {book_id}`")
    past = [{"role": m["role"], "content": m["content"]} for m in history or []
            if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
    title = _title(book_id)
    # "radical" is one thing in chemistry and another in mathematics: the model must know which book this is
    about = f"\n\nنام این کتاب «{title}» است. واژه\u200cای را که چند معنی دارد به معنای همین درس بگیر." if title else ""
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT + about}, *past[-MAX_HISTORY:], {"role": "user", "content": question}]
    numbered: list[Source] = []  # every source the model has seen, numbered across the searches
    seen: set[str] = set()
    queries: list[str] = []
    rounds = 0
    end = time.monotonic() + TIME_LIMIT
    nudged = False

    yield "stage", {"stage": "thinking"}
    for _ in range(MAX_SEARCHES + 3):  # a model that keeps asking for tools must still end
        now = time.monotonic()
        can_search = rounds < MAX_ROUNDS and len(queries) < MAX_SEARCHES and now < end - TIME_LIMIT / 2
        searched = len(queries)
        reply: Reply = yield from _listen(llm(messages, TOOLS if can_search else None, end - now), numbered)
        steps.append({"ms": round(1000 * (time.monotonic() - now)), "in": reply.tokens_in, "out": reply.tokens_out,
                      "tools": [c.name for c in reply.tool_calls]})
        yield "step", steps[-1]
        for call in reply.tool_calls:
            text = str(call.arguments.get("question", "")).strip()
            if call.name == "ask_student" and text:
                return Answer(text=text, queries=queries, case="clarify")
            if call.name == "off_topic" and queries:  # only the search shows what the book is about
                return Answer(text=OFF_TOPIC.format(book=f"کتاب «{title}»" if title else "همین کتاب"), queries=queries, case="off_topic")
        if not reply.tool_calls:
            if not queries and not nudged:  # it answered without looking in the book
                nudged = True
                messages += [{"role": "assistant", "content": reply.content},
                             {"role": "user", "content": NO_TOOL}]
                continue
            return _finish(reply.content, numbered, queries, grounded=bool(queries))
        messages.append({
            "role": "assistant", "content": reply.content or None,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                           for c in reply.tool_calls],
        })
        for call in reply.tool_calls:
            query = str(call.arguments.get("query", "")).strip()
            if call.name != "search_book" or not query:
                result = "انجام نشد: اول search_book با یک query پر لازم است، یا ask_student با یک question پر."
            elif not can_search or len(queries) >= MAX_SEARCHES:
                result = "دیگر جست\u200cوجو مجاز نیست؛ با همین منبع\u200cها جواب بده."
            else:
                queries.append(query)
                hits = engine.search(book_id, query, SOURCES_PER_SEARCH)
                fresh = []
                for hit in hits:
                    if hit.chunk_id not in seen:  # a chunk the model already has keeps its number
                        seen.add(hit.chunk_id)
                        source = Source(len(numbered) + 1, hit)
                        numbered.append(source)
                        fresh.append(source)
                result = _format(fresh) if fresh or not hits else "فقط منبع\u200cهایی بود که قبلا\u064b دیده\u200cای."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if len(queries) > searched:
            rounds += 1
            yield "stage", {"stage": "searching", "queries": queries[searched:]}
            yield "sources", list(numbered)
    return _finish("", numbered, queries, grounded=False)


def _finish(text: str, numbered: list[Source], queries: list[str], grounded: bool) -> Answer:
    text = text.strip()
    cited = []
    for n in dict.fromkeys(int(m) for m in CITATION.findall(text)):
        cited += [s for s in numbered if s.number == n]
    # The model sometimes adds the "not found" sentence to a real answer (one half is in the book): that is still an answer.
    says_something = bool(re.sub(r"\[\d+\]|[\s.]", "", text.replace(NOT_FOUND, "")))
    found = says_something and grounded and bool(cited)
    case = "not_in_book" if not found else "prerequisite" if OUTSIDE in text else "in_book"
    return Answer(text=text or NOT_FOUND, sources=cited, queries=queries, case=case)
