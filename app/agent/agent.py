"""The agent of version 0: a question about one book, a search tool, an answer with pages.

The model gets two tools. search_book(query): it may search up to MAX_SEARCHES times
(with other words when the first results are weak), then it answers from the sources
only and cites them as [1], [2]. The pages of the citations come from the search
results, never from the model. ask_student(question): for a question that is too vague
to search for; it ends the turn, and the student's reply comes back as a new question
with the history.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.agent.llm import LLM, Reply
from app.search import BookNotLoaded, Hit, SearchBackend

MAX_SEARCHES = 3
MAX_HISTORY = 6  # the last messages of the chat the model sees (D5: the backend keeps the session)
SOURCES_PER_SEARCH = 6
NOT_FOUND = "این موضوع در این کتاب پیدا نشد."

# The text the model is told lives in a file: it is Persian prose with half-spaces, easier to read and edit there.
SYSTEM_PROMPT = (
    Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip().format(max_searches=MAX_SEARCHES, not_found=NOT_FOUND)
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_book",
        "description": "در متن کتاب جست\u200cوجو می\u200cکند و تکه\u200cهای مرتبط را با شماره\u200cی منبع و صفحه برمی\u200cگرداند.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "کلمه\u200cهای کلیدی فارسی برای جست\u200cوجو"}},
            "required": ["query"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "ask_student",
        "description": "وقتی معلوم نیست سؤال درباره\u200cی چیست، از دانش\u200cآموز می\u200cپرسد منظورش کدام مطلب است.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "یک سؤال کوتاه فارسی از دانش\u200cآموز، بدون هیچ توضیح درسی"}},
            "required": ["question"],
        },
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
    found: bool = True  # True only when the answer cites sources of the book; False for "not in the book"
    clarify: bool = False  # the text is a question to the student, not an answer (case 5); found is False


def _pages(hit: Hit) -> str:
    return f"صفحه {hit.pages[0]}" if len(hit.pages) == 1 else f"صفحه {hit.pages[0]} تا {hit.pages[-1]}"


def _format(sources: list[Source]) -> str:
    if not sources:
        return "نتیجه\u200cای پیدا نشد. با کلمه\u200cهای دیگر جست\u200cوجو کن."
    return "\n\n".join(f"[{s.number}] ({_pages(s.hit)} | {' › '.join(s.hit.path)})\n{s.hit.text}" for s in sources)


def answer(question: str, book_id: str, engine: SearchBackend, llm: LLM, history: list[dict] | None = None) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")
    if book_id not in engine.books():  # before the model: a typo must not cost a whole LLM call
        raise BookNotLoaded(f"{book_id} is not in the search index: run `python -m app.search.index {book_id}`")
    past = [{"role": m["role"], "content": m["content"]} for m in history or []
            if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *past[-MAX_HISTORY:], {"role": "user", "content": question}]
    numbered: list[Source] = []  # every source the model has seen, numbered across the searches
    seen: set[str] = set()
    queries: list[str] = []
    nudged = False

    for _ in range(MAX_SEARCHES + 3):  # a model that keeps asking for tools must still end
        can_search = len(queries) < MAX_SEARCHES
        reply: Reply = llm(messages, TOOLS if can_search else None)
        for call in reply.tool_calls:
            text = str(call.arguments.get("question", "")).strip()
            if call.name == "ask_student" and text:
                return Answer(text=text, queries=queries, found=False, clarify=True)
        if not reply.tool_calls:
            if not queries and not nudged:  # it answered without looking in the book
                nudged = True
                messages += [{"role": "assistant", "content": reply.content},
                             {"role": "user", "content": "اول با search_book در کتاب جست\u200cوجو کن؛ یا اگر سؤال مبهم است، با ask_student بپرس."}]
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
                result = "جست\u200cوجو انجام نشد: فقط search_book با یک query پر یا ask_student با یک question پر مجاز است."
            elif len(queries) >= MAX_SEARCHES:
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
    return _finish("", numbered, queries, grounded=False)


def _finish(text: str, numbered: list[Source], queries: list[str], grounded: bool) -> Answer:
    text = text.strip()
    cited = []
    for n in dict.fromkeys(int(m) for m in re.findall(r"\[(\d+)\]", text)):
        cited += [s for s in numbered if s.number == n]
    # The model sometimes adds the "not found" sentence to a real answer (one half is in the book): that is still an answer.
    says_something = bool(re.sub(r"\[\d+\]|[\s.]", "", text.replace(NOT_FOUND, "")))
    found = says_something and grounded and bool(cited)
    return Answer(text=text or NOT_FOUND, sources=cited, queries=queries, found=found)
