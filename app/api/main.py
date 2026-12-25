"""The API of the agent (D26, section 5.4): chat, ingest of a book, deleting a book, health.

    POST   /v1/chat                       question and answer
    POST   /v1/chat/stream                the same, while it is written (Server-Sent Events, D84)
    GET    /v1/questions, /v1/usage       the last questions with their path, and what they cost (D85)
    GET    /admin                         a page for these two; it asks for the key
    POST   /v1/books/{book_id}/ingest     a PDF file or the URL of one -> {job_id}; queued, app.worker does it (D70)
    GET    /v1/ingest-jobs/{job_id}       {status: queued|processing|done|failed, pages, error?}
    DELETE /v1/books/{book_id}            removes the book from the index and from the disk
    GET    /health

All but /health and the empty page /admin need the header X-Internal-Key (the backend of the platform calls us, D18).
Run:  INTERNAL_KEY=... uv run uvicorn app.api.main:create_app --factory --port 8100 [--workers N]
Many worker processes are fine: chat is threads waiting for the LLM. The books are read by a separate program,
`python -m app.worker` (D70), which takes the jobs from the queue in SQLite (data/jobs.db).
Swagger: /docs. The agent keeps no session: the backend sends `history` (D5).
"""

import hmac
import json
import logging
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from itertools import chain
from pathlib import Path
from typing import Annotated, Iterator, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Response, UploadFile
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from app.agent.agent import CITATION, NOT_FOUND, Answer, Event, Source, answer_events
from app.agent.config import read_env_file
from app.agent.llm import clean_error, openai_llm
from app.api.ingest import CHUNK, UPLOADS, write_pdf
from app.api.jobs import AlreadyActive, JobStore
from app.api.questions import QuestionStore, TooMany
from app.ingest import chunker
from app.ingest.book_format import BOOK_ID_PATTERN
from app.search import BookNotLoaded, SearchBackend, open_search

log = logging.getLogger("lumen.api")
PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
SNIPPET = 150
TOO_MANY = "امروز به سقف {n} سؤال رسیدی. از ساعت ۱۲ شب دوباره می\u200cتوانی بپرسی."
ADMIN_PAGE = Path(__file__).with_name("admin.html")
BookId = Annotated[str, PathParam(pattern=BOOK_ID_PATTERN, max_length=100)]


def snippet(text: str) -> str:
    """The start of a passage, never cut inside a formula ($...$, D86)."""
    cut = text[:SNIPPET]
    return text[: text.find("$", SNIPPET) + 1] or cut if cut.count("$") % 2 else cut


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(max_length=4000)]


class Reader(BaseModel):
    current_page: int | None = None  # not used yet
    selected_text: Annotated[str, StringConstraints(max_length=2000)] | None = None


class ChatRequest(BaseModel):
    book_id: Annotated[str, StringConstraints(pattern=BOOK_ID_PATTERN, max_length=100)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    history: list[Message] = Field(default_factory=list, max_length=20)
    reader: Reader | None = None
    # who asks, for the daily limit and the costs: any fixed id, not a name; without it there is no limit
    user_id: Annotated[str, StringConstraints(min_length=1, max_length=100)] | None = None


class Citation(BaseModel):
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer_md: str
    citations: list[Citation]
    case: Literal["in_book", "prerequisite", "not_in_book", "off_topic", "clarify"]
    trace_id: str


class IngestResponse(BaseModel):
    job_id: str


class JobResponse(BaseModel):
    status: Literal["queued", "processing", "done", "failed"]
    pages: int | None = None
    error: str | None = None


def _pages(pages: list[int]) -> str:
    first, last = (str(p).translate(PERSIAN_DIGITS) for p in (pages[0], pages[-1]))
    return first if first == last else f"{first}–{last}"


def _with_pages(text: str, sources: list[Source]) -> str:
    pages = {str(s.number): f"[ص {_pages(s.hit.pages)}]" for s in sources}
    return CITATION.sub(lambda m: pages.get(m[1], m[0]), text)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EventStream(StreamingResponse):
    """Server-Sent Events that close `events` within about a second (BEAT in app.agent.llm) after the student is gone. Left
    to the garbage collector, that came up to half a minute later, and the LLM went on writing (and costing) until then."""

    def __init__(self, lines: Iterator[str], events: Iterator[Event]):
        # X-Accel-Buffering: nginx would keep the pieces and send them all at the end
        super().__init__(lines, media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.events = events

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await run_in_threadpool(self.events.close)


def to_response(result: Answer, trace_id: str) -> ChatResponse:
    """[1] in the answer becomes [ص ۵۲]. An answer that cites nothing of the book is not shown (it may be invented)."""
    if result.case in ("clarify", "off_topic"):  # nothing of the book in them, so nothing to cite
        return ChatResponse(answer_md=result.text, citations=[], case=result.case, trace_id=trace_id)
    if not result.found:
        return ChatResponse(answer_md=NOT_FOUND, citations=[], case="not_in_book", trace_id=trace_id)
    citations = [Citation(page=s.hit.pages[0], snippet=snippet(s.hit.core)) for s in result.sources]
    return ChatResponse(answer_md=_with_pages(result.text, result.sources), citations=citations, case=result.case, trace_id=trace_id)


def create_app(engine: SearchBackend | None = None, llm_factory=openai_llm, internal_key: str | None = None,
               jobs: JobStore | None = None, questions: QuestionStore | None = None) -> FastAPI:
    if not log.handlers and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")  # one JSON object per line
    engine = engine or open_search()
    expected = internal_key if internal_key is not None else os.environ.get("INTERNAL_KEY") or read_env_file().get("INTERNAL_KEY")
    jobs = jobs or JobStore(Path(os.environ.get("JOBS_DB", "data/jobs.db")))
    settings = {**read_env_file(), **os.environ}
    questions = questions or QuestionStore(Path(settings.get("QUESTIONS_DB", "data/questions.db")), int(settings.get("MAX_QUESTIONS_PER_DAY") or 30))
    app = FastAPI(title="lumen-book-agent", version="0.1.0")

    def check_key(x_internal_key: Annotated[str | None, Header()] = None) -> None:
        if not expected:  # fail closed: without a key set nobody gets in
            raise HTTPException(503, "INTERNAL_KEY is not set on the agent")
        if not x_internal_key or not hmac.compare_digest(x_internal_key.encode(), expected.encode()):
            raise HTTPException(401, "wrong or missing X-Internal-Key")

    @app.get("/health")
    def health() -> dict:
        # queued_jobs that only grow mean no `python -m app.worker` is running
        return {"status": "ok", "books": len(engine.books()) if _indexed(engine) else 0, "queued_jobs": jobs.waiting()}

    def respond(req: ChatRequest, stream: bool = False) -> Iterator[Event]:
        """The events of one question for the outside; the last one is ("done", ChatResponse). Every failure is an HTTPException.
        However it ends, the question is noted and logged once."""
        trace_id, started = uuid.uuid4().hex[:12], time.perf_counter()
        question = req.question
        if req.reader and req.reader.selected_text:
            question += f"\n\nمتن انتخاب\u200cشده\u200cی دانش\u200cآموز در کتاب: «{req.reader.selected_text}»"
        status, response = 499, None  # 499: the student left before the answer was ready
        queries, sources, steps, cited = [], [], [], set()

        def note(write, *what) -> None:
            try:
                write(trace_id, *what)
            except sqlite3.Error as error:  # a full disk, a broken file: only the note (and the limit) is lost, not the answer
                log.warning(json.dumps({"trace_id": trace_id, "questions": f"{type(error).__name__}: {error}"}))

        try:
            note(questions.start, req.user_id, req.book_id, question)
            llm = llm_factory(stream=True) if stream else llm_factory()
            with closing(answer_events(question, req.book_id, engine, llm, [m.model_dump() for m in req.history])) as events:
                for kind, value in events:
                    if kind == "step":
                        steps.append(value)
                    elif kind == "sources":
                        sources = value
                    elif kind == "text":
                        yield "text", _with_pages(value, sources)
                    elif kind == "stage":
                        queries += value.get("queries", [])
                        yield "stage", value
                    else:  # the answer
                        response, cited = to_response(value, trace_id), {s.number for s in value.sources}
                        status = 200
                        yield "done", response
        except TooMany as error:
            status = 429
            raise HTTPException(429, TOO_MANY.format(n=str(questions.per_day).translate(PERSIAN_DIGITS))) from error
        except BookNotLoaded as error:
            status = 404
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:  # the settings of the LLM are missing
            status = 503
            raise HTTPException(503, str(error)) from error
        except Exception as error:  # the LLM did not answer
            status = 502
            raise HTTPException(502, clean_error(error)) from error
        finally:
            ms, case = round(1000 * (time.perf_counter() - started)), response and response.case
            path = {"queries": queries, "steps": steps,
                    "sources": [{"pages": s.hit.pages, "path": s.hit.path, "cited": s.number in cited} for s in sources]}
            note(questions.finish, status, case, ms, response and response.answer_md, path)
            # the question itself is not logged: it belongs to the student
            log.info(json.dumps({"trace_id": trace_id, "book_id": req.book_id, "status": status, "case": case,
                                 "searches": len(queries), "ms": ms, "steps": steps}))

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(check_key)])
    def chat(req: ChatRequest) -> ChatResponse:
        for _, value in respond(req):
            pass
        return value

    @app.post("/v1/chat/stream", dependencies=[Depends(check_key)], response_class=StreamingResponse)
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        """The same question as /v1/chat, answered while it is written (Server-Sent Events, D84):

        * `stage` `{"stage": "thinking" | "searching" | "writing", "queries"?: [...]}`: what the agent does now. Clear the text shown so far.
        * `text` `{"text": "..."}`: add it to the text shown so far.
        * `done`: exactly the answer of /v1/chat. Show its `answer_md` instead of the text shown so far.
        * `error` `{"status": 502, "detail": "..."}`: it broke off. Refusals before the start (401, 404, 422, 429, 503) are plain HTTP errors.

        Closing the connection stops the agent."""
        events = respond(req, stream=True)
        first = next(events)  # what can be refused is refused here, with its own status

        def lines() -> Iterator[str]:
            try:
                for name, value in chain([first], events):
                    if name == "text" and not value:
                        yield ": \n\n"  # a comment, every second or more often: the connection stays open, and we notice who left
                    else:
                        yield _sse(name, {"text": value} if name == "text" else value.model_dump() if name == "done" else value)
            except HTTPException as error:
                yield _sse("error", {"status": error.status_code, "detail": error.detail})

        return EventStream(lines(), events)

    @app.get("/v1/questions", dependencies=[Depends(check_key)])
    def latest_questions(limit: Annotated[int, Query(ge=1, le=200)] = 50, user_id: str | None = None, trace_id: str | None = None) -> list[dict]:
        """The last questions with the path of each one: searches, sources, steps (D85)."""
        return questions.latest(limit, user_id, trace_id)

    @app.get("/v1/usage", dependencies=[Depends(check_key)])
    def usage() -> list[dict]:
        """Questions, tokens and about how many dollars, for each user and book, in the last 30 days."""
        return questions.usage()

    @app.get("/admin", include_in_schema=False)
    def admin() -> HTMLResponse:
        """The page of the owner. It holds no data: it asks for the key and reads the two endpoints above."""
        return HTMLResponse(ADMIN_PAGE.read_text(encoding="utf-8"), headers={"Content-Security-Policy":
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"})

    @app.post("/v1/books/{book_id}/ingest", status_code=202, response_model=IngestResponse, dependencies=[Depends(check_key)])
    def ingest(
        book_id: BookId,
        title: Annotated[str, Form(min_length=1, max_length=200, description="The name of the book, as the admin enters it (D64)")],
        file: UploadFile | None = File(None),
        url: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        if not title.strip():
            raise HTTPException(422, "the title of the book is required")
        if (file is None) == (not url):
            raise HTTPException(422, "send exactly one of file or url")
        if url and urlparse(url).scheme not in ("http", "https"):
            raise HTTPException(422, "the URL must be http or https")
        if jobs.active(book_id):  # a quick look, so a big upload is not saved for nothing; jobs.create decides
            raise HTTPException(409, f"{book_id} is already being ingested")
        job_id = uuid.uuid4().hex[:12]
        pdf = UPLOADS / job_id / f"{book_id}.pdf"  # named after the book: its folder is made from the name
        if file is not None:  # the upload is gone after the response, so it is saved now
            try:
                write_pdf(iter(lambda: file.file.read(CHUNK), b""), pdf)
            except ValueError as error:
                shutil.rmtree(pdf.parent, ignore_errors=True)
                raise HTTPException(413 if "bigger" in str(error) else 415, str(error)) from error
        try:  # refused when the book has a job: the check and the insert are one step
            jobs.create(book_id, job_id, pdf=str(pdf), url=url, title=title.strip())
        except AlreadyActive as error:
            shutil.rmtree(pdf.parent, ignore_errors=True)
            raise HTTPException(409, f"{book_id} is already being ingested") from error
        return IngestResponse(job_id=job_id)

    @app.get("/v1/ingest-jobs/{job_id}", response_model=JobResponse, response_model_exclude_none=True, dependencies=[Depends(check_key)])
    def ingest_job(job_id: Annotated[str, PathParam(pattern=r"^[0-9a-f]{12}$")]) -> dict:
        row = jobs.get(job_id)
        if row is None:
            raise HTTPException(404, "no such job")
        return row

    @app.delete("/v1/books/{book_id}", status_code=204, dependencies=[Depends(check_key)])
    def delete_book(book_id: BookId) -> Response:
        if jobs.active(book_id):
            raise HTTPException(409, f"{book_id} is being ingested; try again when it is done")
        existed = engine.delete_book(book_id)
        folder = chunker.BOOKS / book_id
        if folder.is_dir():
            shutil.rmtree(folder)  # the extracted text, the chunks and the PDF we kept
            existed = True
        if not existed:
            raise HTTPException(404, f"{book_id} is not known")
        return Response(status_code=204)

    return app


def _indexed(engine: SearchBackend) -> bool:
    try:
        engine.books()
        return True
    except BookNotLoaded:
        return False
