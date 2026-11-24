"""The API of the agent (D26, section 5.4): chat, ingest of a book, deleting a book, health.

    POST   /v1/chat                       question and answer
    POST   /v1/books/{book_id}/ingest     a PDF file or the URL of one -> {job_id}; the work runs in the background
    GET    /v1/ingest-jobs/{job_id}       {status: queued|processing|done|failed, pages, error?}
    DELETE /v1/books/{book_id}            removes the book from the index and from the disk
    GET    /health

All but /health need the header X-Internal-Key (the backend of the platform calls us, D18).
Run:  INTERNAL_KEY=... uv run uvicorn app.api.main:create_app --factory --port 8100 [--workers N]
Many worker processes are fine: chat is threads waiting for the LLM, and the ingest jobs are shared through SQLite
(one job per book, at most MAX_INGEST_JOBS books processed at the same time in all the processes).
Swagger: /docs. The agent keeps no session: the backend sends `history` (D5).
Not here yet: the cases prerequisite/off_topic/clarify (phase 5, the graph).
"""

import hmac
import json
import logging
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi import Path as PathParam
from pydantic import BaseModel, Field, StringConstraints

from app.agent.agent import NOT_FOUND, Answer, answer
from app.agent.config import read_env_file
from app.agent.llm import LLM, clean_error, openai_llm
from app.api.ingest import CHUNK, MAX_INGEST_JOBS, UPLOADS, fetch_pdf, run_pipeline, write_pdf
from app.api.jobs import AlreadyActive, JobStore
from app.ingest import chunker
from app.ingest.book_format import BOOK_ID_PATTERN
from app.search import BookNotLoaded, SearchBackend, open_search

log = logging.getLogger("lumen.api")
PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
SNIPPET = 150
BookId = Annotated[str, PathParam(pattern=BOOK_ID_PATTERN, max_length=100)]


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


def to_response(result: Answer, trace_id: str) -> ChatResponse:
    """[1] in the answer becomes [ص ۵۲]. An answer that cites nothing of the book is not shown (it may be invented)."""
    if not result.found:
        return ChatResponse(answer_md=NOT_FOUND, citations=[], case="not_in_book", trace_id=trace_id)
    text = result.text
    for s in result.sources:
        text = text.replace(f"[{s.number}]", f"[ص {_pages(s.hit.pages)}]")
    citations = [Citation(page=s.hit.pages[0], snippet=s.hit.core[:SNIPPET]) for s in result.sources]
    return ChatResponse(answer_md=text, citations=citations, case="in_book", trace_id=trace_id)


def create_app(engine: SearchBackend | None = None, llm_factory=openai_llm, internal_key: str | None = None,
               pipeline=run_pipeline, jobs: JobStore | None = None, max_jobs: int = MAX_INGEST_JOBS) -> FastAPI:
    if not log.handlers and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")  # one JSON object per line
    engine = engine or open_search()
    expected = internal_key if internal_key is not None else os.environ.get("INTERNAL_KEY") or read_env_file().get("INTERNAL_KEY")
    jobs = jobs or JobStore(Path(os.environ.get("JOBS_DB", "data/jobs.db")))
    jobs.reap()  # a job of a process that died is failed
    executor = ThreadPoolExecutor(max_workers=max_jobs)  # the limit for all the processes is in jobs.claim

    @asynccontextmanager
    async def lifespan(_):
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="lumen-book-agent", version="0.1.0", lifespan=lifespan)

    def check_key(x_internal_key: Annotated[str | None, Header()] = None) -> None:
        if not expected:  # fail closed: without a key set nobody gets in
            raise HTTPException(503, "INTERNAL_KEY is not set on the agent")
        if not x_internal_key or not hmac.compare_digest(x_internal_key.encode(), expected.encode()):
            raise HTTPException(401, "wrong or missing X-Internal-Key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "books": len(engine.books()) if _indexed(engine) else 0}

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(check_key)])
    def chat(req: ChatRequest) -> ChatResponse:
        trace_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        question = req.question
        if req.reader and req.reader.selected_text:
            question += f"\n\nمتن انتخاب\u200cشده\u200cی دانش\u200cآموز در کتاب: «{req.reader.selected_text}»"
        status, case, searches = 200, None, 0
        try:
            result = answer(question, req.book_id, engine, llm_factory(), [m.model_dump() for m in req.history])
        except BookNotLoaded as error:
            status, detail = 404, str(error)
        except RuntimeError as error:  # the settings of the LLM are missing
            status, detail = 503, str(error)
        except Exception as error:  # the LLM did not answer
            status, detail = 502, clean_error(error)
        else:
            response = to_response(result, trace_id)
            case, searches = response.case, len(result.queries)
        # the question itself is not logged: it belongs to the student
        log.info(json.dumps({"trace_id": trace_id, "book_id": req.book_id, "status": status, "case": case,
                             "searches": searches, "ms": round(1000 * (time.perf_counter() - started))}))
        if status != 200:
            raise HTTPException(status, detail)
        return response

    def process(job_id: str, book_id: str, pdf: Path, url: str | None, title: str) -> None:
        """The background job: (download), read the PDF, book.md, chunks, index; the PDF is kept with the book."""
        while (state := jobs.claim(job_id, max_jobs)) == "wait":  # queued until a slot is free
            time.sleep(0.5)
        if state == "gone":  # failed in the meantime (its process was thought dead)
            shutil.rmtree(pdf.parent, ignore_errors=True)
            return
        try:
            if url:
                fetch_pdf(url, pdf)
            pages = pipeline(pdf, book_id, engine, title=title)
            kept = chunker.BOOKS / book_id / "source.pdf"
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(pdf, kept)
            jobs.update(job_id, "done", pages=pages)
        except Exception as error:
            text = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
            jobs.update(job_id, "failed", error=text.replace(url or "\0", "<url>")[:300])
            log.warning(json.dumps({"job_id": job_id, "book_id": book_id, "status": "failed", "error": type(error).__name__}))
        finally:
            shutil.rmtree(pdf.parent, ignore_errors=True)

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
        try:
            jobs.create(book_id, job_id)  # refused when the book has a job: the check and the insert are one step
        except AlreadyActive as error:
            shutil.rmtree(pdf.parent, ignore_errors=True)
            raise HTTPException(409, f"{book_id} is already being ingested") from error
        executor.submit(process, job_id, book_id, pdf, url, title.strip())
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
