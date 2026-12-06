"""The ingest worker (D70): takes the uploaded books from the queue (data/jobs.db) and reads them.

The API only saves the PDF and queues a job; the heavy work (Docling, about 1.5 GB of RAM and a
few minutes a book) runs here, in its own process. So a restart of the API loses nothing, and a
worker that dies (no heartbeat for 7 minutes) gives its job back to the queue once (app.api.jobs.reap).

Run next to the API, on the same machine (they share data/):
    uv run python -m app.worker
More workers process more books at once, never more than MAX_INGEST_JOBS in all.
"""

import json
import logging
import os
import shutil
import sqlite3
import threading
from pathlib import Path

from app.api.ingest import MAX_INGEST_JOBS, fetch_pdf, run_pipeline
from app.api.jobs import HEARTBEAT_SECONDS, JobStore
from app.ingest import chunker
from app.search import SearchBackend, open_search

log = logging.getLogger("lumen.worker")
POLL_SECONDS = 2.0  # how often an idle worker looks at the queue


def run_job(job: dict, jobs: JobStore, engine: SearchBackend, pipeline=run_pipeline) -> None:
    """(Download), read the PDF, book.md, chunks, index; the PDF is kept with the book."""
    job_id, book_id, url = job["job_id"], job["book_id"], job["url"]
    pdf = Path(job["pdf"])
    done = threading.Event()

    def beat() -> None:  # "still working" until the job ends; without it jobs.reap gives the job away
        while not done.wait(HEARTBEAT_SECONDS):
            try:
                jobs.heartbeat(job_id)
            except sqlite3.Error as error:  # one missed beat is fine: the job is stale only after STALE_SECONDS
                log.warning(json.dumps({"job_id": job_id, "heartbeat": type(error).__name__}))

    threading.Thread(target=beat, daemon=True).start()
    try:
        if url:
            fetch_pdf(url, pdf)
        pages = pipeline(pdf, book_id, engine, title=job["title"])
        kept = chunker.BOOKS / book_id / "source.pdf"
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(pdf, kept)
        jobs.update(job_id, "done", pages=pages)
    except Exception as error:
        text = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        jobs.update(job_id, "failed", error=text.replace(url or "\0", "<url>")[:300])
        log.warning(json.dumps({"job_id": job_id, "book_id": book_id, "status": "failed", "error": type(error).__name__}))
    finally:
        done.set()
        shutil.rmtree(pdf.parent, ignore_errors=True)


def work(jobs: JobStore, engine: SearchBackend, pipeline=run_pipeline, max_jobs: int = MAX_INGEST_JOBS,
         stop: threading.Event | None = None, poll: float = POLL_SECONDS) -> None:
    """Take jobs one after another until `stop` is set (forever without one)."""
    stop = stop or threading.Event()
    while not stop.is_set():
        try:
            jobs.reap()
            job = jobs.claim_next(os.getpid(), max_jobs)
        except sqlite3.Error as error:  # a busy or locked queue must not stop the worker for good
            log.warning(json.dumps({"worker": os.getpid(), "queue": type(error).__name__}))
            job = None
        if job is None:
            stop.wait(poll)
            continue
        log.info(json.dumps({"job_id": job["job_id"], "book_id": job["book_id"], "status": "processing"}))
        run_job(job, jobs, engine, pipeline)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    jobs = JobStore(Path(os.environ.get("JOBS_DB", "data/jobs.db")))
    log.info(json.dumps({"worker": os.getpid(), "status": "started", "max_jobs": MAX_INGEST_JOBS}))
    work(jobs, open_search())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
