"""The queue of the ingest jobs in SQLite (D17, D70): the API adds a job, a worker (app.worker) does it.

Every rule that must hold for all the processes (API workers and ingest workers) is in SQLite:
* a book has at most one queued/processing job (a unique index; the second one is refused),
* at most `max_running` jobs process at the same time, in all the workers (`claim_next`),
* a job whose worker stopped beating goes back to the queue once, then fails (`reap`), done by whoever looks next.
A queued job has no owner: it waits for a worker, even across restarts of the API.
"""

import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.dbutil import enable_wal

SCHEMA_VERSION = 3  # 2 = with the owner column; 3 = the job's own data (pdf, url, title) and its tries
STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL, status TEXT NOT NULL, pages INTEGER, error TEXT,
    owner INTEGER, created_at TEXT, updated_at TEXT, pdf TEXT, url TEXT, title TEXT, tries INTEGER DEFAULT 0)""",
    "CREATE UNIQUE INDEX IF NOT EXISTS one_active_job_per_book ON jobs(book_id) WHERE status IN ('queued', 'processing')",
)
DEAD = "the worker that was running it stopped twice before it finished"
MAX_TRIES = 2  # a worker that dies (a restart, a crash) gives its job back once
# A worker writes a heartbeat into its job every HEARTBEAT_SECONDS (app.worker). A job without one for
# STALE_SECONDS is the job of a dead worker. Not a pid: the API and the worker run in different
# containers, where a pid of the other one means nothing.
HEARTBEAT_SECONDS = 30
STALE_SECONDS = 420  # 7 minutes (owner's choice)


class AlreadyActive(Exception):
    """The book already has a job that is queued or processing."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobStore:
    """Kept apart from the search database: a rebuilt index must not forget the jobs."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _con(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)  # we begin and commit ourselves
        if con.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            self._setup(con)
        return con

    def _setup(self, con: sqlite3.Connection) -> None:
        """Make the table (or replace one of an older version). Done alone and checked again inside, because
        another process may be doing the same at this very moment."""
        enable_wal(con)
        con.execute("BEGIN IMMEDIATE")
        try:
            if con.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                con.execute("DROP TABLE IF EXISTS jobs")  # jobs are short-lived: an old table is not worth a migration
                for statement in STATEMENTS:
                    con.execute(statement)
                con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        finally:
            con.execute("COMMIT")

    def create(self, book_id: str, job_id: str | None = None, pdf: str | None = None, url: str | None = None,
               title: str | None = None) -> str:
        """Add a queued job (no owner: any worker may take it)."""
        self.reap()
        job_id = job_id or uuid.uuid4().hex[:12]
        try:
            with closing(self._con()) as con:
                con.execute("INSERT INTO jobs (job_id, book_id, status, created_at, updated_at, pdf, url, title) "
                            "VALUES (?, ?, 'queued', ?, ?, ?, ?, ?)", (job_id, book_id, _now(), _now(), pdf, url, title))
        except sqlite3.IntegrityError as error:
            raise AlreadyActive(book_id) from error
        return job_id

    def claim_next(self, owner: int, max_running: int) -> dict | None:
        """Start the oldest queued job for worker `owner`, or None (nothing queued, or all the slots taken)."""
        with closing(self._con()) as con:
            con.execute("BEGIN IMMEDIATE")  # one process at a time decides, so the limit holds for all
            try:
                if con.execute("SELECT count(*) FROM jobs WHERE status = 'processing'").fetchone()[0] >= max_running:
                    return None
                row = con.execute("SELECT job_id, book_id, pdf, url, title FROM jobs WHERE status = 'queued' "
                                  "ORDER BY created_at, rowid LIMIT 1").fetchone()
                if row is None:
                    return None
                con.execute("UPDATE jobs SET status = 'processing', owner = ?, tries = tries + 1, updated_at = ? "
                            "WHERE job_id = ?", (owner, _now(), row[0]))
                return dict(zip(("job_id", "book_id", "pdf", "url", "title"), row))
            finally:
                con.execute("COMMIT")

    def update(self, job_id: str, status: str, pages: int | None = None, error: str | None = None) -> None:
        with closing(self._con()) as con:
            con.execute("UPDATE jobs SET status = ?, pages = ?, error = ?, updated_at = ? WHERE job_id = ?",
                        (status, pages, error, _now(), job_id))

    def get(self, job_id: str) -> dict | None:
        self.reap()
        with closing(self._con()) as con:
            row = con.execute("SELECT job_id, book_id, status, pages, error FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(zip(("job_id", "book_id", "status", "pages", "error"), row)) if row else None

    def active(self, book_id: str) -> bool:
        self.reap()
        with closing(self._con()) as con:
            return con.execute("SELECT 1 FROM jobs WHERE book_id = ? AND status IN ('queued', 'processing')", (book_id,)).fetchone() is not None

    def reap(self) -> int:
        """A processing job without a heartbeat for STALE_SECONDS (its worker crashed or restarted) goes back to the queue, or fails after
        MAX_TRIES: it would never end otherwise. Returns how many jobs were touched."""
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=STALE_SECONDS)).isoformat(timespec="seconds")
        with closing(self._con()) as con:
            dead = con.execute("SELECT job_id, tries FROM jobs WHERE status = 'processing' AND updated_at < ?", (cutoff,)).fetchall()
            for job_id, tries in dead:
                if tries < MAX_TRIES:
                    con.execute("UPDATE jobs SET status = 'queued', owner = NULL, updated_at = ? WHERE job_id = ?", (_now(), job_id))
                else:
                    con.execute("UPDATE jobs SET status = 'failed', error = ?, updated_at = ? WHERE job_id = ?", (DEAD, _now(), job_id))
            return len(dead)

    def heartbeat(self, job_id: str) -> None:
        """The worker is still on this job."""
        with closing(self._con()) as con:
            con.execute("UPDATE jobs SET updated_at = ? WHERE job_id = ? AND status = 'processing'", (_now(), job_id))

    def waiting(self) -> int:
        """How many jobs are queued (for /health: a number that only grows means no worker is running)."""
        with closing(self._con()) as con:
            return con.execute("SELECT count(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
