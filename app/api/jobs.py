"""The state of the ingest jobs in SQLite (D17: the work runs in the background, its state can be asked)."""

import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL, status TEXT NOT NULL,
    pages INTEGER, error TEXT, created_at TEXT, updated_at TEXT)"""
ACTIVE = ("queued", "processing")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobStore:
    """Kept apart from the search database: a rebuilt index must not forget the jobs."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _con(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=30)
        con.execute(SCHEMA)
        return con

    def create(self, book_id: str, job_id: str | None = None) -> str:
        job_id = job_id or uuid.uuid4().hex[:12]
        with closing(self._con()) as con, con:
            con.execute("INSERT INTO jobs VALUES (?, ?, 'queued', NULL, NULL, ?, ?)", (job_id, book_id, _now(), _now()))
        return job_id

    def update(self, job_id: str, status: str, pages: int | None = None, error: str | None = None) -> None:
        with closing(self._con()) as con, con:
            con.execute("UPDATE jobs SET status = ?, pages = ?, error = ?, updated_at = ? WHERE job_id = ?",
                        (status, pages, error, _now(), job_id))

    def get(self, job_id: str) -> dict | None:
        with closing(self._con()) as con:
            row = con.execute("SELECT job_id, book_id, status, pages, error FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(zip(("job_id", "book_id", "status", "pages", "error"), row)) if row else None

    def active(self, book_id: str) -> bool:
        with closing(self._con()) as con:
            return con.execute("SELECT 1 FROM jobs WHERE book_id = ? AND status IN ('queued', 'processing')", (book_id,)).fetchone() is not None

    def fail_interrupted(self) -> int:
        """At start: a job that was running when the service stopped will never finish. One worker process is assumed."""
        with closing(self._con()) as con, con:
            return con.execute("UPDATE jobs SET status = 'failed', error = 'the service stopped before it finished', updated_at = ? "
                               "WHERE status IN ('queued', 'processing')", (_now(),)).rowcount
