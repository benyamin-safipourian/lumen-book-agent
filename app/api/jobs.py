"""The state of the ingest jobs in SQLite (D17: the work runs in the background, its state can be asked).

Many worker processes share this file, so every rule that must hold for all of them is in SQLite:
* a book has at most one queued/processing job (a unique index; the second one is refused),
* at most `max_running` jobs process at the same time, in all the processes (`claim`),
* a job whose process died is failed (`reap`), by whoever looks next.
"""

import os
import sys
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from app.dbutil import enable_wal

SCHEMA_VERSION = 2  # 2 = with the owner column; PRAGMA user_version tells which one a file has
STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL, status TEXT NOT NULL, pages INTEGER, error TEXT,
    owner INTEGER, created_at TEXT, updated_at TEXT)""",
    "CREATE UNIQUE INDEX IF NOT EXISTS one_active_job_per_book ON jobs(book_id) WHERE status IN ('queued', 'processing')",
)
DEAD = "the process that was running it stopped before it finished"


class AlreadyActive(Exception):
    """The book already has a job that is queued or processing."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _alive(pid: int) -> bool:
    """shortcut: a pid that another process reused after the owner died looks alive; the job then waits until that one ends."""
    if sys.platform == "win32":
        return _alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _alive_windows(pid: int) -> bool:
    """os.kill(pid, 0) does not test a process on Windows (it raises WinError 87): ask the system instead."""
    import ctypes
    from ctypes import wintypes

    query_limited_information, still_active = 0x1000, 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(query_limited_information, False, pid)
    if not handle:
        # Access denied means the process exists but belongs to someone else; anything else: no such process.
        return ctypes.get_last_error() == 5
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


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

    def create(self, book_id: str, job_id: str | None = None, owner: int | None = None) -> str:
        self.reap()
        job_id = job_id or uuid.uuid4().hex[:12]
        try:
            with closing(self._con()) as con:
                con.execute("INSERT INTO jobs VALUES (?, ?, 'queued', NULL, NULL, ?, ?, ?)",
                            (job_id, book_id, os.getpid() if owner is None else owner, _now(), _now()))
        except sqlite3.IntegrityError as error:
            raise AlreadyActive(book_id) from error
        return job_id

    def claim(self, job_id: str, max_running: int) -> str:
        """Try to start the job: "claimed", "wait" (all the slots are taken) or "gone" (it is not queued any more)."""
        with closing(self._con()) as con:
            con.execute("BEGIN IMMEDIATE")  # one process at a time decides, so the limit holds for all
            try:
                if con.execute("SELECT 1 FROM jobs WHERE job_id = ? AND status = 'queued'", (job_id,)).fetchone() is None:
                    result = "gone"
                elif con.execute("SELECT count(*) FROM jobs WHERE status = 'processing'").fetchone()[0] >= max_running:
                    result = "wait"
                else:
                    con.execute("UPDATE jobs SET status = 'processing', updated_at = ? WHERE job_id = ?", (_now(), job_id))
                    result = "claimed"
            finally:
                con.execute("COMMIT")
        return result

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
        """Fail the unfinished jobs whose process is gone (a crash, a restart): they would never end."""
        with closing(self._con()) as con:
            owners = [r[0] for r in con.execute("SELECT DISTINCT owner FROM jobs WHERE status IN ('queued', 'processing')")]
            dead = [pid for pid in owners if pid is not None and not _alive(pid)]
            for pid in dead:
                con.execute("UPDATE jobs SET status = 'failed', error = ?, updated_at = ? "
                            "WHERE owner = ? AND status IN ('queued', 'processing')", (DEAD, _now(), pid))
            return len(dead)
