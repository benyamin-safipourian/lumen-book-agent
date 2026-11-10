"""The job store shared by many worker processes: one job per book, a limit for all, dead owners reaped."""

import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import pytest

from app.api.jobs import DEAD, AlreadyActive, JobStore


def dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def test_a_book_has_one_active_job_at_a_time(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    first = jobs.create("b")
    with pytest.raises(AlreadyActive):
        jobs.create("b")
    assert jobs.create("other")  # another book is free
    jobs.update(first, "done", pages=3)
    assert jobs.create("b")  # after it ended, the book may be ingested again


def test_two_requests_for_the_same_book_at_the_same_moment_only_one_wins(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    results, start = [], threading.Barrier(8)

    def attempt():
        start.wait()
        try:
            results.append(jobs.create("b"))
        except AlreadyActive:
            results.append(None)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(r is not None for r in results) == 1


def test_claim_waits_when_the_slots_are_taken_and_skips_what_is_not_queued(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    a, b, c = jobs.create("a"), jobs.create("b"), jobs.create("c")
    assert jobs.claim(a, 2) == "claimed" and jobs.claim(b, 2) == "claimed"
    assert jobs.claim(c, 2) == "wait"
    jobs.update(a, "done", pages=1)
    assert jobs.claim(c, 2) == "claimed"
    assert jobs.claim(c, 2) == "gone"  # it is processing now, not queued
    assert jobs.claim("nope", 2) == "gone"


def test_never_more_than_the_limit_run_at_once(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    running, worst, lock = 0, 0, threading.Lock()

    def worker(n):
        nonlocal running, worst
        job = jobs.create(f"book{n}")
        while jobs.claim(job, 2) == "wait":
            time.sleep(0.005)
        with lock:
            running += 1
            worst = max(worst, running)
        time.sleep(0.03)
        with lock:
            running -= 1
        jobs.update(job, "done", pages=1)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert worst == 2


def _process_worker(path, n):  # runs in another process
    jobs = JobStore(path)
    job = jobs.create(f"book{n}")
    while jobs.claim(job, 1) == "wait":
        time.sleep(0.005)
    with sqlite3.connect(path) as con:
        busy = con.execute("SELECT count(*) FROM jobs WHERE status = 'processing'").fetchone()[0]
    time.sleep(0.05)
    jobs.update(job, "done", pages=1)
    return busy


def test_the_limit_holds_across_real_processes(tmp_path):
    JobStore(tmp_path / "jobs.db").create("warm-up")  # the table exists before the processes race to make it
    with ProcessPoolExecutor(4) as pool:
        seen = list(pool.map(_process_worker, [tmp_path / "jobs.db"] * 6, range(6)))
    assert max(seen) == 1  # each one saw only itself processing


def test_a_job_of_a_dead_process_is_failed_by_whoever_looks_next(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    gone = jobs.create("a", owner=dead_pid())
    mine = jobs.create("b")  # the owner is this process: alive
    assert jobs.get(gone) == {"job_id": gone, "book_id": "a", "status": "failed", "pages": None, "error": DEAD}
    assert jobs.get(mine)["status"] == "queued"
    assert jobs.create("a")  # the dead job no longer blocks the book
    assert jobs.reap() == 0


def test_reap_runs_when_asking_if_a_book_is_busy_and_when_creating(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    jobs.create("a", owner=dead_pid())
    assert jobs.active("a") is False
    jobs.create("b", owner=dead_pid())
    assert jobs.create("b")


def test_a_table_of_the_first_version_is_replaced(tmp_path):
    with sqlite3.connect(tmp_path / "jobs.db") as con:
        con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, book_id TEXT, status TEXT, pages INTEGER, error TEXT, created_at TEXT, updated_at TEXT)")
    jobs = JobStore(tmp_path / "jobs.db")
    assert jobs.get(jobs.create("a"))["status"] == "queued"
