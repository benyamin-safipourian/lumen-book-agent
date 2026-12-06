"""The queue of the ingest jobs shared by the API and the workers (D70): one job per book, a limit for
all the workers, a job whose worker stopped beating back in the queue once."""

import os
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import pytest

from app.api.jobs import DEAD, AlreadyActive, JobStore


def go_silent(path, job_id):
    """What a dead worker leaves: a processing job whose last heartbeat is an hour old."""
    with sqlite3.connect(path) as con:
        con.execute("UPDATE jobs SET updated_at = '2000-01-01T00:00:00+00:00' WHERE job_id = ?", (job_id,))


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


def test_claim_next_takes_the_oldest_with_its_data_and_respects_the_limit(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    a = jobs.create("a", pdf="data/uploads/x/a.pdf", title="A")
    b = jobs.create("b", url="https://x.example/b.pdf", title="B")
    jobs.create("c")
    me = os.getpid()
    assert jobs.claim_next(me, 2) == {"job_id": a, "book_id": "a", "pdf": "data/uploads/x/a.pdf", "url": None, "title": "A"}
    assert jobs.claim_next(me, 2)["job_id"] == b
    assert jobs.claim_next(me, 2) is None  # two are processing: the slots are taken
    jobs.update(a, "done", pages=1)
    assert jobs.claim_next(me, 2)["book_id"] == "c"
    assert jobs.claim_next(me, 5) is None  # nothing queued any more


def test_never_more_than_the_limit_run_at_once(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    for n in range(12):
        jobs.create(f"book{n}")
    running, worst, lock = 0, 0, threading.Lock()

    def worker():
        nonlocal running, worst
        while True:
            job = jobs.claim_next(os.getpid(), 2)
            if job is None:
                if jobs.waiting() == 0:
                    return
                time.sleep(0.005)
                continue
            with lock:
                running += 1
                worst = max(worst, running)
            time.sleep(0.03)
            with lock:
                running -= 1
            jobs.update(job["job_id"], "done", pages=1)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert worst <= 2 and jobs.waiting() == 0


def _process_worker(path):  # runs in another process
    jobs = JobStore(path)
    seen = []
    while jobs.waiting():
        job = jobs.claim_next(os.getpid(), 1)
        if job is None:
            time.sleep(0.005)
            continue
        with sqlite3.connect(path) as con:
            seen.append(con.execute("SELECT count(*) FROM jobs WHERE status = 'processing'").fetchone()[0])
        time.sleep(0.05)
        jobs.update(job["job_id"], "done", pages=1)
    return max(seen, default=0)


def test_the_limit_holds_across_real_processes(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    for n in range(6):
        jobs.create(f"book{n}")
    with ProcessPoolExecutor(4) as pool:
        seen = list(pool.map(_process_worker, [tmp_path / "jobs.db"] * 4))
    assert max(seen) == 1  # each one saw only itself processing


def test_a_job_whose_worker_stopped_beating_goes_back_to_the_queue_once_then_fails(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    job = jobs.create("a", pdf="a.pdf")
    assert jobs.claim_next(1, 1)["job_id"] == job
    jobs.heartbeat(job)
    assert jobs.get(job)["status"] == "processing"  # a fresh heartbeat: the worker is alive, whatever its pid
    go_silent(tmp_path / "jobs.db", job)  # the worker died
    assert jobs.get(job)["status"] == "queued"  # whoever looks next gives it back
    assert jobs.claim_next(2, 1)["job_id"] == job
    go_silent(tmp_path / "jobs.db", job)  # and the next worker died too
    assert jobs.get(job) == {"job_id": job, "book_id": "a", "status": "failed", "pages": None, "error": DEAD}
    assert jobs.create("a")  # the dead job no longer blocks the book


def test_a_queued_job_has_no_owner_and_waits_for_a_worker(tmp_path):
    jobs = JobStore(tmp_path / "jobs.db")
    job = jobs.create("a")
    assert jobs.reap() == 0 and jobs.get(job)["status"] == "queued" and jobs.waiting() == 1


def test_a_table_of_an_older_version_is_replaced(tmp_path):
    with sqlite3.connect(tmp_path / "jobs.db") as con:
        con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, book_id TEXT, status TEXT, pages INTEGER, error TEXT, created_at TEXT, updated_at TEXT)")
    jobs = JobStore(tmp_path / "jobs.db")
    assert jobs.get(jobs.create("a"))["status"] == "queued"


def test_the_worker_keeps_going_after_an_error_of_the_queue(tmp_path, monkeypatch):
    from app.worker import work

    monkeypatch.chdir(tmp_path)  # the job keeps its PDF in data/books/a/
    jobs = JobStore(tmp_path / "jobs.db")
    pdf = tmp_path / "up" / "a.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(b"%PDF-")
    job = jobs.create("a", pdf=str(pdf))
    real, calls = jobs.claim_next, []

    def flaky(owner, max_running):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(owner, max_running)

    monkeypatch.setattr(jobs, "claim_next", flaky)
    stop = threading.Event()
    thread = threading.Thread(target=work, args=(jobs, None), daemon=True,
                              kwargs={"pipeline": lambda *a, **k: stop.set() or 3, "stop": stop, "poll": 0.01})
    thread.start()
    thread.join(10)
    assert jobs.get(job)["status"] == "done" and len(calls) >= 2
