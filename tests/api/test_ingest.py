"""Ingest, job status and delete (section 5.4): uploads, URLs, the background job, the key. No network."""

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

import app.api.ingest as ingest_module
from app.agent.llm import Reply
from app.api.ingest import fetch_pdf, is_public, run_pipeline, write_pdf
from app.api.jobs import JobStore
from app.api.main import create_app
from app.search import BookNotLoaded
from app.search.sqlite_bm25 import SqliteBM25
from app.worker import work
from tests.agent.test_agent import scripted, search_call

KEY = {"X-Internal-Key": "secret-key"}


def make_pdf(pages: int = 5, text: bool = True) -> bytes:
    """A small PDF: Latin text, or empty pages (what a scan looks like to the extractor)."""
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page()
        if text:
            for i in range(40):
                page.insert_text((50, 60 + 14 * i), f"Page {n} line {i}: the quasar spectrum shows a large redshift today.", fontsize=10)
    return doc.tobytes()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Everything on disk lives in tmp_path (the code uses data/ relative to the working directory)."""
    monkeypatch.chdir(tmp_path)
    engine = SqliteBM25(tmp_path / "data" / "lumen.db")
    jobs = JobStore(tmp_path / "data" / "jobs.db")
    return tmp_path, engine, jobs


_workers: list[tuple[threading.Event, threading.Thread]] = []


@pytest.fixture(autouse=True)
def _stop_workers():
    """A test that started workers stops them, after their job: a job writes into data/."""
    yield
    for stop, _ in _workers:
        stop.set()
    for _, thread in _workers:
        thread.join(200)
    _workers.clear()


def start_worker(env, pipeline=None, max_jobs=1):
    """What `python -m app.worker` does, in a thread of the test."""
    _, engine, jobs = env
    stop = threading.Event()
    kwargs = {"pipeline": pipeline or run_pipeline, "max_jobs": max_jobs, "stop": stop, "poll": 0.05}
    thread = threading.Thread(target=work, args=(jobs, engine), kwargs=kwargs, daemon=True)
    thread.start()
    _workers.append((stop, thread))


def client_for(env, pipeline=None, llm=None, workers=1, max_jobs=1):
    _, engine, jobs = env
    for _ in range(workers):
        start_worker(env, pipeline, max_jobs)
    return TestClient(create_app(engine, lambda: llm, internal_key="secret-key", jobs=jobs))


def wait(client, job_id, until=("done", "failed")):
    deadline = time.time() + 180  # loading Docling on a busy machine can take more than a minute
    while time.time() < deadline:
        data = client.get(f"/v1/ingest-jobs/{job_id}", headers=KEY).json()
        if data["status"] in until:
            return data
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def upload(client, book_id="my-book", data=None):
    return client.post(f"/v1/books/{book_id}/ingest", headers=KEY, data={"title": "A book"},
                       files={"file": ("book.pdf", make_pdf() if data is None else data, "application/pdf")})


# --- the contract with a fake pipeline ----------------------------------------------


def test_upload_gives_a_job_id_and_the_status_has_the_fields_of_the_contract(env):
    client = client_for(env, pipeline=lambda pdf, book_id, engine, title: 3)
    response = upload(client)
    assert response.status_code == 202 and set(response.json()) == {"job_id"} and len(response.json()["job_id"]) == 12
    status = wait(client, response.json()["job_id"])
    assert status == {"status": "done", "pages": 3}  # no "error" key when there is none


def test_a_failing_job_says_why(env):
    def broken(pdf, book_id, engine, title):
        raise ValueError("this is a scan, it needs OCR")

    client = client_for(env, pipeline=broken)
    status = wait(client, upload(client).json()["job_id"])
    assert status == {"status": "failed", "error": "this is a scan, it needs OCR"}


def test_the_pdf_is_named_after_the_book_and_kept_with_it(env):
    seen = {}

    def spy(pdf, book_id, engine, title):
        seen.update(name=pdf.name, existed=pdf.exists())
        return 1

    tmp, _, _ = env
    client = client_for(env, pipeline=spy)
    wait(client, upload(client, "bio-11").json()["job_id"])
    assert seen == {"name": "bio-11.pdf", "existed": True}
    assert (tmp / "data" / "books" / "bio-11" / "source.pdf").read_bytes().startswith(b"%PDF-")
    assert list((tmp / "data" / "uploads").iterdir()) == []  # the working folder is cleaned


# --- the whole way with the real pipeline ---------------------------------------------


@pytest.mark.slow
def test_ingest_search_chat_and_delete_a_real_book(env):
    tmp, engine, _ = env
    client = client_for(env, llm=scripted(search_call("quasar"), Reply("The spectrum shows redshift [1].")))
    status = wait(client, upload(client, "my-book", make_pdf(5)).json()["job_id"])
    assert status["status"] == "done" and status["pages"] == 5
    assert engine.books() == ["my-book"] and engine.search("my-book", "quasar redshift")
    assert client.get("/health").json() == {"status": "ok", "books": 1, "queued_jobs": 0}
    chat = client.post("/v1/chat", headers=KEY, json={"book_id": "my-book", "question": "What does the spectrum show?"})
    assert chat.status_code == 200 and chat.json()["case"] == "in_book"

    assert client.delete("/v1/books/my-book", headers=KEY).status_code == 204
    assert engine.books() == [] and not (tmp / "data" / "books" / "my-book").exists()
    with pytest.raises(BookNotLoaded):
        engine.search("my-book", "quasar")
    assert client.delete("/v1/books/my-book", headers=KEY).status_code == 404  # already gone


def test_a_scan_fails_with_ocr_and_leaves_nothing_behind(env):
    tmp, _, _ = env
    client = client_for(env)
    status = wait(client, upload(client, "scan", make_pdf(5, text=False)).json()["job_id"])
    assert status["status"] == "failed" and "OCR" in status["error"]
    assert not (tmp / "data" / "books" / "scan").exists() and client.get("/health").json()["books"] == 0


@pytest.mark.slow
def test_ingesting_again_replaces_the_book(env):
    _, engine, _ = env
    client = client_for(env)
    wait(client, upload(client, "again", make_pdf(3)).json()["job_id"])
    status = wait(client, upload(client, "again", make_pdf(4)).json()["job_id"])
    assert status == {"status": "done", "pages": 4} and engine.books() == ["again"]


# --- bad requests -----------------------------------------------------------------


def test_not_a_pdf_and_too_big_are_refused_before_any_job(env, monkeypatch):
    client = client_for(env, pipeline=lambda *a, **k: 1)
    assert upload(client, data=b"<html>not a pdf</html>").status_code == 415
    assert upload(client, data=b"").status_code == 415
    monkeypatch.setattr(ingest_module, "MAX_PDF_BYTES", 100)
    assert upload(client, data=make_pdf(1)).status_code == 413
    tmp, _, _ = env
    assert not list((tmp / "data" / "uploads").iterdir())  # no half file left


def test_send_exactly_one_of_file_and_url_and_a_sane_book_id(env):
    client = client_for(env, pipeline=lambda *a, **k: 1)
    assert client.post("/v1/books/b/ingest", headers=KEY).status_code == 422  # neither
    both = client.post("/v1/books/b/ingest", headers=KEY, data={"title": "A book", "url": "https://x.example/a.pdf"}, files={"file": ("a.pdf", make_pdf(1))})
    assert both.status_code == 422
    assert client.post("/v1/books/b/ingest", headers=KEY, data={"title": "A book", "url": "ftp://x.example/a.pdf"}).status_code == 422
    for bad in ("-x", "a..b", "a%20b", "a" * 101):
        assert client.post(f"/v1/books/{bad}/ingest", headers=KEY, data={"title": "A book", "url": "https://x.example/a.pdf"}).status_code == 422


def test_a_book_that_is_being_ingested_cannot_be_ingested_or_deleted_again(env):
    release = threading.Event()
    client = client_for(env, pipeline=lambda *a, **k: release.wait(10) and 1)
    job = upload(client, "slow").json()["job_id"]
    assert wait(client, job, until=("processing",))["status"] == "processing"
    assert upload(client, "slow").status_code == 409
    assert client.delete("/v1/books/slow", headers=KEY).status_code == 409
    release.set()
    assert wait(client, job)["status"] == "done"
    again = upload(client, "slow")
    assert again.status_code == 202  # free again
    wait(client, again.json()["job_id"])  # a job must not outlive the test: it would write into the real data/ folder


def test_unknown_job_and_bad_job_id(env):
    client = client_for(env)
    assert client.get("/v1/ingest-jobs/abcdef012345", headers=KEY).status_code == 404
    assert client.get("/v1/ingest-jobs/not-a-job-id", headers=KEY).status_code == 422


def test_a_queued_book_waits_for_a_worker_and_survives_a_restart_of_the_api(env):
    calls = []
    without_worker = client_for(env, pipeline=lambda *a, **k: calls.append(1) or 7, workers=0)
    job = upload(without_worker, "waits").json()["job_id"]
    assert without_worker.get("/health").json()["queued_jobs"] == 1
    restarted = client_for(env, pipeline=lambda *a, **k: calls.append(1) or 7)  # a new API, and now a worker
    assert wait(restarted, job) == {"status": "done", "pages": 7}
    assert calls == [1] and restarted.get("/health").json()["queued_jobs"] == 0


def test_two_requests_for_one_book_at_once_give_one_job_and_one_409(env):
    release = threading.Event()
    client = client_for(env, pipeline=lambda *a, **k: release.wait(10) and 1)
    codes, start = [], threading.Barrier(2)

    def post():
        start.wait()
        codes.append(upload(client, "same").status_code)

    threads = [threading.Thread(target=post) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [202, 409]
    release.set()
    jobs = env[2]
    deadline = time.time() + 30
    while jobs.active("same") and time.time() < deadline:  # the job must end before the test: it writes into data/
        time.sleep(0.05)


def test_the_number_of_books_processed_at_once_is_the_setting(env):
    release = threading.Event()
    _, engine, jobs = env

    def run(max_jobs, books):
        client = client_for(env, pipeline=lambda *a, **k: release.wait(10) and 1, workers=2, max_jobs=max_jobs)
        ids = [upload(client, name).json()["job_id"] for name in books]
        time.sleep(0.3)
        states = [client.get(f"/v1/ingest-jobs/{i}", headers=KEY).json()["status"] for i in ids]
        release.set()
        [wait(client, i) for i in ids]
        release.clear()
        return states

    assert run(1, ["one-a", "one-b"]) == ["processing", "queued"]  # the second waits for a free slot
    assert run(2, ["two-a", "two-b"]) == ["processing", "processing"]


def test_every_endpoint_but_health_needs_the_key(env):
    calls = []
    client = client_for(env, pipeline=lambda *a, **k: calls.append(1) or 1)
    requests = [
        ("post", "/v1/books/b/ingest", {"files": {"file": ("a.pdf", make_pdf(1))}}),
        ("get", "/v1/ingest-jobs/abcdef012345", {}),
        ("delete", "/v1/books/b", {}),
    ]
    for method, path, kwargs in requests:
        assert getattr(client, method)(path, **kwargs).status_code == 401
        assert getattr(client, method)(path, headers={"X-Internal-Key": "wrong"}, **kwargs).status_code == 401
    assert calls == [] and client.get("/health").status_code == 200


# --- the URL ----------------------------------------------------------------------


class Files(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.end_headers()
            return
        body = make_pdf(3) if self.path == "/book.pdf" else b"<html>hello</html>"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def web():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.mark.slow
def test_a_book_can_be_fetched_from_a_url(env, web, monkeypatch):
    monkeypatch.setattr(ingest_module, "is_public", lambda host: True)  # the test server is on this machine
    client = client_for(env)
    job = client.post("/v1/books/from-url/ingest", headers=KEY, data={"title": "A book", "url": f"{web}/book.pdf"}).json()["job_id"]
    assert wait(client, job) == {"status": "done", "pages": 3}


@pytest.mark.parametrize("path, message", [("/page.html", "not a PDF"), ("/loop", "too many redirects")])
def test_a_url_that_is_not_a_pdf_or_loops_fails_the_job(env, web, monkeypatch, path, message):
    monkeypatch.setattr(ingest_module, "is_public", lambda host: True)
    client = client_for(env)
    job = client.post("/v1/books/u/ingest", headers=KEY, data={"title": "A book", "url": web + path}).json()["job_id"]
    status = wait(client, job)
    assert status["status"] == "failed" and message in status["error"]


def test_a_url_to_this_machine_or_the_inside_network_is_refused_without_connecting(env, web):
    client = client_for(env)
    for address in (web, "http://10.0.0.5/a.pdf", "http://169.254.169.254/latest/meta-data", "http://[::1]/a.pdf"):
        job = client.post("/v1/books/u/ingest", headers=KEY, data={"title": "A book", "url": address}).json()["job_id"]
        status = wait(client, job)
        assert status["status"] == "failed" and "private or unknown address" in status["error"]


@pytest.mark.parametrize("host, public", [("127.0.0.1", False), ("10.1.2.3", False), ("192.168.1.1", False), ("169.254.169.254", False),
                                           ("::1", False), ("0.0.0.0", False), ("8.8.8.8", True), ("no-such-host.invalid", False)])
def test_is_public(host, public, monkeypatch):
    real = socket.getaddrinfo

    def resolve(name, *args, **kwargs):  # an unknown name fails at once, without asking a slow DNS server
        if name.endswith(".invalid"):
            raise socket.gaierror("no such host")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    assert is_public(host) is public


def test_write_pdf_refuses_what_is_not_a_pdf_and_leaves_no_file(tmp_path):
    dest = tmp_path / "x" / "a.pdf"
    for parts in ([b"hello"], [], [b"%PDF-1.4", b"x" * 20]):
        with pytest.raises(ValueError):
            write_pdf(iter(parts), dest, max_bytes=10)
        assert not dest.exists()
    write_pdf(iter([b"%PDF-1.4 ok"]), dest, max_bytes=100)
    assert dest.read_bytes() == b"%PDF-1.4 ok"


def test_the_error_of_a_job_does_not_show_the_url(env, monkeypatch):
    monkeypatch.setattr(ingest_module, "is_public", lambda host: True)
    client = client_for(env)
    secret_url = "http://user:pa55word@127.0.0.1:9/a.pdf"  # nothing listens on port 9
    job = client.post("/v1/books/u/ingest", headers=KEY, data={"title": "A book", "url": secret_url}).json()["job_id"]
    status = wait(client, job)
    assert status["status"] == "failed" and "pa55word" not in json.dumps(status)


def test_the_admin_must_give_the_title_and_it_reaches_the_reader(env):
    seen = []
    client = client_for(env, pipeline=lambda pdf, book_id, engine, title: seen.append(title) or 1)
    pdf_file = {"file": ("book.pdf", make_pdf(), "application/pdf")}
    assert client.post("/v1/books/no-title/ingest", headers=KEY, files=pdf_file).status_code == 422
    assert client.post("/v1/books/no-title/ingest", headers=KEY, data={"title": "   "}, files=pdf_file).status_code == 422
    response = client.post("/v1/books/with-title/ingest", headers=KEY, data={"title": "  Biology 2  "}, files=pdf_file)
    wait(client, response.json()["job_id"])
    assert seen == ["Biology 2"]
