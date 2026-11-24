"""Getting a PDF into the index: save or download it, then read it (Docling + pdftotext) -> book.md -> chunks -> index."""

import ipaddress
import json
import os
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from app.ingest import chunker
from app.ingest import pdf as pdf_reader
from app.search import SearchBackend

MAX_PDF_BYTES = int(os.environ.get("MAX_PDF_MB", "200")) * 1024 * 1024
UPLOADS = Path("data/uploads")
# Ingesting a 285-page book peaked at about 490 MB: the default is one at a time for the shared server.
MAX_INGEST_JOBS = int(os.environ.get("MAX_INGEST_JOBS", "1"))
MAX_REDIRECTS = 3
CHUNK = 1024 * 1024


def is_public(host: str) -> bool:
    """True when every address of the host is a public one (not this machine, not the network inside)."""
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return bool(addresses) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses)


def write_pdf(chunks, dest: Path, max_bytes: int | None = None) -> None:
    """Write the bytes to `dest`; refuse what is not a PDF or is too big, and leave nothing behind."""
    limit = MAX_PDF_BYTES if max_bytes is None else max_bytes
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with dest.open("wb") as out:
            for part in chunks:
                if size == 0 and not part.startswith(b"%PDF-"):
                    raise ValueError("this is not a PDF file")
                size += len(part)
                if size > limit:
                    raise ValueError(f"the file is bigger than {limit // (1024 * 1024)} MB")
                out.write(part)
        if size == 0:
            raise ValueError("this is not a PDF file")
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def fetch_pdf(url: str, dest: Path) -> None:
    """Download a PDF. Only http(s) to public addresses, at most a few redirects, each one checked again.

    shortcut: the name is checked, then connected again by name, so a DNS answer that changes in
    between slips through; the caller is our own backend (X-Internal-Key). Upgrade: connect to the checked IP.
    """
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("the URL must be http or https")
        if not is_public(parsed.hostname):
            raise ValueError("the URL points to a private or unknown address")
        with httpx.stream("GET", url, follow_redirects=False, timeout=60) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            response.raise_for_status()
            write_pdf(response.iter_bytes(CHUNK), dest)
            return
    raise ValueError("too many redirects")


def run_pipeline(pdf: Path, book_id: str, engine: SearchBackend, title: str) -> int:
    """All the steps for one book. `pdf` must be named <book_id>.pdf (the folder of the book is made from the name)."""
    pdf_reader.convert(pdf, title)  # pages.json, book.md, structure.json (D61); title from the admin (D64)
    chunker.write_chunks(book_id)
    engine.load_book(chunker.BOOKS / book_id, force=True)
    return len(json.loads((chunker.BOOKS / book_id / "pages.json").read_text(encoding="utf-8"))["pages"])
