"""The syntax of book.md, in one place.

app/ingest/markdown.py writes book.md and app/ingest/chunker.py reads it. Both use these
helpers, so a change of the format cannot silently break the reader (for
example every chunk ending up on page 1).

    <!-- page 28 | printed 20 -->      page marker ("printed" is optional)
    ## گفتار ۱ حواس ویژه                 heading, 1 to 6 hashes and one space
"""

import hashlib
import re
from pathlib import Path

# A book id is a folder name and the base of a table name of the search database (as hex).
BOOK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
BOOK_ID = re.compile(BOOK_ID_PATTERN)
PAGE_MARK = re.compile(r"^<!-- page (\d+)")
HEADING = re.compile(r"^(#{1,6}) (.+)$")


def page_marker(page: int, printed: str | None = None) -> str:
    return f"<!-- page {page}" + (f" | printed {printed}" if printed else "") + " -->"


def heading_line(depth: int, title: str) -> str:
    return "#" * depth + " " + title


def book_id(pdf_path: Path | str) -> str:
    """The id of a book: its file name when that is safe, else the letters and digits of it plus a
    short hash of the whole name (so 'a-b' and 'a_b', or two Persian names, never collide)."""
    stem = Path(pdf_path).stem
    if BOOK_ID.match(stem):
        return stem
    ascii_part = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_") or "book"
    return f"{ascii_part}_{hashlib.sha1(stem.encode()).hexdigest()[:6]}"
