"""The syntax of book.md, in one place.

app/ingest/markdown.py writes book.md and app/ingest/chunker.py reads it. Both use these
helpers, so a change of the format cannot silently break the reader (for
example every chunk ending up on page 1).

    <!-- page 28 | printed 20 -->      page marker ("printed" is optional)
    ## گفتار ۱ حواس ویژه                 heading, 1 to 6 hashes and one space
"""

import re

PAGE_MARK = re.compile(r"^<!-- page (\d+)")
HEADING = re.compile(r"^(#{1,6}) (.+)$")


def page_marker(page: int, printed: str | None = None) -> str:
    return f"<!-- page {page}" + (f" | printed {printed}" if printed else "") + " -->"


def heading_line(depth: int, title: str) -> str:
    return "#" * depth + " " + title
