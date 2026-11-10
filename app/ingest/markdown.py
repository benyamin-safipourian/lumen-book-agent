"""Turn a book PDF into Markdown (book.md): the text of the book with # headings.

The text is the same clean text as pages.json. What this module adds is the
structure: which lines are headings, at which level. A chunker can then cut the
book at headings instead of at page ends.

A heading is found from what the PDF knows about each line, not from its words:

* it is bold,
* it is short and does not read like a sentence,
* its level comes from its size relative to the body text of the same book,
  or from a label the book itself uses ("فصل", "گفتار", "درس", "1-2 ...").

Every size is compared with the body size of the same book, because the books
differ (body 12 in chemistry, 14 elsewhere). Boxes (فعالیت، کاردرکلاس ...) are
found by their fixed titles, because their size differs from book to book.

Usage:
    uv run python -m app.ingest.markdown SAMPLE/C111216.pdf   # data/books/C111216/book.md
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from app.analysis.pipeline import clean
from app.ingest.book_format import book_id, heading_line, page_marker
from app.ingest.health import heading_problems, page_problems
from app.ingest.extract import extract_book_lines, lines_to_text

ZWNJ = chr(0x200C)
LETTERS = "ء-يپچژکگی\u06c0"
LETTER = re.compile(f"[{LETTERS}]")
DIGITS = "0-9۰-۹٠-٩"
DIGIT_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
ONLY_DIGITS = re.compile(f"[{DIGITS}]{{1,4}}")

# Levels, before they are squeezed into # ## ### ####.
CHAPTER, SECTION, SUBSECTION, BOX = 1, 2, 3, 4

# A heading at least this many times the body size is a chapter / a section.
CHAPTER_RATIO = 1.65
# Used when the book has no title size that repeats: chapters are this share of the largest.
CHAPTER_SHARE = 0.95
SECTION_RATIO = 1.35
# A bold line below this share of the body size is not a heading (captions, notes).
MIN_RATIO = 0.95
MAX_WORDS = 12
# Top and bottom share of the page where page numbers and running headers live.
MARGIN_BAND = 0.1
# A running header is a line of the margin that shows up on this many pages.
RUNNING_HEADER_PAGES = 4
# A book has page numbers when this many pages follow the same offset.
MIN_NUMBERED_PAGES = 5

# Fixed titles of the boxes in these books, written without spaces and half-spaces.
BOX_TITLES = (
    "فعالیت|کاردرکلاس|تمرین|تمرینهایدورهای|مثال|نمونهحلشده|آیامیدانید|بیشتربدانید"
    "|خودرابیازمایید|باهمبیندیشیم|درمیانتارنماها|کاوشکنید|آزمایش|پرسش|واژهشناسی"
    "|تفکرنقادانه|خواندنی"
)
BOX_TITLE = re.compile(f"^(?:{BOX_TITLES})[{DIGITS}()\\-–ـ.]*$|^پیوندبا")
LABEL_ONLY = re.compile("^(فصل|درس|گفتار)$")
LABEL_AFTER_NUMBER = re.compile(f"^([{DIGITS}]+)\\s*(فصل|درس|گفتار)$")
CHAPTER_LABEL = re.compile("^فصل(?![ء-ي])")
SECTION_LABEL = re.compile("^(?:گفتار|درس)(?![ء-ي])")
# "1-2 title", "1ـ 2 title": the section numbers of the physics book.
SECTION_NUMBER = re.compile(f"^[{DIGITS}]+\\s*[-–ـ]+\\s*[{DIGITS}]+\\s*\\S")
# A page of the table of contents: lines with dot leaders, or "فصل 1 - title".
# The table of contents sits in the first pages; fill-in blanks later on also use dots.
TOC_LAST_PAGE = 10
LEADERS = re.compile(r"\.{4,}")
TOC_ENTRY = re.compile(f"^(?:فصل|گفتار|درس)\\s*[{DIGITS}]+\\s*[-:]")


def _squash(text: str) -> str:
    """Text without spaces, half-spaces and diacritics, for comparing titles."""
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    return re.sub(f"[\\s{ZWNJ}ـ]", "", text)


def body_size(pages: list[list[dict]]) -> float:
    """The size most of the book's plain text is set in."""
    sizes: Counter = Counter()
    for lines in pages:
        for line in lines:
            if not line["bold"]:
                sizes[line["size"]] += len(line["text"])
    if not sizes:
        raise ValueError("no plain text in this PDF (a scan, or empty): there is nothing to structure")
    return sizes.most_common(1)[0][0]


def is_toc_page(lines: list[dict], number: int) -> bool:
    if number > TOC_LAST_PAGE:
        return False
    texts = [line["text"] for line in lines]
    leaders = sum(1 for t in texts if LEADERS.search(t))
    entries = sum(1 for t in texts if TOC_ENTRY.match(t))
    return leaders >= 4 or entries >= 4


def _number(text: str) -> int:
    return int(text.translate(DIGIT_TO_ASCII))


def printed_offset(pages: list[list[dict]]) -> int | None:
    """printed page number - PDF page number, as most pages of the book have it.

    The printed number of a page is the PDF page number plus one fixed offset
    (page 28 of the PDF is printed "20"). A lone number in the margin that does
    not follow this is not a page number (an axis label, a table value).
    """
    offsets: Counter = Counter()
    for number, lines in enumerate(pages, start=1):
        for line in lines:
            if ONLY_DIGITS.fullmatch(line["text"]) and _in_margin(line):
                offsets[_number(line["text"]) - number] += 1
    if not offsets:
        return None
    offset, seen = offsets.most_common(1)[0]
    return offset if seen >= MIN_NUMBERED_PAGES else None


def _in_margin(line: dict) -> bool:
    return line["rel_y"] < MARGIN_BAND or line["rel_y"] > 1 - MARGIN_BAND


def _header_key(text: str) -> str:
    """A margin line without its digits: some books print the page number in it."""
    return re.sub(f"[{DIGITS}]+", "", text).strip(" :")


def running_headers(pages: list[list[dict]]) -> set[str]:
    """Lines of the top/bottom margin that repeat on many pages (bold or not).

    Box titles also repeat at the top of pages, but they are content, so they
    are never taken for running headers.
    """
    seen: Counter = Counter()
    for lines in pages:
        texts = {
            _header_key(line["text"])
            for line in lines
            if (line["rel_y"] < MARGIN_BAND or line["rel_y"] > 1 - MARGIN_BAND)
            and len(LETTER.findall(line["text"])) >= 3
            and not BOX_TITLE.match(_squash(line["text"]))
        }
        seen.update(texts)
    return {t for t, n in seen.items() if n >= RUNNING_HEADER_PAGES}


def _looks_like_title(line: dict) -> bool:
    """Bold, short, mostly Persian letters, and not ending like a sentence."""
    if not line["bold"]:
        return False
    text = line["text"]
    letters = len(LETTER.findall(text))
    if letters < 2 or len(text.split()) > MAX_WORDS or len(text) > 100:
        return False
    if text[-1] in ".:؛،?؟!":
        return False
    return letters >= 0.5 * len(re.sub(r"\s", "", text))  # not an ISBN, a formula...


def chapter_min_size(pages: list[list[dict]], body: float) -> float:
    """The smallest size a chapter title can have in this book.

    Chapter titles are the largest titles that come up at least three times
    (a book has several chapters); the cover and decorations come up once.
    Lesson titles can be nearly as big (24 against 26), so the limit sits just under it.
    """
    sizes: Counter = Counter()
    for lines in pages:
        for line in lines:
            if _looks_like_title(line) and line["size"] >= body * SECTION_RATIO:
                if not BOX_TITLE.match(_squash(line["text"])):
                    sizes[line["size"]] += 1
    common = [size for size, n in sizes.items() if n >= 3]
    return CHAPTER_SHARE * max(common) if common else body * CHAPTER_RATIO


def heading_level(line: dict, body: float, chapter_min: float) -> int | None:
    """Level of a heading line, or None when the line is ordinary text."""
    if not _looks_like_title(line):
        return None
    text = line["text"]
    if BOX_TITLE.match(_squash(text)):
        return BOX
    ratio = line["size"] / body
    big_enough = ratio >= MIN_RATIO
    if (CHAPTER_LABEL.match(text) and big_enough) or line["size"] >= chapter_min:
        return CHAPTER
    if (SECTION_LABEL.match(text) and big_enough) or SECTION_NUMBER.match(text) or ratio >= SECTION_RATIO:
        return SECTION
    if big_enough:
        return SUBSECTION
    return None


def _heading_text(text: str) -> str:
    text = clean(text)
    # A digit glued to the last letter or ")" is a footnote mark or a lesson number.
    # A digit after a space ("فعالیت 3") belongs to the title and stays.
    return re.sub(f"(?<=[{LETTERS})])[{DIGITS}]+$", "", text).strip()


def _merge_headings(items: list[dict]) -> list[dict]:
    """Join the lines of a heading that is set on two lines ("فصل 2" + "حواس")."""
    merged: list[dict] = []
    for item in items:
        prev = merged[-1] if merged else None
        if (
            prev
            and item["level"] == prev["level"] != BOX
            and item["after"] == prev["after"]  # no text between the two lines
            and abs(item["y"] - prev["y"]) <= 2.5 * max(item["size"], prev["size"])
        ):
            parts = prev["parts"] + [item["text"]]
            prev["parts"] = sorted(parts, key=lambda t: 0 if re.match("^(فصل|درس|گفتار)", t) else 1)
            prev["y"] = min(prev["y"], item["y"])
            continue
        merged.append({**item, "parts": [item["text"]]})
    return merged


def _insert_position(ys: list[float], y: float) -> int:
    """Where in the body lines a heading at height y belongs.

    The PDF lists lines in an order that is mostly, not always, top to bottom.
    The best place is the one where the fewest lines are on the wrong side.
    """
    cost = sum(1 for v in ys if v < y)  # position 0: every line above y is on the wrong side
    best, best_cost = 0, cost
    for k, v in enumerate(ys, start=1):
        cost += (1 if v > y else 0) - (1 if v < y else 0)
        if cost < best_cost:
            best, best_cost = k, cost
    return best


def page_items(
    lines: list[dict], body: float, chapter_min: float, headers: set[str], expected: int | None = None
) -> tuple[str | None, list[dict]]:
    """Split one page into its printed page number and a list of items.

    An item is {"heading": level, "text"} or {"text"}; the order is the reading
    order. The PDF lists a heading block late (the title of a box often comes
    last), so each heading is put where it sits on the page. `expected` is the
    printed number this page should have (see printed_offset), or None.
    """
    printed = None
    body_lines: list[dict] = []
    candidates: list[dict] = []
    for line in lines:
        text = line["text"]
        margin = _in_margin(line)
        if expected is not None and margin and ONLY_DIGITS.fullmatch(text) and _number(text) == expected:
            printed = text
            continue
        if _header_key(text) in headers and margin:
            continue
        if ONLY_DIGITS.fullmatch(text) and line["bold"] and line["size"] > body * SECTION_RATIO:
            continue  # the big chapter number
        m = LABEL_AFTER_NUMBER.match(text)
        if m:
            line = {**line, "text": f"{m.group(2)} {m.group(1)}"}
        elif LABEL_ONLY.match(text) and line["bold"]:
            continue  # "فصل" alone; its number or title is on another line
        level = heading_level(line, body, chapter_min)
        if level:
            candidates.append(
                {
                    "level": level,
                    "text": line["text"],
                    "size": line["size"],
                    "y": line["bbox"][1],
                    "after": len(body_lines),  # body lines listed before it
                }
            )
        else:
            body_lines.append(line)

    ys = [line["bbox"][1] for line in body_lines]
    headings = _merge_headings(candidates)
    for h in headings:
        h["pos"] = _insert_position(ys, h["y"])
    headings.sort(key=lambda h: (h["pos"], h["y"]))

    items: list[dict] = []
    segment: list[dict] = []

    def flush() -> None:
        if segment:
            items.append({"text": clean(lines_to_text(segment))})
            segment.clear()

    def heading(h: dict) -> None:
        flush()
        items.append({"heading": h["level"], "text": _heading_text(" ".join(h["parts"]))})

    pending = iter(headings)
    h = next(pending, None)
    for k, line in enumerate(body_lines):
        while h and h["pos"] <= k:
            heading(h)
            h = next(pending, None)
        segment.append(line)
    flush()
    while h:
        heading(h)
        h = next(pending, None)
    return printed, [i for i in items if i["text"]]


def build_book(pages: list[list[dict]]) -> dict:
    """The structure of a book: pages as items, and the outline of headings."""
    body = body_size(pages)
    headers = running_headers(pages)
    chapter_min = chapter_min_size(pages, body)
    offset = printed_offset(pages)
    book_pages = []
    for number, lines in enumerate(pages, start=1):
        if is_toc_page(lines, number):
            book_pages.append({"page": number, "toc": True, "printed": None, "items": []})
            continue
        printed, items = page_items(lines, body, chapter_min, headers, None if offset is None else number + offset)
        book_pages.append({"page": number, "toc": False, "printed": printed, "items": items})
    used = sorted({i["heading"] for p in book_pages for i in p["items"] if "heading" in i})
    depth = {level: n for n, level in enumerate(used, start=1)}
    for p in book_pages:
        for i in p["items"]:
            if "heading" in i:
                i["heading"] = depth[i["heading"]]
    return {"body_size": body, "chapter_min": chapter_min, "pages": book_pages}


def render(book: dict) -> str:
    out = []
    for p in book["pages"]:
        if p["toc"]:
            continue
        out.append(page_marker(p["page"], p["printed"]))
        for i in p["items"]:
            out.append(heading_line(i["heading"], i["text"]) if "heading" in i else i["text"])
    return "\n\n".join(out) + "\n"


def outline(book: dict) -> list[dict]:
    return [
        {"page": p["page"], "level": i["heading"], "text": i["text"]}
        for p in book["pages"]
        for i in p["items"]
        if "heading" in i
    ]


def convert(pdf_path: Path) -> Path:
    lines = extract_book_lines(pdf_path)
    errors, _ = page_problems([" ".join(line["text"] for line in page) for page in lines])
    if errors:
        raise ValueError(f"{pdf_path.name}: " + "; ".join(errors))
    book = build_book(lines)
    out_dir = Path("data/books") / book_id(pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "book.md").write_text(render(book), encoding="utf-8")
    headings = outline(book)
    structure = {
        "source": pdf_path.name,
        "warnings": heading_problems(len(book["pages"]), len(headings)),
        "body_size": book["body_size"],
        "toc_pages": [p["page"] for p in book["pages"] if p["toc"]],
        "outline": headings,
    }
    (out_dir / "structure.json").write_text(json.dumps(structure, ensure_ascii=False, indent=1), encoding="utf-8")
    levels = Counter(h["level"] for h in structure["outline"])
    print(f"{pdf_path.name}: body {book['body_size']:g}, headings per level {dict(sorted(levels.items()))}")
    for warning in structure["warnings"]:
        print(f"   WARNING {warning}")
    return out_dir / "book.md"


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m app.ingest.markdown <book.pdf> [<book.pdf> ...]")
        return 1
    failed = 0
    for arg in sys.argv[1:]:
        try:
            convert(Path(arg))
        except ValueError as error:
            print(f"{arg}: {error}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
