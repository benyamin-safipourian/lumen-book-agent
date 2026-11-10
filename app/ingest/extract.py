"""Extract clean Persian text from a book PDF, page by page.

The sample textbooks (InDesign exports) have three extraction problems that
are fixed here:

1. Word order: PyMuPDF yields each line's words left to right (visual order),
   so Persian lines come out reversed. Tokens are reversed back, while runs of
   left-to-right tokens (numbers, Latin) keep their own order.
2. Broken lam-alef: the "لا" ligature is emitted as a zero-width "ا" followed
   by "ل", giving "معموال" for "معمولا". A real "ا" always has a width, so only
   the zero-width case is swapped.
3. Half-space: the books use HAIR SPACE (U+200A) where a ZWNJ belongs
   ("سال‌ها"). It is treated as a token boundary and written back as ZWNJ.

After extraction every page goes through the clean layer of the analysis
pipeline (app/analysis, D39-D43), and the cleaned text is what gets stored.

Usage:
    uv run python -m app.ingest.extract SAMPLE/C111216.pdf   # writes data/books/C111216/pages.json
    uv run python -m app.ingest.extract SAMPLE/*.pdf

Output: {"analysis_version": N, "pages": [{"page": 1, "text": "..."}, ...]}
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

from app.analysis.pipeline import ANALYSIS_VERSION, CLEAN_STEPS, clean_with_report
from app.ingest.book_format import book_id
from app.ingest.health import page_problems

HAIR_SPACE = " "
ZWNJ = "‌"
BIDI_CONTROLS = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩"))
RTL_LETTER = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
LTR_CHAR = re.compile(r"[0-9A-Za-z۰-۹٠-٩]")
ZERO_WIDTH = 0.01
# Two equal letters whose boxes differ by at most this many points on all four
# edges are one letter printed twice (fake bold). Measured on the sample books:
# real overprint is at distance 0, while the nearest honest repeat of a letter
# is at least a point away.
SAME_SPOT = 0.3
# Two equal lines whose boxes differ by less than this many points are one line
# printed twice.
SAME_LINE = 0.5
# Base letters only (no diacritics, tatweel or digits).
ARABIC_LETTER = re.compile("[ء-غف-يٱ-ۓە]")

# The books use HAIR SPACE both as a half-space ("سال‌ها") and as a tight
# word space ("جسمی و"). It becomes ZWNJ only around common affixes.
ZWNJ_BEFORE = re.compile("\\b(ن?می)\u200a")
ZWNJ_AFTER = re.compile(r" (?=(?:ها|های|هایی|ای|ایم|اید|اند|ام|ات|اش|تر|ترین|پذیر|شناسی|گر)\b)")


def _hair_spaces(text: str) -> str:
    text = ZWNJ_BEFORE.sub(lambda m: m.group(1) + ZWNJ, text)
    text = ZWNJ_AFTER.sub(ZWNJ, text)
    text = text.replace(HAIR_SPACE, " ")
    return re.sub(f"\\s*{ZWNJ}\\s*|{ZWNJ}+", ZWNJ, re.sub(f" {ZWNJ}|{ZWNJ} ", " ", text))


LTR_RUN = re.compile(r"[0-9A-Za-z۰-۹٠-٩][0-9A-Za-z۰-۹٠-٩ .,/%+\-=×^()]*[0-9A-Za-z۰-۹٠-٩]|[0-9A-Za-z۰-۹٠-٩]")


def _line_chars(line: dict) -> list[tuple[str, float, float]]:
    """Characters of a line as (char, x0, x1), with broken ligatures merged.

    A two-letter ligature glyph (لا، ین، نم، نج، تن، تج...) is emitted as its
    letters in swapped order, the first one with zero width. A real letter
    always has a width, so only the zero-width case is swapped back.
    """
    # (char, x0, x1, y0, y1): the vertical edges are only used to spot overprint.
    chars = []
    for span in line["spans"]:
        for ch in span["chars"]:
            b = ch["bbox"]
            chars.append((ch["c"], b[0], b[2], b[1], b[3]))
    out = []
    i = 0
    while i < len(chars):
        c, x0, x1, y0, y1 = chars[i]
        if (
            x1 - x0 < ZERO_WIDTH
            and ARABIC_LETTER.match(c)
            and i + 1 < len(chars)
            and ARABIC_LETTER.match(chars[i + 1][0])
        ):
            nxt = chars[i + 1]
            # The "الله" ligature comes out as ا + ه(zero width) + ل + ل.
            if c == "ه" and i + 2 < len(chars) and nxt[0] == "ل" and chars[i + 2][0] == "ل":
                last = chars[i + 2]
                out.append(("لله", min(x0, nxt[1]), max(x1, last[2]), min(y0, nxt[3]), max(y1, nxt[4])))
                i += 3
                continue
            out.append((nxt[0] + c, min(x0, nxt[1]), max(x1, nxt[2]), min(y0, nxt[3]), max(y1, nxt[4])))
            i += 2
            continue
        out.append(chars[i])
        i += 1
    horizontal = abs(line.get("dir", (1.0, 0.0))[1]) < 0.1
    if horizontal:
        out = _drop_overprint(out)
    return [(c, x0, x1) for c, x0, x1, _, _ in out]


def _drop_overprint(chars: list[tuple]) -> list[tuple]:
    """Remove letters that are printed twice in the same place (fake bold).

    Some books fake bold by printing a span twice with a tiny shift, so every
    letter comes out doubled ("ججررییاانن" for "جریان"). Two equal letters can
    never really sit on top of each other, so the second one is dropped.

    The test compares all four edges: in rotated text and in some table cells
    every letter shares one box, and stacked brace pieces share only x.
    Stacked marks (the dots of "...", the zeros of a fraction) are a few points
    apart, so they stay.
    """
    kept = []
    seen: dict[str, list[tuple]] = {}
    for item in chars:
        c, x0, x1, y0, y1 = item
        width, height = x1 - x0, y1 - y0
        if width >= ZERO_WIDTH and height > 0:
            boxes = seen.setdefault(c, [])
            if any(
                abs(x0 - b0) <= SAME_SPOT
                and abs(x1 - b1) <= SAME_SPOT
                and abs(y0 - d0) <= SAME_SPOT
                and abs(y1 - d1) <= SAME_SPOT
                for b0, b1, d0, d1 in boxes
            ):
                continue
            boxes.append((x0, x1, y0, y1))
        kept.append(item)
    return kept


def _rtl_line(chars: list[tuple[str, float, float]]) -> str:
    """Order characters right to left by position, then restore LTR runs."""
    # Stable sort on the right edge keeps diacritics after their base letter.
    ordered = sorted(enumerate(chars), key=lambda ic: (-round(ic[1][2], 1), ic[0]))
    text = "".join(c for _, (c, _, _) in ordered)
    # Numbers and Latin words were written left to right; flip them back.
    return LTR_RUN.sub(lambda m: m.group(0)[::-1], text)


def _font_style(line: dict) -> tuple[float, bool]:
    """Dominant font size of a line, and whether (almost) all of it is bold."""
    sizes: Counter = Counter()
    bold = total = 0
    for span in line["spans"]:
        n = sum(1 for ch in span["chars"] if not ch["c"].isspace())
        if not n:
            continue
        sizes[round(span["size"])] += n
        total += n
        if "Bold" in span["font"] or span["flags"] & 16:
            bold += n
    if not total:
        return 0.0, False
    return float(sizes.most_common(1)[0][0]), bold / total >= 0.8


def extract_lines(page: pymupdf.Page) -> list[dict]:
    """Text lines of a page in file order, with the font style the PDF gives.

    Each line is {"text", "size", "bold", "bbox", "block", "rel_y"}; "block" is
    the index of the PDF block the line belongs to.
    """
    lines = []
    # MuPDF's default clipping drops some formula glyphs (MathType symbols with
    # oversized boxes), so clip ourselves: skip only lines entirely off the page.
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_MEDIABOX_CLIP
    raw = page.get_text("rawdict", flags=flags)
    for b, block in enumerate(raw["blocks"]):
        for line in block.get("lines", []):
            if not pymupdf.Rect(line["bbox"]).intersects(page.rect):
                continue
            chars = _line_chars(line)
            if any(RTL_LETTER.match(c) for c, _, _ in chars):
                text = _rtl_line(chars)
            else:
                text = "".join(c for c, _, _ in chars)
            text = _hair_spaces(text.translate(BIDI_CONTROLS))
            text = re.sub(r" {2,}", " ", text).strip()
            if text:
                size, bold = _font_style(line)
                lines.append(
                    {
                        "text": text,
                        "size": size,
                        "bold": bold,
                        "bbox": tuple(line["bbox"]),
                        "block": b,
                        # Where the line sits on the page: 0 = top edge, 1 = bottom edge.
                        "rel_y": (line["bbox"][1] + line["bbox"][3]) / 2 / page.rect.height,
                    }
                )
    return [line for i, line in enumerate(lines) if not _is_overprinted(line, lines[max(0, i - 6) : i])]


def _is_overprinted(line: dict, before: list[dict]) -> bool:
    """True when the same line was already printed at the same place (fake bold).

    The boxes must match almost exactly: a fraction's "0" over "0" has the same
    text in two lines but they sit at different heights.
    """
    for other in before:
        if other["text"] == line["text"] and all(
            abs(a - b) <= SAME_LINE for a, b in zip(line["bbox"], other["bbox"])
        ):
            return True
    return False


def lines_to_text(lines: list[dict]) -> str:
    """Plain page text: one line per text line, a blank line between blocks."""
    out: list[str] = []
    for i, line in enumerate(lines):
        if i and line["block"] != lines[i - 1]["block"]:
            out.append("")
        out.append(line["text"])
    return "\n".join(out)


def extract_page(page: pymupdf.Page) -> str:
    return lines_to_text(extract_lines(page))


def extract_pages(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        return [extract_page(page) for page in doc]


def extract_book_lines(pdf_path: Path) -> list[list[dict]]:
    with pymupdf.open(pdf_path) as doc:
        return [extract_lines(page) for page in doc]


def ingest(pdf_path: Path) -> Path:
    """Extract every page, run the clean layer on it and write pages.json."""
    counts: Counter = Counter()
    pages = []
    for i, raw in enumerate(extract_pages(pdf_path)):
        text, page_counts, _ = clean_with_report(raw)
        counts.update(page_counts)
        pages.append({"page": i + 1, "text": text})
    errors, warnings = page_problems([p["text"] for p in pages])
    if errors:
        raise ValueError(f"{pdf_path.name}: " + "; ".join(errors))
    out_dir = Path("data/books") / book_id(pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pages.json"
    book = {"analysis_version": ANALYSIS_VERSION, "warnings": warnings, "pages": pages}
    out_path.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pdf_path.name}: {len(pages)} pages -> {out_path}")
    for name, _ in CLEAN_STEPS:
        if counts[name]:
            print(f"   {name}: {counts[name]}")
    for warning in warnings:
        print(f"   WARNING {warning}")
    return out_path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m app.ingest.extract <book.pdf> [<book.pdf> ...]")
        return 1
    failed = 0
    for arg in sys.argv[1:]:
        try:
            ingest(Path(arg))
        except ValueError as error:  # a scan, for example: the other books go on
            print(error)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
