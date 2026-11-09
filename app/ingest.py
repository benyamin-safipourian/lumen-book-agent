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
    uv run python -m app.ingest SAMPLE/C111216.pdf   # writes data/books/C111216/pages.json
    uv run python -m app.ingest SAMPLE/*.pdf

Output: {"analysis_version": N, "pages": [{"page": 1, "text": "..."}, ...]}
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

from app.analysis.pipeline import ANALYSIS_VERSION, CLEAN_STEPS, clean_with_report

HAIR_SPACE = " "
ZWNJ = "‌"
BIDI_CONTROLS = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩"))
RTL_LETTER = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
LTR_CHAR = re.compile(r"[0-9A-Za-z۰-۹٠-٩]")
ZERO_WIDTH = 0.01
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
    chars = []
    for span in line["spans"]:
        for ch in span["chars"]:
            chars.append((ch["c"], ch["bbox"][0], ch["bbox"][2]))
    out = []
    i = 0
    while i < len(chars):
        c, x0, x1 = chars[i]
        if (
            x1 - x0 < ZERO_WIDTH
            and ARABIC_LETTER.match(c)
            and i + 1 < len(chars)
            and ARABIC_LETTER.match(chars[i + 1][0])
        ):
            nxt = chars[i + 1]
            # The "الله" ligature comes out as ا + ه(zero width) + ل + ل.
            if c == "ه" and i + 2 < len(chars) and nxt[0] == "ل" and chars[i + 2][0] == "ل":
                out.append(("لله", min(x0, nxt[1]), max(x1, chars[i + 2][2])))
                i += 3
                continue
            out.append((nxt[0] + c, min(x0, nxt[1]), max(x1, nxt[2])))
            i += 2
            continue
        out.append(chars[i])
        i += 1
    return out


def _rtl_line(chars: list[tuple[str, float, float]]) -> str:
    """Order characters right to left by position, then restore LTR runs."""
    # Stable sort on the right edge keeps diacritics after their base letter.
    ordered = sorted(enumerate(chars), key=lambda ic: (-round(ic[1][2], 1), ic[0]))
    text = "".join(c for _, (c, _, _) in ordered)
    # Numbers and Latin words were written left to right; flip them back.
    return LTR_RUN.sub(lambda m: m.group(0)[::-1], text)


def extract_page(page: pymupdf.Page) -> str:
    lines = []
    # MuPDF's default clipping drops some formula glyphs (MathType symbols with
    # oversized boxes), so clip ourselves: skip only lines entirely off the page.
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_MEDIABOX_CLIP
    raw = page.get_text("rawdict", flags=flags)
    for block in raw["blocks"]:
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
                lines.append(text)
        lines.append("")  # blank line between blocks
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_pages(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        return [extract_page(page) for page in doc]


def ingest(pdf_path: Path) -> Path:
    """Extract every page, run the clean layer on it and write pages.json."""
    counts: Counter = Counter()
    pages = []
    for i, raw in enumerate(extract_pages(pdf_path)):
        text, page_counts, _ = clean_with_report(raw)
        counts.update(page_counts)
        pages.append({"page": i + 1, "text": text})
    out_dir = Path("data/books") / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pages.json"
    book = {"analysis_version": ANALYSIS_VERSION, "pages": pages}
    out_path.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pdf_path.name}: {len(pages)} pages -> {out_path}")
    for name, _ in CLEAN_STEPS:
        if counts[name]:
            print(f"   {name}: {counts[name]}")
    return out_path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m app.ingest <book.pdf> [<book.pdf> ...]")
        return 1
    for arg in sys.argv[1:]:
        ingest(Path(arg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
