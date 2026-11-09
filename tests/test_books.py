"""Whole-book checks on the sample PDFs in SAMPLE/ (not in git).

Skipped when SAMPLE/ has no PDFs. Takes about ten seconds.
"""

import re
from pathlib import Path

import pytest

from app.analysis.pipeline import clean
from app.ingest import extract_pages

PDFS = sorted(Path("SAMPLE").glob("*.pdf"))
NUMBER = re.compile(r"[0-9۰-۹٠-٩]+(?:[./:,][0-9۰-۹٠-٩]+)*")
LATIN = re.compile(r"[A-Za-z]+")
PRIVATE_USE = re.compile("[\ue000-\uf8ff]")


@pytest.fixture(scope="module", params=PDFS, ids=[p.stem for p in PDFS])
def book(request):
    raw = extract_pages(request.param)
    return raw, [clean(page) for page in raw]


pytestmark = pytest.mark.skipif(not PDFS, reason="no sample PDFs in SAMPLE/")


def test_numbers_and_latin_unchanged(book):
    raw, cleaned = book
    for n, (before, after) in enumerate(zip(raw, cleaned), start=1):
        assert NUMBER.findall(before) == NUMBER.findall(after), f"page {n}"
        assert LATIN.findall(before) == LATIN.findall(after), f"page {n}"


def test_no_unknown_mathtype_symbols(book):
    _, cleaned = book
    left = {f"U+{ord(c):04X}" for page in cleaned for c in PRIVATE_USE.findall(page)}
    assert not left, f"add these to filters.PUA_MAP (D41): {sorted(left)}"


def test_no_arabic_letter_forms(book):
    _, cleaned = book
    assert not any(re.search("[كيى]", page) for page in cleaned)


# --- book.md (app/markdown.py) ---------------------------------------------

from app.ingest import extract_book_lines  # noqa: E402
from app.markdown import build_book, outline, render  # noqa: E402

WORD = re.compile(r"[ء-يپچژکگی]{2,}")


@pytest.fixture(scope="module", params=PDFS, ids=[p.stem for p in PDFS])
def structure(request):
    pages = extract_book_lines(request.param)
    built = build_book(pages)
    return pages, built, render(built)


def test_book_has_chapters_and_sections(structure):
    _, built, _ = structure
    levels = [h["level"] for h in outline(built)]
    assert levels.count(1) >= 3, "a book has at least three chapters"
    assert any(level >= 2 for level in levels)


def test_no_empty_heading(structure):
    _, built, _ = structure
    for h in outline(built):
        assert h["text"].strip(), f"empty heading on page {h['page']}"


def test_book_md_keeps_the_text(structure):
    # Only the contents pages and the margins are left out, so nearly every
    # word of the pages is still in book.md.
    pages, _, md = structure
    before = sum(len(WORD.findall(line["text"])) for lines in pages for line in lines)
    after = len(WORD.findall(md))
    assert 0.9 <= after / before <= 1.02, f"{after} words of {before}"
