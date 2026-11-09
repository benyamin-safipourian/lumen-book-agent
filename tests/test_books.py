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
