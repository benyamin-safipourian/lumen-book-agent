"""Whole-book checks on the sample PDFs in SAMPLE/ (not in git).

Skipped when SAMPLE/ has no PDFs. Takes about ten seconds.
"""

import re
from collections import namedtuple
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


Structure = namedtuple("Structure", "stem pages built markdown")


@pytest.fixture(scope="module", params=PDFS, ids=[p.stem for p in PDFS])
def structure(request):
    pages = extract_book_lines(request.param)
    built = build_book(pages)
    return Structure(request.param.stem, pages, built, render(built))


def test_book_has_chapters_and_sections(structure):
    built = structure.built
    levels = [h["level"] for h in outline(built)]
    assert levels.count(1) >= 3, "a book has at least three chapters"
    assert any(level >= 2 for level in levels)


def test_no_empty_heading(structure):
    built = structure.built
    for h in outline(built):
        assert h["text"].strip(), f"empty heading on page {h['page']}"


def test_book_md_keeps_the_text(structure):
    # Only the contents pages and the margins are left out, so nearly every
    # word of the pages is still in book.md.
    pages, md = structure.pages, structure.markdown
    before = sum(len(WORD.findall(line["text"])) for lines in pages for line in lines)
    after = len(WORD.findall(md))
    assert 0.9 <= after / before <= 1.02, f"{after} words of {before}"


# --- chunks (app/chunker.py) -----------------------------------------------

import json  # noqa: E402

from app.chunker import TOKENIZER_FILE, Chunker, Config, parse_book, token_counter  # noqa: E402

MAX_TOKENS = Config().max_tokens


@pytest.fixture(scope="module")
def chunker():
    if not TOKENIZER_FILE.exists():
        pytest.skip(f"{TOKENIZER_FILE} is not downloaded")
    return Chunker(token_counter())


@pytest.fixture(scope="module")
def chunked(structure, chunker):
    return parse_book(structure.markdown), chunker.chunk_book(structure.markdown, structure.stem), structure


def test_every_word_of_every_section_is_in_a_chunk(chunked):
    sections, chunks, _ = chunked
    for k, section in enumerate(sections):
        cores = " ".join(c["core"] for c in chunks if c["section"] == k)
        assert re.sub(r"\s+", " ", cores) == re.sub(r"\s+", " ", section.text).strip(), f"section {k}"


def test_chunks_fit_the_model(chunked):
    _, chunks, _ = chunked
    assert max(c["tokens"] for c in chunks) <= MAX_TOKENS
    big = [c for c in chunks if c["core_tokens"] > 350]
    assert len(big) <= 0.01 * len(chunks), "cores bigger than the limit come only from huge unbreakable units"


def test_no_heading_or_page_marker_inside_a_chunk(chunked):
    _, chunks, _ = chunked
    for c in chunks:
        assert "<!--" not in c["text"] and not re.search(r"(?m)^#", c["text"])


def test_a_chunk_stays_inside_its_section(chunked):
    sections, chunks, _ = chunked
    for c in chunks:
        assert c["text"] in sections[c["section"]].text
        assert c["path"] == sections[c["section"]].path


def test_no_chunk_is_oversized_or_cut_inside_a_word(chunked):
    _, chunks, _ = chunked
    assert not [c["id"] for c in chunks if c["oversized"]]
    assert not [c["id"] for c in chunks if c["hard_split"]], "a run without spaces longer than a chunk: look at it"


def test_chunk_pages_cover_the_pages_of_the_book(chunked):
    # The page markers written by app.markdown must be the ones the chunker reads.
    _, chunks, structure = chunked
    in_book = {int(n) for n in re.findall(r"<!-- page (\d+)", structure.markdown)}
    in_chunks = {p for c in chunks for p in c["pages"]}
    assert len(in_chunks & in_book) >= 0.95 * len(in_book)
    assert max(in_chunks) > 1
