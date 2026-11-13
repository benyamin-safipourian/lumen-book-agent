"""Whole-book checks on the sample PDFs in SAMPLE/.

The text checks read each PDF with pdftotext (seconds). The structure, chunk and search checks
read the files that app.ingest.pdf wrote to data/books/ (Docling takes minutes a book, too slow
for a test run): they are skipped until `uv run python scripts/setup.py` has built the books with
the current ANALYSIS_VERSION. Skipped entirely when SAMPLE/ has no PDFs.
"""

import json
import random
import re
from collections import namedtuple
from pathlib import Path

import pytest

from app.analysis.pipeline import ANALYSIS_VERSION, clean
from app.analysis.tokens import VOCAB
from app.ingest import pdf
from app.ingest.book_format import book_id
from app.ingest.chunker import TOKENIZER_FILE, Chunker, Config, chunks_file, parse_book, token_counter
from app.search.sqlite_bm25 import SqliteBM25

PDFS = sorted(Path("SAMPLE").glob("*.pdf"))
NUMBER = re.compile(r"[0-9۰-۹٠-٩]+(?:[./:,][0-9۰-۹٠-٩]+)*")
LATIN = re.compile(r"[A-Za-z]+")
PRIVATE_USE = re.compile("[\ue000-\uf8ff]")
WORD = re.compile(r"[ء-يپچژکگی]{2,}")
LAM_ALEF_BROKEN, LAM_ALEF = "ال", "لا"

pytestmark = pytest.mark.skipif(not PDFS, reason="no sample PDFs in SAMPLE/")


@pytest.fixture(scope="module", params=PDFS, ids=[p.stem for p in PDFS])
def book(request):
    try:
        raw = [pdf.repair(page) for page in pdf.run_pdftotext(request.param)]
    except RuntimeError as error:  # no Xpdf pdftotext on this machine
        pytest.skip(str(error))
    return raw, [clean(page) for page in raw]


def test_numbers_and_latin_unchanged(book):
    raw, cleaned = book
    for n, (before, after) in enumerate(zip(raw, cleaned), start=1):
        # MathType spacing glyphs (private use) can sit between the digits of one number: "1\uf8e797\uf8e700".
        before = re.sub(r"(?<=\d)[\ue000-\uf8ff]+(?=\d)", "", before)
        assert NUMBER.findall(before) == NUMBER.findall(after), f"page {n}"
        assert LATIN.findall(before) == LATIN.findall(after), f"page {n}"


def test_no_unknown_mathtype_symbols(book):
    _, cleaned = book
    left = {f"U+{ord(c):04X}" for page in cleaned for c in PRIVATE_USE.findall(page)}
    assert not left, f"add these to filters.PUA_MAP (D41): {sorted(left)}"


def test_no_arabic_letter_forms(book):
    _, cleaned = book
    assert not any(re.search("[كيى]", page) for page in cleaned)


def test_lam_alef_is_not_broken(book):
    # Poppler's pdftotext writes "مثال\u064b" for "مثلا\u064b"; Xpdf's does not (D61).
    _, cleaned = book
    words = [w for page in cleaned for w in WORD.findall(page)]
    broken = [w for w in words if w not in VOCAB and LAM_ALEF_BROKEN in w and w.replace(LAM_ALEF_BROKEN, LAM_ALEF) in VOCAB]
    assert len(broken) <= 0.001 * len(words), broken[:10]


# --- the files written by app.ingest.pdf ---------------------------------------------------------


Built = namedtuple("Built", "stem pages structure markdown raw")


@pytest.fixture(scope="module", params=PDFS, ids=[p.stem for p in PDFS])
def built(request):
    folder = pdf.BOOKS / book_id(request.param)
    try:
        pages = json.loads((folder / "pages.json").read_text(encoding="utf-8"))
        structure = json.loads((folder / "structure.json").read_text(encoding="utf-8"))
        markdown = (folder / "book.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        pytest.skip(f"{folder} is not built: uv run python scripts/setup.py")
    if pages.get("analysis_version") != ANALYSIS_VERSION or "reader" not in pages:
        pytest.skip(f"{folder} was built by older code: uv run python scripts/setup.py")
    try:
        raw = pdf.run_pdftotext(request.param)
    except RuntimeError as error:
        pytest.skip(str(error))
    return Built(request.param.stem, pages, structure, markdown, raw)


def test_book_has_chapters_and_sections(built):
    levels = [h["level"] for h in built.structure["outline"]]
    assert levels.count(1) >= 3, "a book has at least three chapters"
    assert any(level >= 2 for level in levels)


def test_no_empty_heading(built):
    for h in built.structure["outline"]:
        assert h["text"].strip(), f"empty heading on page {h['page']}"


def test_book_md_keeps_the_text(built):
    # Only the contents pages, running headers and page numbers are left out, so nearly every
    # word of the pages is still in book.md.
    before = sum(len(WORD.findall(clean(pdf.repair(page)))) for page in built.raw)
    after = len(WORD.findall(built.markdown))
    assert 0.9 <= after / before <= 1.02, f"{after} words of {before}"


# --- chunks (app/ingest/chunker.py) -------------------------------------------------------------


MAX_TOKENS = Config().max_tokens


@pytest.fixture(scope="module")
def chunker():
    if not TOKENIZER_FILE.exists():
        pytest.skip(f"{TOKENIZER_FILE} is not downloaded")
    return Chunker(token_counter())


@pytest.fixture(scope="module")
def chunked(built, chunker):
    return parse_book(built.markdown), chunker.chunk_book(built.markdown, built.stem), built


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
    # The page markers written by app.ingest.pdf must be the ones the chunker reads.
    _, chunks, built = chunked
    in_book = {int(n) for n in re.findall(r"<!-- page (\d+)", built.markdown)}
    in_chunks = {p for c in chunks for p in c["pages"]}
    assert len(in_chunks & in_book) >= 0.9 * len(in_book)
    assert max(in_chunks) > 1


# --- search (app/search) ------------------------------------------------------------------------


TOP = 6


@pytest.fixture(scope="module")
def indexed(chunked, tmp_path_factory):
    _, chunks, built = chunked
    root = tmp_path_factory.mktemp(built.stem)
    book_dir = root / "books" / built.stem
    book_dir.mkdir(parents=True)
    (book_dir / "book.md").write_text(built.markdown, encoding="utf-8")
    (book_dir / "chunks.json").write_text(json.dumps(chunks_file(built.markdown, chunks)), encoding="utf-8")
    engine = SqliteBM25(root / "lumen.db")
    engine.load_book(book_dir)
    return engine, chunks, built.stem


def _question(core: str, typing: str) -> str:
    """Five long words of the chunk, as a student might type them."""
    longest = sorted({w.strip(".،؛:؟!()«»") for w in core.split()}, key=len, reverse=True)
    question = " ".join(longest[:5])
    if typing == "student":
        question = question.replace("\u200c", " ").replace("ی", "ي").replace("ک", "ك")
    return question


@pytest.mark.parametrize("typing", ["as in the book", "student"])
def test_a_chunk_is_found_by_its_own_words(indexed, typing):
    engine, chunks, stem = indexed
    pool = [c for c in chunks if c["core_tokens"] >= 60]
    if not pool:
        pytest.skip("this book has no chunk of 60 tokens")
    sample = random.Random(1).sample(pool, min(40, len(pool)))
    found = sum(c["id"] in {h.chunk_id for h in engine.search(stem, _question(c["core"], typing), TOP)} for c in sample)
    assert found >= 0.9 * len(sample), f"{found} of {len(sample)}"


# --- health checks (app/ingest/health.py) -------------------------------------------------------


def test_the_calibrated_textbooks_raise_no_warning(built):
    # The thresholds were set with these books; a warning here would be a false alarm.
    from app.ingest.health import heading_problems, page_problems

    assert page_problems([p["text"] for p in built.pages["pages"]]) == ([], [])
    assert heading_problems(len(built.pages["pages"]), len(built.structure["outline"])) == []
