"""The PDF reader (app/ingest/pdf.py, D61): repairs of pdftotext's output, the Xpdf guard, and
how Docling's blocks become pages.json / book.md. Docling itself is not needed here."""

import subprocess

import pytest

from app.ingest import pdf
from app.ingest.book_format import HEADING, PAGE_MARK
from app.ingest.chunker import parse_book
from app.ingest.pdf import Block, build, frames, hair_spaces, outline, render, repair

HAIR = " "
ZWNJ = "\u200c"


# --- repairs -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"سال{HAIR}ها", f"سال{ZWNJ}ها"),
        (f"می{HAIR}شود", f"می{ZWNJ}شود"),
        (f"نمی{HAIR}شود", f"نمی{ZWNJ}شود"),
        (f"بزرگ{HAIR}ترین", f"بزرگ{ZWNJ}ترین"),
        # Elsewhere a hair space is a narrow word space.
        (f"جسمی{HAIR}و", "جسمی و"),
        (f"به{HAIR}اینترنت", "به اینترنت"),
    ],
)
def test_hair_space(text, expected):
    assert hair_spaces(text) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        # A mark written one space after its letter goes on the next letter.
        ("مثل \u064bا", "مثلا\u064b"),
        ("اندام های ح \u0651سی", "اندام های حس\u0651ی"),
        # A number glued to the next word.
        ("50آمپر و 60ولت", "50 آمپر و 60 ولت"),
        ("گفتار ۲حواس ویژه", "گفتار ۲ حواس ویژه"),
        # The lines of a block are one paragraph; bidi marks of the crop go.
        ("\u202bخط اول\u202c\nخط دوم\n", "خط اول خط دوم"),
        # Numbers and Latin stay as they are.
        ("x = 3.5 cm و 1/5", "x = 3.5 cm و 1/5"),
    ],
)
def test_repair(raw, expected):
    assert repair(raw) == expected


# --- pdftotext must be Xpdf's --------------------------------------------------------------------


def _fake_version(monkeypatch, text):
    pdf.pdftotext.cache_clear()
    monkeypatch.setenv("PDFTOTEXT", "pdftotext-under-test")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", text.encode()))


def test_poppler_pdftotext_is_refused(monkeypatch):
    _fake_version(monkeypatch, "pdftotext version 26.09.0\nCopyright 2005-2026 The Poppler Developers")
    with pytest.raises(RuntimeError, match="Poppler"):
        pdf.pdftotext()
    pdf.pdftotext.cache_clear()


def test_xpdf_pdftotext_is_accepted(monkeypatch):
    _fake_version(monkeypatch, "pdftotext version 4.00\nCopyright 1996-2017 Glyph & Cog, LLC")
    assert pdf.pdftotext() == "pdftotext-under-test"
    pdf.pdftotext.cache_clear()


def test_the_installed_pdftotext_is_xpdf():
    # The guard on the real machine: Poppler's pdftotext would break lam-alef without a sound.
    pdf.pdftotext.cache_clear()
    try:
        pdf.pdftotext()
    except RuntimeError as error:
        if "not found" in str(error):
            pytest.skip(str(error))
        raise


def test_a_pdf_with_a_persian_file_name_is_read(tmp_path):
    try:
        pdf.pdftotext()
    except RuntimeError as error:
        pytest.skip(str(error))
    import pymupdf

    path = tmp_path / "کتاب.pdf"  # کتاب.pdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Hello book")
    doc.save(path)
    assert "Hello book" in pdf.run_pdftotext(path)[0]


# --- from blocks to the book ---------------------------------------------------------------------


BODY = 14.0


def block(page, label, text, size=BODY, box=(10, 10, 100, 20)):
    return Block(page, label, box, text, size)


def sample_book():
    blocks = [
        block(1, "document_index", "فصل ۱ .......... ۱"),
        block(2, "page_header", "زیست\u200cشناسی ۲"),
        block(2, "section_header", "فصل ۲", size=24),
        block(2, "section_header", "حواس", size=28),
        block(2, "section_header", "گفتار ۱ گیرنده\u200cهای حسی", size=20),
        block(2, "text", "گیرنده\u200cها پیام را دریافت می\u200cکنند."),
        block(2, "text", "فع\u0651الیت ۵"),  # a box title Docling took for plain text
        block(2, "text", "یک فعالیت."),
        block(2, "page_footer", "۲۰"),
        block(3, "section_header", "بیشتر بدانید", size=16),
        block(3, "text", "متن جعبه."),
    ]
    return build(blocks, 3, BODY)


def test_blocks_become_headings_paragraphs_and_page_markers():
    book = sample_book()
    md = render(book)
    assert [h["text"] for h in outline(book)] == ["فصل ۲ حواس", "گفتار ۱ گیرنده\u200cهای حسی", "فع\u0651الیت ۵", "بیشتر بدانید"]
    # chapter (label), section (label), box, box -> levels 1, 2, 4, 4 -> ranked 1, 2, 3, 3.
    assert [h["level"] for h in outline(book)] == [1, 2, 3, 3]
    assert "زیست\u200cشناسی ۲" not in md and "<!-- page 1" not in md  # running header and contents page left out
    assert "<!-- page 2 | printed ۲۰ -->" in md
    sections = parse_book(md)
    assert any(s.path == ["فصل ۲ حواس", "گفتار ۱ گیرنده\u200cهای حسی"] and "دریافت" in s.text for s in sections)


def test_pages_json_keeps_all_the_text_of_a_page():
    book = sample_book()
    assert book["toc_pages"] == [1]
    assert "فصل ۱" in book["pages"][0]["text"]  # the contents page (review scripts read it)
    assert "زیست\u200cشناسی ۲" in book["pages"][1]["text"]


def test_book_md_lines_are_what_the_chunker_reads():
    md = render(sample_book())
    for line in filter(None, md.split("\n")):
        assert PAGE_MARK.match(line) or HEADING.match(line) or not line.startswith(("#", "<!--"))


def test_a_table_with_cell_blocks_is_read_once():
    table = block(1, "table", "واژه معنی", box=(0, 0, 300, 300))
    cells = [block(1, "text", "واژه", box=(10, 10, 100, 20)), block(1, "text", "معنی", box=(150, 10, 250, 20))]
    lone = block(1, "table", "جدول تنها", box=(0, 400, 300, 500))
    assert build([table, *cells, lone], 1)["pages"][0]["text"] == "واژه\n\nمعنی\n\nجدول تنها"


@pytest.mark.parametrize("order", ["label first", "title first"])
def test_a_chapter_label_and_its_title_become_one_heading(order):
    label = block(1, "section_header", "فصل 1 \u0652", size=20)  # with a stray sukun, as in the chemistry book
    title = block(1, "section_header", "قدر هدایای زمینی را بدانیم", size=24)
    pair = [label, title] if order == "label first" else [title, label]
    book = build([*pair, block(1, "text", "متن.")], 1, BODY)
    assert outline(book) == [{"page": 1, "level": 1, "text": "فصل 1 قدر هدایای زمینی را بدانیم"}]


def test_a_picture_framing_text_is_not_read_twice_but_a_figure_label_is():
    frame = block(1, "picture", "متن", box=(0, 0, 200, 200))
    inside = block(1, "text", "متن", box=(10, 10, 100, 50))
    figure = block(1, "picture", "عدسی", box=(300, 300, 400, 400))
    assert frames([frame, inside, figure]) == {0}
    book = build([frame, inside, figure], 1)
    assert book["pages"][0]["text"] == "متن\n\nعدسی"


def test_heading_levels_come_from_the_font_size_against_the_body_text():
    headings = [
        # Chapter titles: the largest title size that comes up three times or more.
        *[block(p, "section_header", f"عنوان فصل {p}", size=26) for p in (1, 2, 3)],
        block(1, "section_header", "1ـ 1 بار الکتریکی", size=16),  # section by its number
        block(1, "section_header", "برهم\u200cکنش", size=20),  # section by its size (20 / 14 >= 1.35)
        block(1, "section_header", "زیر بخش", size=15),  # subsection
        block(1, "section_header", "توضیح", size=9),  # a chart label: too small to be a heading
        block(1, "section_header", "پرسش 1ـ 1", size=15),  # a box
    ]
    book = build(headings, 3, BODY)
    # Page 1: chapter, section (number), section (size), subsection, box; then the chapters of pages 2, 3.
    assert [h["level"] for h in outline(book)] == [1, 2, 2, 3, 4, 1, 1]
    assert not any("توضیح" in h["text"] for h in outline(book))
    assert "توضیح" in render(book)  # the chart label is kept as text


def test_heading_rules_found_on_the_physics_book():
    blocks = [
        # A decorated chapter title that Docling took for a picture.
        block(1, "picture", "الکتریسیتۀ ساکن", size=24, box=(0, 0, 50, 50)),
        # A numbered section set smaller than the body text.
        block(2, "section_header", "1 ـ 1 بار الکتریکی", size=11),
        block(2, "section_header", "پاسخ:", size=14),  # a lead-in, not a heading
        block(2, "section_header", "→ → E = F q0 )3 ــ1(", size=14),  # a formula
        block(2, "text", "++ +", size=0),  # the signs of a figure
        block(2, "text", "متن بخش.", size=14),
        # A column title inside a table is not a heading of the book.
        block(3, "table", "نام عنصر مقدار", box=(0, 0, 300, 300)),
        block(3, "section_header", "نام عنصر", size=14, box=(10, 10, 100, 20)),
    ]
    book = build(blocks, 3, BODY)
    assert [(h["page"], h["level"]) for h in outline(book)] == [(1, 1), (2, 2)]
    md = render(book)
    assert "++" not in md
    assert "پاسخ:" in md and "نام عنصر" in md  # kept, as text


# --- the layout cache (D65) ----------------------------------------------------------------------


def _fake_pdf(path, text):
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    return path


def test_the_layout_cache_is_used_when_the_pdf_docling_and_options_are_the_same(tmp_path, monkeypatch):
    book = _fake_pdf(tmp_path / "b.pdf", "one")
    cache = tmp_path / "layout.json"
    runs = []
    monkeypatch.setattr(pdf, "layout", lambda p: runs.append(p) or ([Block(1, "text", (1.0, 2.0, 3.0, 4.0))], 1))
    first = pdf.cached_layout(book, cache)
    second = pdf.cached_layout(book, cache)
    assert len(runs) == 1  # the second time Docling did not run
    assert first == second == ([Block(1, "text", (1.0, 2.0, 3.0, 4.0))], 1)
    pdf.cached_layout(book, cache, use_cache=False)
    assert len(runs) == 2  # --no-cache


@pytest.mark.parametrize("change", ["pdf", "docling", "options"])
def test_a_stale_layout_cache_runs_docling_again(tmp_path, monkeypatch, change):
    book = _fake_pdf(tmp_path / "b.pdf", "one")
    cache = tmp_path / "layout.json"
    runs = []
    monkeypatch.setattr(pdf, "layout", lambda p: runs.append(p) or ([], 1))
    pdf.cached_layout(book, cache)
    if change == "pdf":
        _fake_pdf(book, "another book under the same name")
    elif change == "docling":
        monkeypatch.setattr(pdf, "version", lambda name: "999.0")
    else:
        monkeypatch.setattr(pdf, "DOCLING_OPTIONS", {"do_ocr": True, "do_table_structure": False})
    pdf.cached_layout(book, cache)
    assert len(runs) == 2


def test_a_broken_layout_cache_is_not_trusted(tmp_path):
    cache = tmp_path / "layout.json"
    cache.write_text("{not json", encoding="utf-8")
    assert pdf.load_layout(cache, {"any": "key"}) is None
    assert pdf.load_layout(tmp_path / "missing.json", {"any": "key"}) is None


def test_front_matter_and_references_are_left_out_of_book_md_but_not_the_glossary():
    blocks = [
        block(1, "text", "\u0648\u0632\u0627\u0631\u062a\u0020\u0622\u0645\u0648\u0632\u0634\u0020\u0648\u0020\u067e\u0631\u0648\u0631\u0634"),
        block(2, "section_header", "\u0645\u0642\u062f\u0645\u0647", size=16),
        block(2, "text", "\u0633\u062e\u0646\u06cc\u0020\u0628\u0627\u0020\u062f\u0628\u06cc\u0631\u0627\u0646\u002e"),
        block(3, "section_header", "\u0641\u0635\u0644\u0020\u06f1\u0020\u062d\u0648\u0627\u0633", size=28),
        block(3, "text", "\u0645\u062a\u0646\u0020\u062f\u0631\u0633\u002e"),
        block(3, "section_header", "\u0645\u0646\u0627\u0628\u0639\u0020\u0627\u0646\u0631\u0698\u06cc", size=20),  # a lesson, not the references
        block(3, "text", "\u062e\u0648\u0631\u0634\u06cc\u062f\u0020\u0648\u0020\u0628\u0627\u062f\u002e"),
        block(4, "section_header", "\u0648\u0627\u0698\u0647\u0020\u0646\u0627\u0645\u0647", size=20),
        block(4, "text", "\u0633\u06cc\u0646\u0627\u067e\u0633\u003a\u0020\u0647\u0645\u0627\u06cc\u0647"),
        block(5, "section_header", "\u0641\u0647\u0631\u0633\u062a\u0020\u0645\u0646\u0627\u0628\u0639", size=20),
        block(5, "text", "Raven P., Biology."),
    ]
    book = build(blocks, 5, BODY)
    md = render(book)
    for kept in ("\u0641\u0635\u0644\u0020\u06f1\u0020\u062d\u0648\u0627\u0633", "\u062e\u0648\u0631\u0634\u06cc\u062f\u0020\u0648\u0020\u0628\u0627\u062f\u002e", "\u0633\u06cc\u0646\u0627\u067e\u0633\u003a\u0020\u0647\u0645\u0627\u06cc\u0647"):
        assert kept in md
    for gone in ("\u0648\u0632\u0627\u0631\u062a\u0020\u0622\u0645\u0648\u0632\u0634", "\u0633\u062e\u0646\u06cc\u0020\u0628\u0627\u0020\u062f\u0628\u06cc\u0631\u0627\u0646", "Raven"):
        assert gone not in md
    assert "<!-- page 1" not in md and "<!-- page 5" not in md
    assert pdf.left_out(book) == {"front": [1, 2], "references": [5]}
    assert "Raven" in book["pages"][4]["text"]  # pages.json keeps all the text
