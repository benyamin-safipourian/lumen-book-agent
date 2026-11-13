"""Health checks for a new book (app/ingest/health.py) and the safe book id."""

import pymupdf
import pytest

from app.ingest import pdf
from app.ingest.book_format import BOOK_ID, book_id
from app.ingest.health import heading_problems, page_problems

GOOD = "دانش کلاس درس دما سرعت واکنش شیمیایی نتیجه گفت درباره مغز. " * 40  # words of the Persian vocabulary


def pages(text, n=5):
    return [text] * n


def test_a_normal_book_has_no_problem():
    assert page_problems(pages(GOOD)) == ([], [])


def test_a_scan_is_an_error_not_a_silent_empty_book():
    errors, _ = page_problems(pages("12", 128))
    assert len(errors) == 1 and "OCR" in errors[0]
    assert page_problems([])[0]


def test_stretched_letters_garbled_text_and_reversed_words_are_warnings():
    stretched = GOOD.replace("درس", "دتتتتترس")
    assert any("stretched" in w for w in page_problems(pages(stretched))[1])
    garbled = "قزنطغ ظظصضپ ثثخحجچ ".replace("ثث", "ثو") * 200
    assert any("known Persian words" in w for w in page_problems(pages(garbled))[1])
    backwards = " ".join(w[::-1] for w in GOOD.split())
    assert any("backwards" in w for w in page_problems(pages(backwards))[1])


def test_a_book_in_another_language_is_a_warning():
    assert page_problems(pages("This is an English page of a book. " * 40))[1] == [
        "very little Persian text: the analysis and the search are made for Persian"
    ]


def test_too_few_headings_is_a_warning():
    assert heading_problems(60, 1) and heading_problems(285, 10)
    assert heading_problems(60, 9) == [] and heading_problems(3, 2) == []


@pytest.mark.parametrize(
    "name", ["C111216.pdf", "The-Fourth-Industrial-Revolution.pdf", "پنجاه-سال-تبه-کاری-و-خیانت.pdf", "a b (2).pdf", "a-b.pdf", "a_b.pdf", "ب.pdf"]
)
def test_every_file_name_gives_an_id_the_database_accepts(name):
    assert BOOK_ID.match(book_id(name))


def test_book_ids_are_stable_and_never_collide():
    assert book_id("C111216.pdf") == "C111216" and book_id("a_b.pdf") == "a_b"  # a safe name stays
    assert book_id("a-b.pdf") == book_id("a-b.pdf") != book_id("a_b.pdf")
    assert book_id("آ.pdf") != book_id("ب.pdf")


def test_a_pdf_without_text_is_refused_before_the_layout_model(tmp_path, monkeypatch):
    try:
        pdf.pdftotext()
    except RuntimeError as error:
        pytest.skip(str(error))
    pdf._converter.cache_clear()
    monkeypatch.setattr(pdf, "_converter", lambda: pytest.fail("the slow layout model must not run on a scan"))
    scan = tmp_path / "اسکن.pdf"
    doc = pymupdf.open()
    for _ in range(5):
        doc.new_page()
    doc.save(scan)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="OCR"):
        pdf.convert(scan)
    assert not (tmp_path / "data").exists()  # nothing half written
