"""Headings and book.md (app/ingest/markdown.py): rules checked on made-up lines.

The rules compare sizes with the body size of the same book, so every test
works with a body of 14 and would give the same result with a body of 12 and
all sizes scaled.
"""

import pytest

from app.ingest.markdown import build_book, heading_level, is_toc_page, render

BODY = 14.0
CHAPTER_MIN = 24.0


def line(text, size=BODY, bold=False, y=100.0, rel_y=0.5, block=0):
    return {"text": text, "size": size, "bold": bold, "bbox": (50.0, y, 400.0, y + size), "block": block, "rel_y": rel_y}


@pytest.mark.parametrize(
    "kwargs, level",
    [
        (dict(text="حواس", size=28, bold=True), 1),
        (dict(text="فصل ۲", size=24, bold=True), 1),
        (dict(text="گفتار ۱ گیرنده\u200cهای حسی", size=20, bold=True), 2),
        (dict(text="درس", size=21, bold=True), 2),
        (dict(text="1-2 قانون کولن", size=11, bold=True), 2),  # numbered sections set smaller than the body
        (dict(text="کار گیرنده\u200cهای حسی", size=14, bold=True), 3),
        (dict(text="فع\u0651الیت 1", size=16, bold=True), 4),
        (dict(text="کار در کلاس", size=13, bold=True), 4),  # a box title, smaller than the body
        (dict(text="آیا می\u200cدانید", size=15, bold=True), 4),
        (dict(text="پیوند با صنعت", size=15, bold=True), 4),
    ],
)
def test_heading_levels(kwargs, level):
    assert heading_level(line(**kwargs), BODY, CHAPTER_MIN) == level


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(text="گیرنده\u200cها سازش پیدا می\u200cکنند"),  # not bold
        dict(text="پاسخ:", bold=True),  # a label, not a title
        dict(text="این یک جمله کامل است که با نقطه تمام می\u200cشود.", bold=True),
        dict(text="یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده", bold=True),  # a whole bold paragraph
        dict(text="+", bold=True),
        dict(text="c__", bold=True),
        dict(text="978-964-05-2787-0 :ISBN", bold=True),
        dict(text="شکل 1 گیرنده فشار", size=12, bold=True),  # a caption, smaller than the body
        dict(text="فصل اول : جبر و معادله", size=10, bold=True),  # a running header is small
    ],
)
def test_not_a_heading(kwargs):
    assert heading_level(line(**kwargs), BODY, CHAPTER_MIN) is None


def md(pages):
    return render(build_book(pages))


def test_book_md_levels_headings_and_page_marker():
    page = [
        line("فصل ۲", size=24, bold=True, y=60, block=1),
        line("حواس", size=28, bold=True, y=90, block=2),
        line("گفتار ۱ گیرنده\u200cهای حسی", size=20, bold=True, y=150, block=3),
        line("متن اول.", y=200, block=4),
        line("کار گیرنده\u200cها", bold=True, y=250, block=5),
        line("متن دوم.", y=280, block=6),
    ]
    # Six pages whose printed number is the PDF page + 19 (page 1 is printed "20").
    pages = [page + [line(str(n + 19), rel_y=0.95, y=800, block=7)] for n in range(1, 7)]
    text = md(pages)
    assert "<!-- page 1 | printed 20 -->" in text
    assert "# فصل ۲ حواس" in text  # the two lines of the chapter title become one heading
    assert "## گفتار ۱ گیرنده\u200cهای حسی" in text
    assert "### کار گیرنده\u200cها" in text
    assert "\n20\n" not in text  # the page number is not text


def test_heading_listed_late_is_put_before_its_text():
    # The title of a box comes last in the PDF but sits above its text.
    page = [
        line("متن بالا.", y=100, block=0),
        line("متن داخل جعبه.", y=300, block=1),
        line("کاردرکلاس", size=13, bold=True, y=250, block=2),
    ]
    text = md([page])
    assert text.index("متن بالا") < text.index("کاردرکلاس") < text.index("متن داخل جعبه")


def test_running_header_and_page_number_are_dropped():
    pages = [
        [line(f"فصل اول: جبر و معادله{n}", size=10, bold=True, rel_y=0.05, y=40), line("متن.", y=200, block=1)]
        for n in (3, 5, 7, 9)
    ]
    text = md(pages)
    assert "جبر و معادله" not in text
    assert text.count("متن.") == 4


def test_box_title_repeated_at_page_top_is_kept():
    pages = [[line("آیا می\u200cدانید", size=15, bold=True, rel_y=0.05, y=40), line("متن.", y=200, block=1)] for _ in range(5)]
    assert md(pages).count("آیا می\u200cدانید") == 5


@pytest.mark.parametrize(
    "title, expected",
    [
        ("معادلات درجه دوم2", "معادلات درجه دوم"),
        ("معادلات گویا و گنگ3", "معادلات گویا و گنگ"),  # ends in گ
        ("رفتار اتم پ1", "رفتار اتم پ"),
        ("حالت (حد چپ و راست)2", "حالت (حد چپ و راست)"),  # after a bracket
        ("فعالیت 3", "فعالیت 3"),  # a digit after a space is part of the title
        ("گفتار 1", "گفتار 1"),
    ],
)
def test_digit_glued_to_a_title(title, expected):
    page = [line(title, size=22, bold=True, y=60), line("متن.", y=200, block=1)]
    headings = [row for row in md([page, page, page]).split("\n") if row.startswith("#")]
    assert headings
    assert headings[0].lstrip("# ") == expected


def numbered(number, printed, y_text=200, **kw):
    """A page with its printed number in the bottom margin."""
    return [line("متن.", y=y_text, block=1), line(str(printed), rel_y=0.95, y=800, block=2)]


def test_page_number_follows_the_books_offset():
    # Printed number = PDF page + 19 on every page; page 3 also has a lone "7"
    # low on the page, which is an axis label and not the page number.
    pages = [numbered(n, n + 19) for n in range(1, 11)]
    pages[2].append(line("7", rel_y=0.93, y=790, block=3))
    text = md(pages)
    assert "<!-- page 3 | printed 22 -->" in text
    assert "<!-- page 9 | printed 28 -->" in text
    assert "\n7\n" in text  # the axis label stays in the text of page 3
    assert "\n22\n" not in text  # the page number itself is not text


def test_without_page_numbers_no_digit_is_removed():
    pages = [[line("متن.", y=200), line("12", rel_y=0.95, y=800, block=1)] for _ in range(3)]
    assert md(pages).count("\n12") == 3


def test_headings_with_text_between_are_not_merged():
    page = [
        line("کار اول", bold=True, y=100, block=0),
        line("یک خط متن بین دو تیتر", y=125, block=1),
        line("کار دوم", bold=True, y=150, block=2),
    ]
    text = md([page])
    headings = [row for row in text.split("\n") if row.startswith("#")]
    assert [h.lstrip("# ") for h in headings] == ["کار اول", "کار دوم"]


def test_heading_is_not_pulled_up_by_a_stray_line():
    # A caption lower on the page is listed first in the PDF; the title must
    # still come after the lines that are above it.
    page = [
        line("برچسب پایین صفحه", y=700, block=0),
        line("متن بالا.", y=100, block=1),
        line("متن بالاتر.", y=125, block=2),
        line("کاردرکلاس", size=13, bold=True, y=250, block=3),
        line("متن داخل جعبه.", y=300, block=4),
    ]
    text = md([page])
    assert text.index("متن بالا.") < text.index("کاردرکلاس") < text.index("متن داخل جعبه")


def test_pdf_without_plain_text():
    with pytest.raises(ValueError, match="no plain text"):
        build_book([[line("فقط تیتر", bold=True)]])


def test_table_of_contents_page_is_dropped():
    toc = [line(f"فصل {n} - عنوان", y=50 + 20 * n, block=n) for n in range(1, 6)]
    assert is_toc_page(toc, 5)
    assert not is_toc_page(toc, 40)  # contents are only looked for in the first pages
    dots = [line("عنوان " + "." * 30 + " 12", y=50 + 20 * n, block=n) for n in range(5)]
    assert is_toc_page(dots, 5)
    assert "فصل" not in md([toc, [line("متن.")]])
