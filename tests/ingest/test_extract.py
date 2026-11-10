"""PDF extraction fixes (D36): word order, broken ligatures, hair spaces."""

import pytest

from app.ingest.extract import _hair_spaces, _line_chars, _rtl_line

HAIR = "\u200a"
ZWNJ = "\u200c"


def visual_line(visual: str) -> list[tuple[str, float, float]]:
    """Characters as a PDF stores them: in visual order, left to right."""
    return [(c, 5.0 * i, 5.0 * i + 5) for i, c in enumerate(visual)]


def raw_line(chars: list[tuple[str, float, float]]) -> dict:
    return {"spans": [{"chars": [{"c": c, "bbox": (x0, 0, x1, 10)} for c, x0, x1 in chars]}]}


@pytest.mark.parametrize(
    "visual, logical",
    [
        ("مالس", "سلام"),
        ("1404 لاس", "سال 1404"),  # numbers keep left-to-right order
        ("3.5 رادقم", "مقدار 3.5"),  # decimals too
        ("kJ دحاو", "واحد kJ"),  # Latin too
    ],
)
def test_rtl_line_restores_reading_order(visual, logical):
    assert _rtl_line(visual_line(visual)) == logical


def test_zero_width_letter_is_a_swapped_ligature():
    # "لا" comes out as a zero-width "ا" followed by "ل".
    chars = [("ا", 10.0, 10.0), ("ل", 4.0, 10.0)]
    assert _line_chars(raw_line(chars)) == [("لا", 4.0, 10.0)]


def test_allah_ligature():
    # "الله" comes out as ا + ه(zero width) + ل + ل.
    chars = [("ا", 20.0, 25.0), ("ه", 15.0, 15.0), ("ل", 10.0, 15.0), ("ل", 5.0, 10.0)]
    assert [c for c, _, _ in _line_chars(raw_line(chars))] == ["ا", "لله"]


def test_letter_with_width_is_not_swapped():
    chars = [("ا", 10.0, 14.0), ("ل", 4.0, 10.0)]
    assert [c for c, _, _ in _line_chars(raw_line(chars))] == ["ا", "ل"]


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
    assert _hair_spaces(text) == expected


def _chars(items):
    """Raw chars as (c, x0, x1, y0, y1)."""
    return {"spans": [{"chars": [{"c": c, "bbox": (x0, y0, x1, y1)} for c, x0, x1, y0, y1 in items]}]}


def test_overprinted_letters_are_dropped():
    # Fake bold: the same span printed twice on the same spot.
    once = [("ج", 10.0, 15.0, 0.0, 10.0), ("ر", 5.0, 10.0, 0.0, 10.0)]
    assert [c for c, _, _ in _line_chars(_chars(once + once))] == ["ج", "ر"]


def test_honest_repeats_stay():
    # Two equal letters side by side, or stacked a few points apart, are text.
    side = [("ن", 10.0, 15.0, 0.0, 10.0), ("ن", 5.0, 10.0, 0.0, 10.0)]
    assert len(_line_chars(_chars(side))) == 2
    stacked = [("0", 10.0, 15.0, 0.0, 20.0), ("0", 10.0, 15.0, 5.0, 25.0)]
    assert len(_line_chars(_chars(stacked))) == 2


def test_rotated_line_is_left_alone():
    # In rotated text every letter can share one box.
    line = _chars([("م", 0.0, 10.0, 0.0, 50.0), ("ن", 0.0, 10.0, 0.0, 50.0), ("م", 0.0, 10.0, 0.0, 50.0)])
    line["dir"] = (0.0, -1.0)
    assert len(_line_chars(line)) == 3
