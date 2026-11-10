"""Layer 1, clean (D39-D43): a fixed table of input -> expected output.

Each row is one rule or one bug we must never bring back.
"""

import pytest

from app.analysis.pipeline import clean

ZWNJ = "\u200c"

CASES = [
    # NFC: the ohm sign and the Greek omega are one letter.
    ("\u2126", "\u03a9"),
    # Tatweel between numbers is a dash; before shekar can delete it.
    ("شکل ۱ــ۸", "شکل ۱-۸"),
    ("مثال 1ـ 4", "مثال 1-4"),
    ("ــ در شکل", "ــ در شکل"),  # a tatweel used as a dash stays
    # Arabic presentation forms.
    ("ﻛﺘﺎﺏ", "کتاب"),
    ("ﻻ", "لا"),
    # Invisible characters.
    ("دانش\u200bآموزان", f"دانش{ZWNJ}آموزان"),  # zero width space = half-space
    ("a\x08b", "ab"),
    ("متن\tدوم", "متن دوم"),
    # MathType symbols (D41).
    ("\uf0a1", "ℝ"),
    ("1/50\uf0cd 10", "1/50× 10"),
    ("\uf06c ردپای کربن", "• ردپای کربن"),  # F06C before Persian = bullet
    ("F = I\uf06cB", "F = IℓB"),  # F06C elsewhere = script l
    ("\uf03dیکی از آهنرباها", "• یکی از آهنرباها"),
    ("\uf075\uf072\nE", "→\nE"),  # vector arrow: two pieces, one arrow
    ("\uf0bb\nPA", "⌒\nPA"),  # arc stays above its letters
    ("\uf8f1\uf8f2\uf8f3", "{"),  # tall brace: only the top piece
    ("90\uf06f", "90°"),
    # Arabic letters to Persian.
    ("واكنش يك", "واکنش یک"),
    # Verb spacing: only "می ..." and "... اند", checked against a verb list.
    ("می کنیم", f"می{ZWNJ}کنیم"),
    ("شده اند", f"شده{ZWNJ}اند"),
    # One form for heh with hamza.
    ("اندازه\u0654", "اندازۀ"),
    (f"خانه{ZWNJ}ی من", "خانۀ من"),
    # Punctuation, Persian context only.
    ("دوم :", "دوم:"),
    ("است.سپس", "است. سپس"),
    ("چرا?", "چرا؟"),
    ("چرا ?", "چرا؟"),
    ("سیب,موز", "سیب، موز"),
    ("برابر ...", "برابر ..."),  # fill-in blank keeps its space
    # Tatweel between letters.
    ("بـــزرگ", "بزرگ"),
    # Leftover spaces.
    ("الف  ب", "الف ب"),
    (f"ماهیچه{ZWNJ}{ZWNJ}ها", f"ماهیچه{ZWNJ}ها"),
    # A whole sentence.
    (
        "در دمای بالا ، سرعت واكنش\u200cهای شيميايی بیشتر است ?",
        "در دمای بالا، سرعت واکنش\u200cهای شیمیایی بیشتر است؟",
    ),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_clean(text, expected):
    assert clean(text) == expected


# shekar bugs (D40, D43). These inputs must come out exactly as they went in.
UNCHANGED = [
    "3.5",
    "10:30",
    "x²",
    "III",
    "f(x,y)",
    "1,000",
    "https://example.com/a,b?c=1",
    "C(s,گرافیت)",  # comma inside a chemical formula
    "یکی از",  # shekar word spacing: "یکی\u200cاز"
    "انتهای",  # shekar word spacing: "انت\u200cهای"
    "مواد غذایی",  # shekar word spacing: "موادغذایی"
    "بر سیم",  # shekar verb spacing: "برسیم"
    "میوزین",  # shekar verb spacing: "می\u200cوزین"
    "در این",  # shekar verb spacing: "دراین"
    "در گذشته",  # shekar verb spacing: "درگذشته" (= died)
    f"به{ZWNJ}یاد",  # shekar ya: "بۀاد"
]


@pytest.mark.parametrize("text", UNCHANGED)
def test_not_changed(text):
    assert clean(text) == text
