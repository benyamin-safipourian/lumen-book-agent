"""Layer 2, search tokens (D42, D44).

The main promise: the way a student types a word gives the same tokens as
the way the book writes it.
"""

import pytest

from app.analysis.pipeline import query_tokens

ZWNJ = "\u200c"

# (book form, student form): must give the same tokens.
SAME = [
    # Half-space typed as a space, left out, or written correctly.
    (f"می{ZWNJ}کنند", "می کنند"),
    (f"می{ZWNJ}کنند", "میکنند"),
    (f"نمی{ZWNJ}شود", "نمیشود"),
    (f"زیست{ZWNJ}شناسی", "زیست شناسی"),
    (f"گویچه{ZWNJ}های", "گویچههای"),
    (f"گویچه{ZWNJ}های", "گویچه های"),
    (f"اتم{ZWNJ}ها", "اتمها"),
    (f"بزرگ{ZWNJ}ترین", "بزرگ ترین"),
    # Arabic keyboard, missing "آ" hat, hamza spellings.
    ("یک", "يك"),
    ("آب", "اب"),
    ("پایین", "پائین"),
    ("مساله", "مسأله"),
    ("اجزا", "اجزاء"),
    ("خانۀ", "خانه"),
    ("اندازه\u0654", "اندازه"),
    # Diacritics.
    ("مکعب", "م\u064fک\u064eع\u064e\u0651ب"),
    # Digits and Latin case.
    ("۱۲", "12"),
    ("kJ", "KJ"),
    # Other forms of the same word (the stemmer).
    ("جانوران", "جانور"),
    ("دانشمندان", "دانشمند"),
    ("الکتریکی", "الکتریک"),
    ("دمای", "دما"),
    ("تغییرات", "تغییر"),
    (f"یاخته{ZWNJ}هایی", "یاخته"),
    (f"چربی{ZWNJ}ها", "چربی"),
    (f"آب{ZWNJ}ها", "آب"),
    (f"خانه{ZWNJ}اش", "خانه"),
]


def _known_gap(book: str, student: str, reason: str):
    return pytest.param(book, student, marks=pytest.mark.xfail(reason=reason, strict=True))


# Known gaps, kept here so a fix shows up as XPASS. Dense search (phase 3)
# is expected to cover them.
KNOWN_GAPS = [
    # "بزرگتر" is itself in shekar's vocabulary, and stripping a glued "تر"
    # from every known word would also cut "بستر" to "بس".
    _known_gap(f"بزرگ{ZWNJ}تر", "بزرگتر", "glued تر on a word shekar knows"),
    # "گیاهان" is in shekar's vocabulary, so its stemmer keeps it whole.
    _known_gap("گیاهان", "گیاه", "plural that is in shekar's vocabulary"),
    _known_gap("معادلات", "معادله", "Arabic plural of a word ending in ه"),
    _known_gap("شیمیایی", "شیمی", "adjective suffix ایی"),
    # "ئ" -> "ی" and "أ" -> "ا" give two different spellings.
    _known_gap("مسئله", "مساله", "hamza seat ئ vs أ"),
]


@pytest.mark.parametrize("book, student", SAME + KNOWN_GAPS)
def test_same_tokens(book, student):
    assert query_tokens(book) == query_tokens(student)


# Words that must survive whole. The bare "م/ت/ش" possessive rule of shekar
# used to cut all of these ("حالت" -> "حال", "انجام" -> "انجا").
@pytest.mark.parametrize("word", ["حالت", "کاهش", "دانش", "انجام", "مقاومت", "سرعت", "واکنش", "تنها"])
def test_word_kept_whole(word):
    assert query_tokens(word) == [word]


def test_question():
    assert query_tokens("چرا در دمای بالا سرعت واکنش بیشتر است?") == [
        "چرا", "دما", "بالا", "سرعت", "واکنش", "بیشتر",
    ]


def test_short_stopword_list():
    # Only the meaningless words go; "بیشتر"، "کم"، "زیر"، "بدون" stay.
    assert query_tokens("و در از به که را") == []
    assert query_tokens("بیشتر کم زیر بدون") == ["بیشتر", "کم", "زیر", "بدون"]


@pytest.mark.parametrize("text, tokens", [("3.5", ["3.5"]), ("۱/۵", ["1/5"]), ("Fe2+", ["fe2"])])
def test_numbers_stay_whole(text, tokens):
    assert query_tokens(text) == tokens
