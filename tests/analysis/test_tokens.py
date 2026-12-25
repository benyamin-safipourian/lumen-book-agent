"""Layer 2, search tokens (D42, D44).

The main promise: the way a student types a word gives the same tokens as
the way the book writes it.
"""

import pytest

from app.analysis.pipeline import lexical_tokens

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
    assert lexical_tokens(book) == lexical_tokens(student)


# Words that must survive whole. The bare "م/ت/ش" possessive rule of shekar
# used to cut all of these ("حالت" -> "حال", "انجام" -> "انجا").
@pytest.mark.parametrize("word", ["حالت", "کاهش", "دانش", "انجام", "مقاومت", "سرعت", "واکنش", "تنها"])
def test_word_kept_whole(word):
    assert lexical_tokens(word) == [word]


def test_question():
    assert lexical_tokens("چرا در دمای بالا سرعت واکنش بیشتر است?") == [
        "چرا", "دما", "بالا", "سرعت", "واکنش", "بیشتر",
    ]


def test_short_stopword_list():
    # Only the meaningless words go; "بیشتر"، "کم"، "زیر"، "بدون" stay.
    assert lexical_tokens("و در از به که را") == []
    assert lexical_tokens("بیشتر کم زیر بدون") == ["بیشتر", "کم", "زیر", "بدون"]


@pytest.mark.parametrize("text, tokens", [("3.5", ["3.5"]), ("۱/۵", ["1/5"]), ("Fe2+", ["fe2"])])
def test_numbers_stay_whole(text, tokens):
    assert lexical_tokens(text) == tokens


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("50\u0622\u0645\u067e\u0631", ["50", "\u0627\u0645\u067e\u0631"]),  # 50آمپر
        ("\u0627\u062a\u06451", ["\u0627\u062a\u0645", "1"]),  # اتم1 (a footnote mark)
        ("CO2 H2O", ["co2", "h2o"]),  # Latin keeps its digits
        ("3.5", ["3.5"]),
    ],
)
def test_a_number_glued_to_a_persian_word_is_two_tokens(text, tokens):
    assert lexical_tokens(text) == tokens


QUESTIONS_AND_BOOK_TEXT = [
    "\u0633\u0627\u0632\u0634 \u06af\u06cc\u0631\u0646\u062f\u0647\u200c\u0647\u0627 \u0686\u0647 \u0641\u0627\u06cc\u062f\u0647\u200c\u0627\u06cc \u062f\u0627\u0631\u062f?",
    "\u0645\u0627\u0647\u06cc \u062a\u0648\u0631\u067e\u062f\u0648 50\u0622\u0645\u067e\u0631 \u0648 60 \u0648\u0644\u062a",
    "\u0643\u062a\u0627\u0628 \u0647\u0627\u064a \u0632\u06cc\u0633\u062a \u0634\u0646\u0627\u0633\u06cc",  # Arabic letters, spaces for half-spaces
    "\u0645\u062b\u0644\u0627\u064b \u062d\u0633\u0651\u06cc \u0648 \u06a9\u0631\u06c0 \u0686\u0634\u0645",
]


@pytest.mark.parametrize("text", QUESTIONS_AND_BOOK_TEXT)
def test_book_text_and_a_question_go_through_one_pipeline(text):
    # The index gets the stored (already clean) book text, the search gets what the student typed:
    # both must give the same tokens (D62).
    from app.analysis.pipeline import clean
    from app.search.sqlite_bm25 import index_tokens

    assert index_tokens([], clean(text)).split() == lexical_tokens(text)


@pytest.mark.parametrize(
    "latex, typed",
    [
        (r"$CO_{2}(g)+H_{2}O$", "CO2(g) + H2O"),
        (r"$R_{eq}=\frac{R_{1}R_{2}}{R_{1}+R_{2}}=99/0k\Omega$", "Req = R1R2 / R1 + R2 = 99/0 k"),
        (r"$P_{\text{مصرفی}}=RI^{2}$ توان", "Pمصرفی = RI2 توان"),
        ("قیمت 5$ و 3$ است", "قیمت 5 و 3 است"),  # dollars, not a formula
    ],
)
def test_a_formula_gives_the_tokens_of_its_letters_and_no_latex_words(latex, typed):
    assert lexical_tokens(latex) == lexical_tokens(typed)
