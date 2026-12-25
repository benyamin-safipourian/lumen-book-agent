"""Layer 2 of the analysis pipeline: search tokens (D39, D42, D44).

Input is clean-layer text. The output is a list of simplified tokens used only
for finding pages; it is never shown to anyone. Book text and student
questions go through exactly the same steps.

A formula in LaTeX between $ signs (D86) is first written as the plain text it had before: "$CO_{2}$" -> "CO2".

Steps per token: drop diacritics, lowercase, ASCII digits, stopwords, strip a
glued plural/comparative suffix, stem (repeated until stable), split at any
ZWNJ left, unify alef/hamza/heh. Finally "می"/"نمی" are joined to the next
token so "می\u200cکنند", "می کنند" and "میکنند" all give "میکنند".

Order matters: shekar's stemmer only strips a suffix when the remaining stem
is in its vocabulary, and that vocabulary is written with "آ", "ۀ", hamza and
ZWNJ. So those are unified only after stemming.
"""

import re

from shekar import Stemmer
from shekar.preprocessing import RemoveDiacritics
from shekar.data import vocab as VOCAB

from app.analysis.filters import ZWNJ

# Diacritics: shekar removes the usual ones (fatha, kasra, damma, tanvin, shadda, sukun).
# The removal here is broader, so the marks shekar leaves go too: Quranic marks, hamza above /
# below, superscript alef. The few marks that are symbols (end of ayah, rub el hizb, sajdah) stay.
_remove_diacritics = RemoveDiacritics()
_MORE_DIACRITICS = re.compile(
    "[\u0610-\u061a\u0653-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)

# "3.5" and the Persian decimal "1/5" stay one token.
_TOKEN = re.compile(r"\d+(?:[./٫]\d+)+|[\w\u200c]+")

# A number glued to a Persian word is two tokens: "50آمپر" = "50 آمپر", "اتم1" (a footnote) = "اتم 1".
# Latin stays whole, so chemical formulas keep their digits ("co2", "h2o").
_NUMBER_WORD_EDGE = re.compile(r"(?<=\d)(?=[^\W\dA-Za-z_])|(?<=[^\W\dA-Za-z_])(?=\d)")

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Applied after stemming: one form for alef, hamza and heh.
_UNIFY = str.maketrans({
    "آ": "ا", "أ": "ا", "إ": "ا", "ٱ": "ا",
    "ؤ": "و", "ئ": "ی", "ء": None,
    "ة": "ه", "ۀ": "ه",
    "ك": "ک", "ي": "ی", "ى": "ی",
    ZWNJ: None,
})

# Suffixes that are unambiguous when written after a ZWNJ. Used when the
# stemmer leaves them (it refuses stems shorter than three letters: "آب\u200cها").
_ZWNJ_SUFFIXES = {"ها", "های", "هایی", "ای", "ی", "تر", "ترین", "ام", "ات", "اش", "اند"}

# D42: a short list. Words like "بیشتر"، "کم"، "بالا"، "زیر" and "بدون" carry
# meaning in textbook questions and are kept.
STOPWORDS_RAW = {
    "و", "در", "از", "به", "که", "است", "این", "آن", "را", "برای", "یا", "هم",
    "با", "تا", "اما", "چون", "نیز", "اگر",
    # Suffixes written apart ("کتاب ها", "بزرگ ترین"). "تر" is not here: it is
    # also a word ("wet").
    "ها", "های", "ترین",
}

def _make_stemmer() -> Stemmer:
    """shekar's stemmer, but a final "م/ت/ش" is a possessive only after a
    ZWNJ ("خانه\u200cاش"). Without it the rule broke 5335 words in the sample books
    ("حالت" -> "حال", "کاهش" -> "کاه", "انجام" -> "انجا")."""
    stemmer = Stemmer()
    patterns = stemmer._possessive_patterns  # same list object as in _all_patterns
    bare = [i for i, (p, _) in enumerate(patterns) if p.pattern == f"(?:{ZWNJ})?(?:م|ت|ش)$"]
    assert len(bare) == 1, "shekar's stemmer rules changed; review this patch"
    patterns[bare[0]] = (re.compile(f"{ZWNJ}(?:م|ت|ش)$"), "")
    return stemmer


_stemmer = _make_stemmer()


def _unify(token: str) -> str:
    return token.translate(_UNIFY)


STOPWORDS = STOPWORDS_RAW | {_unify(w) for w in STOPWORDS_RAW}


def _stem_once(token: str) -> str:
    stem = _stemmer(token)
    if ZWNJ in stem:
        head, _, tail = stem.rpartition(ZWNJ)
        if head and tail in _ZWNJ_SUFFIXES:
            stem = head
    return stem


def _stem(token: str) -> str:
    """Stem until nothing changes (at most three rounds), so "چربی\u200cها" and
    "چربی" reach the same stem."""
    for _ in range(3):
        stem = _stem_once(token)
        if stem == token:
            break
        token = stem
    return token


# Students often type without the ZWNJ: "گویچههای", "اتمهای".
_GLUED_SUFFIXES = ("هایی", "های", "ها", "ترین", "تر")


def _strip_glued_suffix(token: str) -> str:
    """Strip a plural/comparative suffix typed without ZWNJ, only when what
    is left is a known word and the whole token is not ("تنها" stays). A
    token that is a known word minus a final "ی" is an ezafe ("دمای",
    "انتهای") and is left to the stemmer."""
    if ZWNJ in token or token in VOCAB or token[:-1] in VOCAB:
        return token
    for suffix in _GLUED_SUFFIXES:
        base = token[: -len(suffix)]
        if token.endswith(suffix) and len(base) >= 2 and base in VOCAB:
            return base
    return token


_VERB_PREFIXES = {"می", "نمی"}


_FORMULA = re.compile(r"\$([^$\n]+)\$")


def _plain_formula(match: re.Match) -> str:
    """LaTeX -> its letters and digits: "R_{eq}=\\frac{R_{1}}{2}" -> "Req=  R1  2 ". No "frac" among the tokens."""
    text = re.sub(r"\\(?:text|mathrm|mathcal)\{([^{}]*)\}", r"\1", match[1])
    text = re.sub(r"[_^]\{([^{}]*)\}", r"\1", text).replace("_", "").replace("^", "")
    return " " + re.sub(r"\\[A-Za-z]+|[{}\\]", " ", text) + " "


def search_tokens(text: str) -> list[str]:
    """Clean-layer text -> search tokens."""
    text = _FORMULA.sub(_plain_formula, text)
    text = _MORE_DIACRITICS.sub("", _remove_diacritics(text))
    parts = []
    for token in (piece for word in _TOKEN.findall(text) for piece in _NUMBER_WORD_EDGE.split(word)):
        token = token.strip(ZWNJ).lower().translate(_DIGITS)
        if not token or token in STOPWORDS:
            continue
        # Split at the ZWNJ left after stemming: "زیست\u200cشناسی" and
        # "زیست شناسی" both give "زیست" + "شناس".
        for part in _stem(_strip_glued_suffix(token)).split(ZWNJ):
            part = _unify(part)
            if part and part not in STOPWORDS:
                parts.append(part)
    out = []
    i = 0
    while i < len(parts):
        if parts[i] in _VERB_PREFIXES and i + 1 < len(parts):
            out.append(parts[i] + parts[i + 1])
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out
