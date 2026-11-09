"""Our own text filters for the clean layer (D39, D40, D41).

Each filter is a plain function ``str -> str``. They only touch what they are
meant to touch: numbers, formulas and Latin text pass through unchanged.
"""

import re
import unicodedata

# Persian/Arabic base letters (no digits, no punctuation, no tatweel).
LETTER = "\u0621-\u063a\u0641-\u064a\u0671-\u06d3\u06d5\u06ee\u06ef\u06fa-\u06fc"
DIGIT = "0-9\u06f0-\u06f9\u0660-\u0669"
TATWEEL = "\u0640"
ZWNJ = "\u200c"


def nfc(text: str) -> str:
    """Unicode canonical composition (D42.3), e.g. OHM SIGN -> GREEK OMEGA."""
    return unicodedata.normalize("NFC", text)


# "۱ــ۸" and "1ـ 4" are figure/section numbers; the tatweel is a dash.
_DIGIT_TATWEEL = re.compile(f"(?<=[{DIGIT}])[ \t]*{TATWEEL}+[ \t]*(?=[{DIGIT}])")


def digit_tatweel(text: str) -> str:
    """Tatweel between two numbers becomes a hyphen. Must run before shekar."""
    return _DIGIT_TATWEEL.sub("-", text)


def _presentation_table() -> dict[int, str]:
    table = {}
    for block in (range(0xFB50, 0xFE00), range(0xFE70, 0xFEFF)):
        for code in block:
            ch = chr(code)
            if unicodedata.category(ch) == "Cn":
                continue
            plain = unicodedata.normalize("NFKC", ch)
            if plain != ch:
                table[code] = plain
    return table


_PRESENTATION = _presentation_table()


def presentation_forms(text: str) -> str:
    """Arabic presentation forms (ﻛ، ﻻ، ﷲ...) to plain letters. NFKC, but
    only inside the two presentation blocks so "x²" or "ﬁ" stay as they are."""
    return text.translate(_PRESENTATION)


def _control_table() -> dict[int, str | None]:
    table: dict[int, str | None] = {}
    for code in range(0x110000):
        if 0xD800 <= code <= 0xDFFF:
            continue
        cat = unicodedata.category(chr(code))
        if cat == "Cc" and chr(code) not in "\n\t":
            table[code] = None
        elif cat == "Cf" and code != 0x200C:  # keep ZWNJ
            table[code] = None
    table[ord("\t")] = " "
    return table


_CONTROLS = _control_table()
# Some pages use ZERO WIDTH SPACE as a half-space ("دانش<ZWSP>آموزان").
_ZWSP_HALF_SPACE = re.compile(f"(?<=[{LETTER}])\u200b+(?=[{LETTER}])")


def control_chars(text: str) -> str:
    """Remove invisible control characters (\\x08, BOM, ZWJ, bidi marks...).
    A zero width space between Persian letters is a half-space and becomes
    ZWNJ. Tabs become spaces. Newlines and ZWNJ stay."""
    return _ZWSP_HALF_SPACE.sub(ZWNJ, text).translate(_CONTROLS)


# D41: MathType private-use symbols. Fragments of tall brackets keep only the
# top piece; extenders carry no meaning and are dropped.
PUA_MAP = {
    "\uf0a1": "ℝ", "\uf0a5": "ℕ", "\uf0a2": "ℤ", "\uf05a": "ℤ",
    "\uf049": "∩", "\uf055": "∪",
    "\uf04c": "⋯", "\uf04b": "…", "\uf03b": "≃",
    "\uf06f": "°", "\uf0cd": "×",
    "\uf075": "→", "\uf072": "→",  # vector arrow over a letter
    "\uf0bb": "⌒", "\uf0bc": "⌒",  # arc over letters (geometry)
    "\uf03d": "• ", "\uf0fc": "✓", "\uf050": "✓",
    "\uf8eb": "(", "\uf8ee": "[", "\uf8f1": "{",
    "\uf8f6": ")", "\uf8f9": "]", "\uf8fc": "}",
    **dict.fromkeys(
        "\uf8ec\uf8ed\uf8ef\uf8f0\uf8f2\uf8f3\uf8f4\uf8f7\uf8f8\uf8fa\uf8fb\uf8fd\uf8fe"
        "\uf8e7\uf034\uf036\uf037\uf038",
        "",
    ),
}
_PUA_TABLE = {ord(k): v for k, v in PUA_MAP.items()}
# U+F06C is a bullet in Wingdings and "ℓ" in MT-Extra; the font is gone by
# now, so tell them apart by context: a bullet starts a Persian sentence.
_F06C_BULLET = re.compile(f"\uf06c(?=[ ]*[{LETTER}])")


def mathtype_symbols(text: str) -> str:
    """MathType private-use codes to real Unicode symbols (D41). Unknown
    private-use codes are left in place so they show up in reports."""
    text = text.replace("\uf075\uf072", "\uf075")  # one arrow = two pieces
    text = _F06C_BULLET.sub("• ", text).replace("\uf06c", "ℓ")
    return text.translate(_PUA_TABLE)


def heh_hamza(text: str) -> str:
    """"ه\u0654" (heh + hamza above) and "ۀ" become one form: "ۀ"."""
    return text.replace("ه\u0654", "ۀ")


# "..." after a space is a fill-in blank or "و ..." and keeps its space.
_SPACE_BEFORE_PUNCT = re.compile(f"(?<=[{LETTER}{ZWNJ}])[ ]+(?=[،؛؟:!]|\\.(?!\\.))")
_GLUED_AFTER_PUNCT = re.compile(f"(?<=[{LETTER}][.،؛؟:!])(?=[{LETTER}])")


def punctuation_spacing(text: str) -> str:
    """Persian context only: "حقیقی :" -> "حقیقی:", "است.سپس" -> "است. سپس".
    Numbers, URLs and formulas are never touched."""
    text = _SPACE_BEFORE_PUNCT.sub("", text)
    return _GLUED_AFTER_PUNCT.sub(" ", text)


# Not before Latin or digits: "C(s,گرافیت)" is part of a chemical formula.
_LATIN_COMMA = re.compile(f"(?<=[{LETTER}])([ ]*),(?=[ \\n]|$|[{LETTER}])")
_LATIN_QUESTION = re.compile(f"(?<=[{LETTER}])([ ]*)\\?")


def persian_punctuation(text: str) -> str:
    """"," and "?" right after a Persian word become "،" and "؟".
    "f(x,y)" and "3,5" are left alone."""
    text = _LATIN_COMMA.sub(r"\1،", text)
    return _LATIN_QUESTION.sub(r"\1؟", text)


_LETTER_TATWEEL = re.compile(f"(?<=[{LETTER}]){TATWEEL}+(?=[{LETTER}])")


def letter_tatweel(text: str) -> str:
    """"بـــزرگ" -> "بزرگ". A tatweel used as a dash ("ــ در شکل") stays."""
    return _LETTER_TATWEEL.sub("", text)


_MULTI_SPACE = re.compile(r"[ ]{2,}")
_LINE_EDGE_SPACE = re.compile(r"[ ]*\n[ ]*")
_MULTI_ZWNJ = re.compile(f"{ZWNJ}{{2,}}")


def spaces(text: str) -> str:
    """Collapse repeated spaces and half-spaces left behind by other filters."""
    text = _MULTI_ZWNJ.sub(ZWNJ, text)
    return _LINE_EDGE_SPACE.sub("\n", _MULTI_SPACE.sub(" ", text)).strip()


_conjugated_verbs: set[str] | None = None


def _verbs() -> set[str]:
    global _conjugated_verbs
    if _conjugated_verbs is None:
        from shekar.morphology.conjugator import get_conjugated_verbs

        _conjugated_verbs = get_conjugated_verbs()
    return _conjugated_verbs


_MI_SPACE = re.compile(f"(?<![{LETTER}{ZWNJ}])(ن?می)[ ]+([{LETTER}]+)")
_PARTICIPLE_SUFFIX = re.compile(f"(?<![{LETTER}{ZWNJ}])([{LETTER}]+ه)[ ]+(ام|ای|ایم|اید|اند)(?![{LETTER}{ZWNJ}])")


def _join_if_verb(m: re.Match) -> str:
    joined = m.group(1) + ZWNJ + m.group(2)
    return joined if joined in _verbs() else m.group(0)


def verb_spacing(text: str) -> str:
    """Only two safe cases, each checked against shekar's list of conjugated
    verbs: "می کنیم" -> "می‌کنیم" and "شده اند" -> "شده‌اند".
    Glued words ("میوزین") and preverbs ("بر سیم", "در این") are not touched."""
    text = _MI_SPACE.sub(_join_if_verb, text)
    return _PARTICIPLE_SUFFIX.sub(_join_if_verb, text)


# Only when "ی" ends the word: "خانه‌ی من" -> "خانۀ من", never "به‌یاد".
_HEH_YE = re.compile(f"ه{ZWNJ}ی(?![{LETTER}{ZWNJ}])")


def heh_ye(text: str) -> str:
    """"ه‌ی" at the end of a word (ezafe) becomes "ۀ"."""
    return _HEH_YE.sub("ۀ", text)
