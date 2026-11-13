"""The analysis pipeline (D39–D42).

Layer 1, ``clean``: tidies the extracted text without changing its meaning.
Its output is stored and shown to students in quotes.

Layer 2, ``search_tokens`` (app/analysis/tokens.py): simplified tokens used
only for finding pages. ``query_tokens`` runs a student question through both
layers, so questions and book text are processed identically.
"""

from collections import Counter
from difflib import SequenceMatcher

from shekar.preprocessing.normalizers import AlphabetNormalizer, ArabicUnicodeNormalizer

from app.analysis import filters
from app.analysis.tokens import search_tokens

# Raise it on ANY change of app/analysis: layer 1 (the stored text) or layer 2 (the search
# tokens: stemmer, stopwords...). The search index stores it and app.search.index reloads a book
# when it differs, so the index never keeps tokens made by older code.
ANALYSIS_VERSION = 5  # 5: the stored text now comes from Docling + pdftotext (D61)

# Order matters: digit_tatweel must see the tatweel before anything else, and
# presentation forms / control characters must be gone before shekar runs.
# Only shekar's alphabet and Arabic-unicode normalizers are used; its word,
# verb and ya spacing made too many mistakes on our books (D40, D43).
CLEAN_STEPS = [
    ("nfc", filters.nfc),
    ("digit_tatweel", filters.digit_tatweel),
    ("presentation_forms", filters.presentation_forms),
    ("control_chars", filters.control_chars),
    ("mathtype_symbols", filters.mathtype_symbols),
    ("shekar_alphabet", AlphabetNormalizer()),
    ("shekar_arabic_unicode", ArabicUnicodeNormalizer()),
    ("verb_spacing", filters.verb_spacing),
    ("heh_ye", filters.heh_ye),
    ("heh_hamza", filters.heh_hamza),
    # "," and "?" become "،" and "؟" first, so the spacing step sees them.
    ("persian_punctuation", filters.persian_punctuation),
    ("punctuation_spacing", filters.punctuation_spacing),
    ("letter_tatweel", filters.letter_tatweel),
    ("spaces", filters.spaces),
]


def clean(text: str) -> str:
    for _, step in CLEAN_STEPS:
        text = step(text)
    return text


def query_tokens(question: str) -> list[str]:
    """A student's question -> search tokens (layer 1, then layer 2)."""
    return search_tokens(clean(question))


def _changed_words(before: str, after: str) -> list[tuple[str, str]]:
    a, b = before.split(), after.split()
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return out


def clean_with_report(text: str) -> tuple[str, Counter, dict[str, list[tuple[str, str]]]]:
    """Like ``clean``, but also returns how many words each step changed and
    the changes themselves (for review)."""
    counts: Counter = Counter()
    changes: dict[str, list[tuple[str, str]]] = {}
    for name, step in CLEAN_STEPS:
        new = step(text)
        if new != text:
            diff = _changed_words(text, new)
            # A change inside whitespace only (e.g. a tab) still counts once.
            counts[name] += max(len(diff), 1)
            changes.setdefault(name, []).extend(diff)
        text = new
    return text, counts, changes
