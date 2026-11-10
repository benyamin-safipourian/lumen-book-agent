"""Is this PDF something the pipeline can handle? Checks that need no knowledge of the book.

The numbers come from the four sample textbooks (known words 90%, reversed words
0.1%, letters repeated 3 times 0.02%) and from the three unseen books that broke
them (a scan; a book that stretches letters with a repeated "ت", 9%; 70% known words).
An error stops the book, a warning is printed and kept in pages.json / structure.json.
"""

import re

from app.analysis.tokens import VOCAB

PERSIAN_WORD = re.compile("[ء-يپچژکگی]{3,}")
REPEATED_LETTER = re.compile(r"(.)\1{2,}")

MIN_TEXT_PER_PAGE = 100  # characters; a page of a book has far more, a page that is a picture has none
MIN_WORDS = 200  # fewer Persian words than this and the rates below mean nothing
MIN_KNOWN = 0.80  # share of words in the Persian vocabulary of shekar
MAX_REVERSED = 0.02  # words that are in the vocabulary only when written backwards
MAX_REPEATED = 0.01  # words with the same letter three times in a row
MIN_HEADINGS_PER_PAGE = 1 / 20


def page_problems(texts: list[str]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the text of the pages of one book."""
    total = sum(len(t.strip()) for t in texts)
    if not texts or total / len(texts) < MIN_TEXT_PER_PAGE:
        return [f"no text layer ({total} characters in {len(texts)} pages): this is a scan, it needs OCR"], []
    words = PERSIAN_WORD.findall(" ".join(texts))
    if len(words) < MIN_WORDS:
        return [], ["very little Persian text: the analysis and the search are made for Persian"]
    n = len(words)
    warnings = []
    if (known := sum(w in VOCAB for w in words) / n) < MIN_KNOWN:
        warnings.append(f"only {known:.0%} of the words are known Persian words (textbooks: about 90%): the text may be garbled")
    if (reversed_ := sum(w not in VOCAB and w[::-1] in VOCAB for w in words) / n) > MAX_REVERSED:
        warnings.append(f"{reversed_:.1%} of the words read right only backwards: the word order of the PDF is not handled")
    if (repeated := sum(bool(REPEATED_LETTER.search(w)) for w in words) / n) > MAX_REPEATED:
        warnings.append(f"{repeated:.1%} of the words have a letter three times in a row: letters may be stretched (kashida)")
    return [], warnings


def heading_problems(pages: int, headings: int) -> list[str]:
    if headings < max(2, pages * MIN_HEADINGS_PER_PAGE):
        return [f"only {headings} headings in {pages} pages: the heading rules do not fit this book, its chunks will share one path"]
    return []
