"""Cut book.md into chunks for search (D47-D51).

Rules:

* A heading is a hard border: no chunk crosses it and no overlap crosses it.
* Inside a section the text is cut paragraph -> sentence -> word (recursive).
  A chunk is filled with paragraphs; a paragraph that does not fit is split
  into sentences, which are added one by one; a sentence that does not fit goes
  whole to the next chunk. Only a sentence bigger than a whole chunk is split
  into words, and a word bigger than a whole chunk (a long unbroken run) into
  pieces of characters (flag `hard_split`).
* A numbered question and a figure caption are never cut between their own
  sentences unless they are bigger than a whole chunk (D49). The option lines
  "الف) ب) ..." stay with the paragraph before them.
* Each chunk gets an overlap of up to `overlap_tokens` from the chunk before
  and the chunk after it, of the same section only. The overlap is whole
  paragraphs, then whole sentences to fill what is left; it goes down to words
  only when not even one sentence fits.
* The size is counted with the real tokenizer of the embedding model, and the
  whole text (heading path + chunk) stays under `max_tokens`.

A paragraph is a run of lines that ends with sentence punctuation. The blank
lines of book.md are borders of PDF blocks and also appear in the middle of a
sentence, so a blank line alone is not a paragraph break.

Because the cores of a section follow each other, a chunk (overlaps included)
is one piece of the section text: text[left:right].

Usage:
    uv run python -m app.ingest.chunker              # every book in data/books
    uv run python -m app.ingest.chunker C111216      # one book
"""

import hashlib
import json
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

from app.ingest.book_format import HEADING, PAGE_MARK

CHUNKER_VERSION = 3
ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_FILE = ROOT / "models" / "e5-small" / "tokenizer.json"
BOOKS = Path("data/books")

TERMINAL = ".؟?!؛:"
SENTENCE_END = ".؟?!؛"
CLOSERS = ")]»\"'"
# A numbered question ("1 معادله...") or a figure caption ("شکل 1ـ...") starts a paragraph.
ITEM_START = re.compile(r"^(?:[0-9۰-۹٠-٩]+\s*[)\-.ـ]?\s|شکل\s*[0-9۰-۹٠-٩])")
# "الف) ..." and "ب) ..." are the options of the question before them.
OPTION_START = re.compile(r"^(?:الف|[بپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])\s*\)")
PATH_SEPARATOR = " › "

PARAGRAPH, SENTENCE, WORD = 0, 1, 2


@dataclass(frozen=True)
class Config:
    core_tokens: int = 350  # the text of a chunk, without overlap
    overlap_tokens: int = 64  # on each side
    max_tokens: int = 505  # heading path + chunk, with the tokenizer of the model
    path_tokens: int = 30  # longest heading path put above a chunk

    def __post_init__(self):
        if min(self.core_tokens, self.max_tokens) <= 0 or min(self.overlap_tokens, self.path_tokens) < 0:
            raise ValueError(f"sizes must be positive: {self}")
        if self.core_tokens + self.path_tokens > self.max_tokens:
            raise ValueError(f"core_tokens + path_tokens must fit in max_tokens: {self}")


@dataclass
class Section:
    path: list[str]
    text: str  # paragraphs joined by a blank line, lines of a paragraph by a space
    line_starts: list[int] = field(default_factory=list)
    line_pages: list[int] = field(default_factory=list)
    atomic: set[int] = field(default_factory=set)  # where a numbered question or a caption starts

    def page_at(self, offset: int) -> int:
        k = bisect_right(self.line_starts, offset) - 1
        return self.line_pages[max(k, 0)]


def token_counter(path: Path = TOKENIZER_FILE) -> Callable[[str], int]:
    """Counts tokens like the embedding model (XLM-RoBERTa, shared by e5 and BGE-M3)."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()

    @lru_cache(maxsize=200_000)
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


# --- reading book.md ---------------------------------------------------------


def parse_book(markdown: str) -> list[Section]:
    """Split book.md at its headings into sections with their text."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (heading depth, title) of the open headings
    lines: list[tuple[str, int, bool]] = []  # (text, page, blank line before it)
    page, blank = 1, False

    def close(path: list[str]) -> None:
        section = _build_section(path, lines)
        if section:
            sections.append(section)
        lines.clear()

    for raw in markdown.split("\n"):
        mark = PAGE_MARK.match(raw)
        heading = HEADING.match(raw)
        if mark:
            page = int(mark.group(1))
        elif heading:
            close([title for _, title in stack])
            depth = len(heading.group(1))
            while stack and stack[-1][0] >= depth:
                stack.pop()  # a heading closes the open ones of its level or deeper
            stack.append((depth, heading.group(2).strip()))
            blank = False
        elif not raw.strip():
            blank = True
        else:
            lines.append((raw.strip(), page, blank))
            blank = False
    close([title for _, title in stack])
    return sections


def _build_section(path: list[str], lines: list[tuple[str, int, bool]]) -> Section | None:
    if not lines:
        return None
    section = Section(path=path, text="")
    text, previous, paragraph = "", "", 0  # paragraph = where the current paragraph starts
    for k, (line, page, blank) in enumerate(lines):
        separator = ""
        if k:
            ended = previous[-1] in TERMINAL
            if OPTION_START.match(line):
                new_paragraph = False
                section.atomic.add(paragraph)  # a question with options is cut only as a whole
            else:
                new_paragraph = (blank and ended) or (ended or blank) and bool(ITEM_START.match(line))
            separator = "\n\n" if new_paragraph else " "
        text += separator
        if k == 0 or separator == "\n\n":
            paragraph = len(text)
            if ITEM_START.match(line):
                section.atomic.add(paragraph)
        section.line_starts.append(len(text))
        section.line_pages.append(page)
        text += line
        previous = line
    section.text = text
    return section


# --- the chunker -------------------------------------------------------------


class Chunker:
    def __init__(self, count: Callable[[str], int], config: Config = Config()):
        self.n = count
        self.config = config

    def n_span(self, text: str, s: int, e: int) -> int:
        return self.n(text[s:e])

    # units of the three levels, inside text[s:e]
    def paragraphs(self, text: str, s: int, e: int) -> list[tuple[int, int]]:
        spans, pos = [], 0
        for part in text.split("\n\n"):
            a, b = pos, pos + len(part)
            pos = b + 2
            a, b = max(a, s), min(b, e)
            if a < b and text[a:b].strip():
                spans.append(_strip(text, a, b))
        return spans

    def sentences(self, text: str, s: int, e: int) -> list[tuple[int, int]]:
        spans, start, i = [], s, s
        while i < e:
            c = text[i]
            if c in SENTENCE_END and not (c == "." and i > s and text[i - 1] == "."):
                j = i + 1
                while j < e and text[j] in CLOSERS:
                    j += 1
                if j >= e or text[j].isspace():
                    spans.append(_strip(text, start, j))
                    start, i = j, j
                    continue
            i += 1
        if start < e and text[start:e].strip():
            spans.append(_strip(text, start, e))
        return [span for span in spans if span[0] < span[1]]

    def words(self, text: str, s: int, e: int) -> list[tuple[int, int]]:
        # A formula ($...$, D86) is one word: half of one is not LaTeX.
        return [(s + m.start(), s + m.end()) for m in re.finditer(r"(?:\$[^$\n]+\$|\S)+", text[s:e])]

    def units(self, text: str, s: int, e: int, level: int) -> list[tuple[int, int]]:
        if level == PARAGRAPH:
            return self.paragraphs(text, s, e)
        out = []
        for ps, pe in self.paragraphs(text, s, e):
            out += self.sentences(text, ps, pe) if level == SENTENCE else self.words(text, ps, pe)
        return out

    def hard_split(self, text: str, s: int, e: int, limit: int) -> list[tuple[int, int]]:
        """Pieces of at most `limit` tokens of a run that has no space to cut at."""
        pieces, a = [], s
        while a < e:
            low, high = a + 1, e
            while low < high:
                middle = (low + high + 1) // 2
                if self.n_span(text, a, middle) <= limit:
                    low = middle
                else:
                    high = middle - 1
            pieces.append((a, low))
            a = low
        return pieces

    # cores
    def cores(self, section: Section) -> list[tuple[int, int, bool]]:
        """The chunks without overlap: (start, end, hard_split) in the section text."""
        text, limit = section.text, self.config.core_tokens
        out: list[tuple[int, int]] = []
        hard: list[tuple[int, int]] = []
        current: list[int] | None = None  # [start, end]
        stack = [(s, e, PARAGRAPH) for s, e in reversed(self.paragraphs(text, 0, len(text)))]
        while stack:
            s, e, level = stack.pop()
            if level == WORD and e - s > 1 and self.n_span(text, s, e) > limit:  # one character cannot be cut
                pieces = self.hard_split(text, s, e, limit)
                hard += pieces
                stack += [(a, b, WORD) for a, b in reversed(pieces)]
                continue
            if current is None:
                if level == WORD or self.n_span(text, s, e) <= limit:
                    current = [s, e]
                else:
                    stack += [(a, b, level + 1) for a, b in reversed(self.units(text, s, e, level + 1))]
                continue
            if self.n_span(text, current[0], e) <= limit:
                current[1] = e
                continue
            # A question or a caption that does not fit the room left goes whole to the next chunk.
            if level == PARAGRAPH and s not in section.atomic:
                kids = self.sentences(text, s, e)
                if len(kids) > 1:
                    stack += [(a, b, SENTENCE) for a, b in reversed(kids)]
                    continue
            out.append((current[0], current[1]))
            current = None
            stack.append((s, e, level))
        if current:
            out.append((current[0], current[1]))
        return [(s, e, any(s <= a and b <= e for a, b in hard)) for s, e in out]

    # overlap
    def tail(self, text: str, s: int, e: int, limit: int) -> int:
        """Start of the end of text[s:e] that fits in `limit` tokens.

        Whole paragraphs first, then whole sentences of the paragraph that did
        not fit; words only when not even one sentence fits.
        """
        units = self.units(text, s, e, PARAGRAPH)
        if not units:
            return e
        end = start = units[-1][1]
        for level in (PARAGRAPH, SENTENCE, WORD):
            if level == WORD and start != end:
                break
            for a, _ in reversed(self.units(text, s, start, level)):
                if self.n_span(text, a, end) > limit:
                    break
                start = a
        return start

    def head(self, text: str, s: int, e: int, limit: int) -> int:
        """End of the start of text[s:e] that fits in `limit` tokens (mirror of tail)."""
        units = self.units(text, s, e, PARAGRAPH)
        if not units:
            return s
        begin = end = units[0][0]
        for level in (PARAGRAPH, SENTENCE, WORD):
            if level == WORD and end != begin:
                break
            for _, b in self.units(text, end, e, level):
                if self.n_span(text, begin, b) > limit:
                    break
                end = b
        return end

    def path_text(self, path: list[str]) -> str:
        """Heading path for the top of a chunk; the biggest headings go first if it is long."""
        titles = list(path)
        while len(titles) > 1 and self.n(PATH_SEPARATOR.join(titles)) > self.config.path_tokens:
            titles.pop(0)
        return PATH_SEPARATOR.join(titles)

    def chunk_section(self, section: Section) -> list[dict]:
        cfg, text = self.config, section.text
        cores = self.cores(section)
        path = self.path_text(section.path)
        prefix = path + "\n" if path else ""
        chunks = []
        for i, (cs, ce, hard) in enumerate(cores):
            left, right = cfg.overlap_tokens, cfg.overlap_tokens
            while True:
                a = self.tail(text, cores[i - 1][0], cores[i - 1][1], left) if i > 0 and left else cs
                b = self.head(text, cores[i + 1][0], cores[i + 1][1], right) if i + 1 < len(cores) and right else ce
                if i > 0 and a >= cores[i - 1][1]:
                    a = cs  # no whole unit fits: no left overlap
                if i + 1 < len(cores) and b <= cores[i + 1][0]:
                    b = ce
                total = self.n(prefix + text[a:b])
                if total <= cfg.max_tokens or (left == 0 and right == 0):
                    break
                if right > 0:
                    right = max(0, right - 8)
                else:
                    left = max(0, left - 8)
            a, b = _strip(text, a, b)
            chunks.append(
                {
                    "path": list(section.path),
                    "pages": list(range(section.page_at(a), section.page_at(b - 1) + 1)),
                    "text": text[a:b],
                    "core": text[cs:ce],
                    "core_start": cs - a,  # where the core sits inside text
                    "core_end": ce - a,
                    "search_text": prefix + text[a:b],
                    "tokens": total,
                    "core_tokens": self.n(text[cs:ce]),
                    "hard_split": hard,
                    "oversized": total > cfg.max_tokens,
                }
            )
        return chunks

    def chunk_book(self, markdown: str, book_id: str) -> list[dict]:
        chunks: list[dict] = []
        for k, section in enumerate(parse_book(markdown)):
            for j, chunk in enumerate(self.chunk_section(section)):
                chunks.append({"id": f"{book_id}:{k}:{j}", "book": book_id, "section": k, "index": j, **chunk})
        return chunks


def _strip(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


# --- chunks.json -------------------------------------------------------------


def source_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def chunks_file(markdown: str, chunks: list[dict], config: Config = Config()) -> dict:
    """The content of chunks.json."""
    return {
        "chunker_version": CHUNKER_VERSION,
        "config": vars(config),
        "source_sha256": source_hash(markdown),
        "chunks": chunks,
    }


def chunks_are_current(book_dir: Path, config: Config = Config()) -> bool:
    """True when chunks.json was made from this book.md by this version of the chunker."""
    try:
        data = json.loads((book_dir / "chunks.json").read_text(encoding="utf-8"))
        markdown = (book_dir / "book.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return (
        data.get("chunker_version") == CHUNKER_VERSION
        and data.get("config") == vars(config)
        and data.get("source_sha256") == source_hash(markdown)
    )


def write_chunks(stem: str, chunker: "Chunker | None" = None) -> list[dict]:
    """Cut data/books/<stem>/book.md and write chunks.json next to it. Returns the chunks."""
    chunker = chunker or Chunker(token_counter())
    markdown = (BOOKS / stem / "book.md").read_text(encoding="utf-8")
    chunks = chunker.chunk_book(markdown, stem)
    (BOOKS / stem / "chunks.json").write_text(
        json.dumps(chunks_file(markdown, chunks, chunker.config), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return chunks


def main() -> int:
    if not TOKENIZER_FILE.exists():
        print(f"tokenizer not found: {TOKENIZER_FILE}\nDownload it first, see 'Running' in README.md.")
        return 1
    if not BOOKS.is_dir():
        print(f"{BOOKS} not found: run from the root of the repo, after app.ingest.pdf.")
        return 1
    stems = sys.argv[1:] or sorted(p.name for p in BOOKS.iterdir() if (p / "book.md").exists())
    chunker = Chunker(token_counter())
    failed = 0
    for stem in stems:
        book_md = BOOKS / stem / "book.md"
        if not book_md.exists():
            print(f"{stem}: {book_md} not found (run app.ingest.pdf first)")
            failed += 1
            continue
        chunks = write_chunks(stem, chunker)
        if not chunks:
            print(f"{stem}: 0 chunks (book.md has no text under its headings)")
            continue
        sizes = sorted(c["tokens"] for c in chunks)
        flags = sum(c["oversized"] for c in chunks), sum(c["hard_split"] for c in chunks)
        print(
            f"{stem}: {len(chunks)} chunks, tokens median {sizes[len(sizes) // 2]}, max {sizes[-1]}"
            f"; oversized {flags[0]}, with a hard split {flags[1]}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
