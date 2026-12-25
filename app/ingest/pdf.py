"""Read a book PDF with ready-made tools (D61): Docling finds the blocks, pdftotext reads their text.

    Docling (layout model, no OCR)    -> blocks of each page in reading order: heading (with its level),
                                         paragraph, list item, caption, table, picture, page header/footer,
                                         table of contents
    Granite Docling V2 (app.ingest.formulas) -> the formulas as LaTeX, between $ signs, where a check agrees (D86)
    pdftotext of Xpdf                 -> the text inside each block: right-to-left order, the lam-alef
                                         ligature and the doubled letters of fake bold come out right
    small repairs (this file)         -> half-spaces, marks pushed away from their letter, "50آمپر"
    clean layer (app/analysis)        -> the stored text

This replaces our own extraction and heading rules (D36, D46): a benchmark on 12 pages of the three
sample books (2026-11-13) found Xpdf's text as good as ours with none of our patches, and Docling's
headings and levels the same as ours, plus boxes ours missed.

Writes, for data/books/<id>/:
    pages.json       clean text of each page                     (read by app.ingest.health, review scripts)
    book.md          text with # headings and page markers         (read by app.ingest.chunker)
    structure.json   outline of headings, contents pages, warnings

Needs:
    * Docling (installed by uv sync; about 1 s a page and 1.5 GB of RAM, D66; layout cached, D65)
    * pdftotext of **Xpdf** 4 (Git for Windows ships it; on Linux: xpdfreader.com). Poppler's pdftotext,
      the usual Linux package, breaks lam-alef ("مثال\u064b" for "مثلا\u064b") and is refused. PDFTOTEXT=<path> picks one.

Usage:
    uv run python -m app.ingest.pdf SAMPLE/C111216.pdf
    uv run python -m app.ingest.pdf SAMPLE/*.pdf
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import get_context
from pathlib import Path

import pymupdf

from app.analysis.pipeline import ANALYSIS_VERSION, clean
from app.ingest import formulas
from app.ingest.book_format import book_id, heading_line, page_marker
from app.ingest.health import heading_problems, page_problems

BOOKS = Path("data/books")

ZWNJ = "\u200c"
HAIR_SPACE = "\u200a"
LETTERS = "\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc\u06c0"
LETTER = re.compile(f"[{LETTERS}]")
DIGITS = "0-9\u06f0-\u06f9\u0660-\u0669"
# Harakat, tanwin, shadda, sukun, hamza above/below, superscript alef.
MARKS = "\u064b-\u0655\u0670"
BIDI_CONTROLS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"))

# The books use HAIR SPACE both as a half-space ("سال\u200cها") and as a tight word space ("جسمی و").
# It becomes ZWNJ only around common affixes.
ZWNJ_BEFORE = re.compile(f"\\b(\u0646?\u0645\u06cc){HAIR_SPACE}")  # (ن)می
ZWNJ_AFTER = re.compile(
    f"{HAIR_SPACE}(?=(?:\u0647\u0627|\u0647\u0627\u06cc|\u0647\u0627\u06cc\u06cc|\u0627\u06cc|\u0627\u06cc\u0645|\u0627\u06cc\u062f"
    f"|\u0627\u0646\u062f|\u0627\u0645|\u0627\u062a|\u0627\u0634|\u062a\u0631|\u062a\u0631\u06cc\u0646|\u067e\u0630\u06cc\u0631"
    f"|\u0634\u0646\u0627\u0633\u06cc|\u06af\u0631)\\b)"
)  # ها های هایی ای ایم اید اند ام ات اش تر ترین پذیر شناسی گر
# pdftotext writes a mark one space after its letter: "مثل \u064bا", "ح \u0651سی". It belongs on the next letter.
LOOSE_MARK = re.compile(f" +([{MARKS}]+)([{LETTERS}])")
DIGIT_THEN_LETTER = re.compile(f"([{DIGITS}])(?=[{LETTERS}])")

# Fixed titles of the boxes of these books, written without spaces, half-spaces and marks. Docling
# sometimes takes a box title for plain text or a picture; these are made headings of the box level.
# Change them for another publisher.
BOX_TITLES = (
    "فعالیت|کاردرکلاس|تمرین|تمرینهایدورهای|مثال|نمونهحلشده|آیامیدانید|بیشتربدانید"
    "|خودرابیازمایید|باهمبیندیشیم|درمیانتارنماها|کاوشکنید|آزمایش|پرسش|واژهشناسی"
    "|تفکرنقادانه|خواندنی"
)
BOX_TITLE = re.compile(f"^(?:{BOX_TITLES})[{DIGITS}()\\-\u2013\u0640.]*$|^پیوندبا")
# "فصل ۲" alone: Docling often gives the label and the title ("حواس") as two blocks.
LABEL_ONLY = re.compile(f"^(?:فصل|درس|گفتار)\\s*[{DIGITS}]*$")
MAX_TITLE_WORDS = 8
CHAPTER_LABEL = re.compile("^فصل(?![\u0621-\u064a])")  # فصل
SECTION_LABEL = re.compile("^(?:گفتار|درس)(?![\u0621-\u064a])")  # گفتار، درس
# "1-2 title", "1ـ 2 title": the section numbers of the physics book.
SECTION_NUMBER = re.compile(f"^[{DIGITS}]+\\s*[-\u2013\u0640]+\\s*[{DIGITS}]+\\s*\\S")

# Heading levels come from the font size of the heading against the body text of the same book
# (Docling says *which* blocks are headings; its own levels were wrong on the physics and chemistry
# books, D61). Before they are ranked into # ## ### ####:
CHAPTER, SECTION, SUBSECTION, BOX = 1, 2, 3, 4
SECTION_RATIO = 1.35  # a heading at least this many times the body size is a section
CHAPTER_RATIO = 1.65  # ... a chapter, when the book has no title size that repeats
CHAPTER_SHARE = 0.95  # chapters are this share of the largest title size that comes up 3 times or more
MIN_RATIO = 0.95  # a "heading" smaller than this share of the body is a label of a chart, not a heading
MAX_HEADING_WORDS = 12
# Sections that are not lessons and stay out of book.md, so out of the search (D69): a heading like these
# starts one, the next heading of the same or a higher level ends it. Written without spaces and marks.
# The glossary (\u0648\u0627\u0698\u0647\u200c\u0646\u0627\u0645\u0647) and appendices stay: students ask about them.
LEFT_OUT_TITLE = re.compile("(?:\u0641\u0647\u0631\u0633\u062a)?\u0645\u0646\u0627\u0628\u0639(?:\u0641\u0627\u0631\u0633\u06cc|\u0627\u0646\u06af\u0644\u06cc\u0633\u06cc|\u0648?(?:\u0645\u0622\u062e\u0630|\u0645\u0627\u062e\u0630))?$|\u06a9\u062a\u0627\u0628\u0646\u0627\u0645\u0647$|(?:\u0645\u0622\u062e\u0630|\u0645\u0627\u062e\u0630)$")  # whole titles only: not "\u0645\u0646\u0627\u0628\u0639\u0020\u0627\u0646\u0631\u0698\u06cc"
# A block needs at least this many letters or digits to go into book.md: Docling also gives the
# signs of a figure ("++", "–") and loose marks as text blocks.
MIN_CONTENT = 2

# Labels of Docling (DocItemLabel values).
HEADINGS = {"title", "section_header"}
MARGINS = {"page_header", "page_footer"}
CONTENTS = "document_index"
CONTAINERS = {"picture", "table", "form", "key_value_region"}
# A container that covers more than this share of a text block holds it (its text is read with
# the blocks); otherwise its own text is read (figure labels, D49; a table without cell blocks).
FRAME_OVERLAP = 0.1


@dataclass
class Block:
    page: int  # 1-based
    label: str  # Docling's label
    box: tuple[float, float, float, float]  # left, top, right, bottom in PDF points, top-left origin
    text: str = ""  # raw pdftotext output
    size: float = 0.0  # dominant font size of the text in the box (PyMuPDF), 0 when unknown
    latex: str = ""  # a formula that the model read and the check accepted (D86): stored as it is, not cleaned


# --- pdftotext ----------------------------------------------------------------------------------


@cache
def pdftotext() -> str:
    """Path of an Xpdf pdftotext. Raises when there is none, or when it is Poppler's."""
    exe = os.environ.get("PDFTOTEXT") or shutil.which("pdftotext")
    if not exe:
        raise RuntimeError("pdftotext not found: install Xpdf's command line tools (xpdfreader.com) or set PDFTOTEXT")
    result = subprocess.run([exe, "-v"], capture_output=True)
    about = (result.stdout + result.stderr).decode("utf-8", "replace").lower()
    if "poppler" in about or not ("glyph & cog" in about or "xpdf" in about):
        raise RuntimeError(
            f"{exe} is not Xpdf's pdftotext (it says: {about.splitlines()[0] if about else 'nothing'}). "
            "Poppler's pdftotext breaks lam-alef in Persian; install Xpdf's (xpdfreader.com) or set PDFTOTEXT"
        )
    return exe


def run_pdftotext(pdf: Path) -> list[str]:
    """The text of every page of `pdf`, in order."""
    if not str(pdf).isascii():
        # Xpdf on Windows cannot open a path with Persian letters ("اسکن.pdf"): read a copy.
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "book.pdf"
            shutil.copyfile(pdf, copy)
            return run_pdftotext(copy)
    result = subprocess.run([pdftotext(), "-enc", "UTF-8", str(pdf), "-"], capture_output=True, check=True)
    pages = result.stdout.decode("utf-8", "replace").split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def read_blocks(pdf: Path, blocks: list[Block], margin: float = 2.0) -> None:
    """Fill `block.text` for every block with one pdftotext run.

    Every block becomes one page of a temporary PDF, cropped to the block (plus a small margin so
    letters on the edge are kept); pdftotext then reads that PDF page by page.
    """
    if not blocks:
        return
    with pymupdf.open(pdf) as src, tempfile.TemporaryDirectory() as tmp:
        out = pymupdf.open()
        for block in blocks:
            out.insert_pdf(src, from_page=block.page - 1, to_page=block.page - 1)
            page = out[-1]
            left, top, right, bottom = block.box
            rect = pymupdf.Rect(left - margin, top - margin, right + margin, bottom + margin) & page.rect
            if not rect.is_empty:
                page.set_cropbox(rect)
        path = Path(tmp) / "blocks.pdf"
        out.save(path, garbage=1)
        texts = run_pdftotext(path)
    texts += [""] * (len(blocks) - len(texts))
    for block, text in zip(blocks, texts):
        block.text = text


# --- repairs of pdftotext's output -------------------------------------------------------------


def hair_spaces(text: str) -> str:
    text = ZWNJ_BEFORE.sub(lambda m: m.group(1) + ZWNJ, text)
    text = ZWNJ_AFTER.sub(ZWNJ, text)
    return text.replace(HAIR_SPACE, " ")


def repair(text: str) -> str:
    """pdftotext output of one block -> one line of text, before the clean layer."""
    text = text.translate(BIDI_CONTROLS)
    text = hair_spaces(text)
    text = " ".join(text.split())  # the lines of a block are one paragraph
    text = LOOSE_MARK.sub(r"\2\1", text)
    return DIGIT_THEN_LETTER.sub(r"\1 ", text)


def squash(text: str) -> str:
    """Text without spaces, half-spaces, tatweel and marks, for comparing titles."""
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    return re.sub(f"[\\s{ZWNJ}\u0640]", "", text)


# --- Docling -----------------------------------------------------------------------------------


# What Docling is asked to do. Part of the cache key: a change here makes every layout.json stale.
DOCLING_OPTIONS = {"do_ocr": False, "do_table_structure": False}
# Raise when the content of layout.json changes (what a block keeps).
LAYOUT_CACHE_VERSION = 1
# How Docling runs, not what it finds, so not part of the cache key (D66). Docling's defaults (a queue of 100
# rendered pages, 4 pages a batch) suit a GPU; on a CPU they only hold page images in RAM. Measured on the
# physics book (119 pages): peak 3154 MB -> 1506 MB, 101 s -> 99 s, the same 2630 blocks.
# Converting a book in page ranges used less RAM but changed the blocks: not done.
DOCLING_RUNTIME = {"queue_max_size": 4, "layout_batch_size": 1}


def _converter():
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as error:
        raise RuntimeError("Docling is not installed: uv sync") from error
    # No OCR: the text comes from the PDF and a scan is refused before (health check). No table
    # structure: a table is read as one block of text; turning it on found no more tables (D64).
    options = PdfPipelineOptions(**DOCLING_OPTIONS, **DOCLING_RUNTIME)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def layout(pdf: Path) -> tuple[list[Block], int]:
    """`_layout` in a process of its own: Docling's 0.7 GB of RAM are free again when the formula model starts (D86)."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(_layout, pdf).result()


def _layout(pdf: Path) -> tuple[list[Block], int]:
    """The blocks of every page in reading order, and the number of pages."""
    from docling_core.types.doc import ContentLayer

    doc = _converter().convert(pdf).document
    blocks = []
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}  # furniture = page headers and footers
    for item, _ in doc.iterate_items(included_content_layers=layers):
        label = getattr(getattr(item, "label", None), "value", None)
        if label is None:
            continue
        for prov in getattr(item, "prov", None) or []:
            box = prov.bbox.to_top_left_origin(page_height=doc.pages[prov.page_no].size.height)
            blocks.append(Block(prov.page_no, label, (box.l, box.t, box.r, box.b)))
    return blocks, len(doc.pages)


def docling_version() -> str:
    """The installed Docling: the slim package we depend on (D67), or the full one."""
    for name in ("docling-slim", "docling"):
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    raise RuntimeError("Docling is not installed: uv sync")


# --- the cache of the layout (D65) --------------------------------------------------------------


def layout_key(pdf: Path) -> dict:
    """What the layout of a book depends on: the bytes of the PDF, the Docling version and its options."""
    digest = hashlib.sha256()
    with open(pdf, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            digest.update(part)
    return {"cache_version": LAYOUT_CACHE_VERSION, "pdf_sha256": digest.hexdigest(),
            "docling": docling_version(), "options": DOCLING_OPTIONS}


def save_layout(path: Path, key: dict, blocks: list[Block], page_count: int) -> None:
    data = {"key": key, "page_count": page_count,
            "blocks": [{"page": b.page, "label": b.label, "box": list(b.box)} for b in blocks]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # never a half written file, even when the process dies


def load_layout(path: Path, key: dict) -> tuple[list[Block], int] | None:
    """The cached blocks, or None when there is no cache or it was made for something else."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("key") != key:
        return None
    return [Block(b["page"], b["label"], tuple(b["box"])) for b in data["blocks"]], data["page_count"]


def cached_layout(pdf: Path, path: Path, use_cache: bool = True) -> tuple[list[Block], int]:
    """`layout(pdf)`, read from `path` when it was made for the same PDF, Docling and options."""
    key = layout_key(pdf)
    if use_cache and (found := load_layout(path, key)):
        return found
    blocks, page_count = layout(pdf)
    save_layout(path, key, blocks, page_count)
    return blocks, page_count


def put_formulas(blocks: list[Block], found: dict[str, list[formulas.Part]]) -> list[Block]:
    """The blocks with the LaTeX of their formulas. A formula block with several rows becomes several blocks: the
    accepted ones as LaTeX, the others and the text between them as pdftotext reads them."""
    out = []
    for b in blocks:
        parts = found.get(formulas.name(b.page, b.box), []) if b.label == "formula" else []
        if any(p.ok for p in parts):
            out += [Block(b.page, "formula" if p.chars else "text", p.box, latex=p.latex if p.ok else "") for p in parts]
        else:
            out.append(b)
    return out


def measure_fonts(pdf: Path, blocks: list[Block]) -> float:
    """Fill `block.size` (the dominant font size inside each box) and return the body size of the book:
    the size most of its plain (not bold) text is set in."""
    body: Counter = Counter()
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    with pymupdf.open(pdf) as doc:
        for number, page in enumerate(doc, start=1):
            here = by_page.get(number, [])
            sizes = [Counter() for _ in here]
            spans = (s for blk in page.get_text("dict")["blocks"] for line in blk.get("lines", []) for s in line["spans"])
            for span in spans:
                n = sum(not c.isspace() for c in span["text"])
                if not n:
                    continue
                size = round(span["size"])
                if not ("Bold" in span["font"] or span["flags"] & 16):
                    body[size] += n
                x, y = (span["bbox"][0] + span["bbox"][2]) / 2, (span["bbox"][1] + span["bbox"][3]) / 2
                for k, b in enumerate(here):
                    if b.box[0] <= x <= b.box[2] and b.box[1] <= y <= b.box[3]:
                        sizes[k][size] += n
            for b, counter in zip(here, sizes):
                if counter:
                    b.size = float(counter.most_common(1)[0][0])
    return float(body.most_common(1)[0][0]) if body else 0.0


def chapter_min_size(headings: list[dict], body: float) -> float:
    """The smallest size a chapter title can have in this book.

    Chapter titles are the largest titles that come up at least three times (a book has several
    chapters); the cover and decorations come up once. Lesson titles can be nearly as big
    (24 against 26), so the limit sits just under it.
    """
    common = Counter(h["size"] for h in headings if not h.get("box") and h["size"] >= body * SECTION_RATIO)
    sizes = [size for size, n in common.items() if n >= 3]
    return CHAPTER_SHARE * max(sizes) if sizes else body * CHAPTER_RATIO


def looks_like_title(text: str) -> bool:
    """Short, mostly letters, and not ending like a sentence or a lead-in ("پاسخ:")."""
    letters = len(LETTER.findall(text))
    if letters < 2 or len(text.split()) > MAX_HEADING_WORDS or len(text) > 100:
        return False
    if text[-1] in ".:؛،?؟!":
        return False
    return letters >= 0.5 * len(re.sub(r"\s", "", text))  # not a formula, an ISBN...


def heading_level(heading: dict, body: float, chapter_min: float) -> int | None:
    """Level of a heading, or None when it is not one after all."""
    text = heading["text"]
    if not looks_like_title(text):
        return None
    if heading.get("box") or BOX_TITLE.match(squash(text)):
        return BOX
    # The labels and the section numbers of the book decide before the size: the physics book
    # sets "1ـ 1 بار الکتریکی" smaller than its body text.
    if CHAPTER_LABEL.match(text):
        return CHAPTER
    if SECTION_LABEL.match(text) or SECTION_NUMBER.match(text):
        return SECTION
    if not heading["size"] or not body:
        return SUBSECTION  # no size known: a heading all the same
    ratio = heading["size"] / body
    if ratio < MIN_RATIO:
        return None
    if heading["size"] >= chapter_min:
        return CHAPTER
    if ratio >= SECTION_RATIO:
        return SECTION
    return SUBSECTION


# --- from blocks to the book files --------------------------------------------------------------


def _overlap(a: tuple, b: tuple) -> float:
    """Share of box `b` covered by box `a`."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (b[2] - b[0]) * (b[3] - b[1])
    return max(w, 0) * max(h, 0) / area if area > 0 else 0.0


def frames(blocks: list[Block]) -> set[int]:
    """Indexes of container blocks (pictures, tables) that hold other blocks: their text is read in those.

    Without table structure Docling gives a table and, separately, the text of its cells; a picture
    can be a frame drawn around a paragraph. Reading both would put the text in the book twice.
    """
    found = set()
    for i, outer in enumerate(blocks):
        if outer.label not in CONTAINERS:
            continue
        if any(
            j != i and b.page == outer.page and b.label not in CONTAINERS and _overlap(outer.box, b.box) > FRAME_OVERLAP
            for j, b in enumerate(blocks)
        ):
            found.add(i)
    return found


def _printed(blocks: list[Block]) -> dict[int, str]:
    """Printed page number of a page: a header or footer that is only a number."""
    found = {}
    for b in blocks:
        text = clean(repair(b.text))
        if b.label in MARGINS and re.fullmatch(f"[{DIGITS}]{{1,4}}", text):
            found.setdefault(b.page, text)
    return found


def build(blocks: list[Block], page_count: int, body: float = 0.0) -> dict:
    """Pages (all their text) and items (paragraphs and headings with their levels) of a book.

    `body` is the body font size of the book (`measure_fonts`); the levels come from it.
    """
    skip = frames(blocks)
    tables = [b for b in blocks if b.label == "table"]
    pages = {n: [] for n in range(1, page_count + 1)}  # all text, for pages.json
    items = {n: [] for n in range(1, page_count + 1)}  # what goes into book.md
    toc = {b.page for b in blocks if b.label == CONTENTS}
    for i, b in enumerate(blocks):
        if i in skip:
            continue
        text = f"${b.latex}$" if b.latex else clean(repair(b.text))
        if not text:
            continue
        pages[b.page].append(text)
        if b.label in MARGINS or b.page in toc:
            continue  # running headers, page numbers and the contents pages are not book text
        if len(re.findall(f"[{LETTERS}{DIGITS}A-Za-z]", text)) < MIN_CONTENT:
            continue  # signs of a figure, a loose mark
        in_table = any(t.page == b.page and _overlap(t.box, b.box) > 0.5 for t in tables)
        if BOX_TITLE.match(squash(text)) and not in_table:
            items[b.page].append({"level": None, "size": b.size, "box": True, "text": text})
        elif (b.label in HEADINGS and not in_table) or _big_short_text(b, text, body):
            items[b.page].append({"level": None, "size": b.size, "text": text})
        else:
            items[b.page].append({"text": text})
    for page_items in items.values():
        _merge_labels(page_items)
    _set_levels(items, body)
    _rank_levels(items)
    _mark_left_out(items)
    return {
        "pages": [{"page": n, "text": "\n\n".join(pages[n])} for n in pages],
        "items": items,
        "toc_pages": sorted(toc),
        "printed": _printed(blocks),
        "formulas": {"found": sum(b.label == "formula" for b in blocks), "as_latex": sum(bool(b.latex) for b in blocks)},
    }


def _big_short_text(b: Block, text: str, body: float) -> bool:
    """A title Docling did not call one: a decorated chapter title it took for a picture, for example."""
    return bool(body) and not b.latex and b.size >= body * SECTION_RATIO and looks_like_title(text)


def _is_label(item: dict) -> bool:
    return "level" in item and bool(LABEL_ONLY.match(_without_marks(item["text"])))


def _without_marks(text: str) -> str:
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("M")).split())


def _merge_labels(page_items: list[dict]) -> None:
    """'فصل ۲' and its title 'حواس' (in either order) become one heading 'فصل ۲ حواس'.

    The title is the heading just after the label or, when there is none, just before it.
    """
    i = 0
    while i < len(page_items):
        if not _is_label(page_items[i]):
            i += 1
            continue
        label = _without_marks(page_items[i]["text"])
        for j in (i + 1, i - 1):
            if 0 <= j < len(page_items) and "level" in page_items[j] and not _is_label(page_items[j]):
                title = page_items[j]
                if len(title["text"].split()) <= MAX_TITLE_WORDS:
                    size = max(page_items[i]["size"], title["size"])
                    page_items[i] = {"level": None, "size": size, "text": f"{label} {title['text']}"}
                    del page_items[j]
                    i = min(i, j)
                    break
        i += 1


def _set_levels(items: dict[int, list[dict]], body: float) -> None:
    """Level of every heading from its font size; one too small to be a heading becomes text."""
    headings = [i for page in items.values() for i in page if "level" in i]
    chapter_min = chapter_min_size(headings, body)
    for page in items.values():
        for i in page:
            if "level" not in i:
                continue
            level = heading_level(i, body, chapter_min)
            i.pop("size")
            i.pop("box", None)
            if level is None:
                del i["level"]
            else:
                i["level"] = level


def _rank_levels(items: dict[int, list[dict]]) -> None:
    """The levels used (say 1, 3, 4) -> 1, 2, 3: no level is skipped in book.md."""
    used = sorted({i["level"] for page in items.values() for i in page if "level" in i})
    rank = {level: min(n, 6) for n, level in enumerate(used, start=1)}
    for page in items.values():
        for i in page:
            if "level" in i:
                i["level"] = rank[i["level"]]


def _mark_left_out(items: dict[int, list[dict]]) -> None:
    """Mark what is not a lesson (D69): everything before the first chapter (cover, imprint, the list of
    authors, the preface) and the reference sections. The first chapter is the first heading of the top
    level; a book without one keeps all its front pages."""
    ordered = [i for n in sorted(items) for i in items[n]]
    if any(i.get("level") == 1 for i in ordered):
        for i in ordered:
            if i.get("level") == 1:
                break
            i["left_out"] = "front"
    inside: int | None = None  # level of the reference heading we are in
    for i in ordered:
        if "level" in i and "left_out" not in i:
            if inside is not None and i["level"] <= inside:
                inside = None
            if inside is None and LEFT_OUT_TITLE.match(squash(i["text"]).rstrip(":")):
                inside = i["level"]
        if inside is not None:
            i["left_out"] = "references"


def left_out(book: dict) -> dict[str, list[int]]:
    """The pages of what book.md leaves out, by reason (for structure.json)."""
    found: dict[str, set[int]] = {}
    for n, page_items in book["items"].items():
        for i in page_items:
            if "left_out" in i:
                found.setdefault(i["left_out"], set()).add(n)
    return {why: sorted(pages) for why, pages in found.items()}


def render(book: dict) -> str:
    out = []
    for page in book["pages"]:
        n = page["page"]
        kept = [i for i in book["items"][n] if "left_out" not in i]
        if n in book["toc_pages"] or not kept:
            continue
        out.append(page_marker(n, book["printed"].get(n)))
        for i in kept:
            out.append(heading_line(i["level"], i["text"]) if "level" in i else i["text"])
    return "\n\n".join(out) + "\n"


def outline(book: dict) -> list[dict]:
    return [
        {"page": n, "level": i["level"], "text": i["text"]}
        for n, page_items in book["items"].items()
        if n not in book["toc_pages"]
        for i in page_items
        if "level" in i and "left_out" not in i
    ]


# --- the command --------------------------------------------------------------------------------


def reader_versions() -> dict:
    first_line = subprocess.run([pdftotext(), "-v"], capture_output=True)
    about = (first_line.stdout + first_line.stderr).decode("utf-8", "replace").strip().splitlines()
    return {"docling": docling_version(), "pdftotext": about[0] if about else "?"}


def read_book(pdf: Path, layout_cache: Path | None = None, use_cache: bool = True) -> dict:
    """Health check, layout, text: the whole book as `build` returns it.

    With `layout_cache` (a layout.json path) Docling runs only when the cache is missing or stale."""
    pdf = Path(pdf)
    # A scan has no text layer: refuse it before the slow layout model runs.
    errors, _ = page_problems(run_pdftotext(pdf))
    if errors:
        raise ValueError(f"{pdf.name}: " + "; ".join(errors))
    blocks, page_count = cached_layout(pdf, layout_cache, use_cache) if layout_cache else layout(pdf)
    warnings = []
    boxes = [(b.page, b.box) for b in blocks if b.label == "formula"]
    if layout_cache and boxes:
        found, warnings = formulas.read_formulas(pdf, layout_key(pdf)["pdf_sha256"], boxes, layout_cache.with_name("formulas.json"))
        blocks = put_formulas(blocks, found)
    read_blocks(pdf, blocks)
    body = measure_fonts(pdf, blocks)
    return {**build(blocks, page_count, body), "warnings": warnings}


def convert(pdf: Path, title: str | None = None, use_cache: bool = True) -> Path:
    """Read one book and write pages.json, book.md and structure.json. Returns the book folder.

    `title` is the name of the book, entered by the admin (D64); the file name when there is none."""
    pdf = Path(pdf)
    out_dir = BOOKS / book_id(pdf)
    book = read_book(pdf, out_dir / "layout.json", use_cache)
    _, warnings = page_problems([p["text"] for p in book["pages"]])
    headings = outline(book)
    reader = reader_versions()
    out_dir.mkdir(parents=True, exist_ok=True)
    pages_json = {"analysis_version": ANALYSIS_VERSION, "reader": reader, "warnings": warnings, "pages": book["pages"]}
    (out_dir / "pages.json").write_text(json.dumps(pages_json, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "book.md").write_text(render(book), encoding="utf-8")
    structure = {
        "title": (title or "").strip() or pdf.stem,
        "source": pdf.name,
        "reader": reader,
        "warnings": heading_problems(len(book["pages"]), len(headings)) + book["warnings"],
        "formulas": book["formulas"],
        "toc_pages": book["toc_pages"],
        "left_out": left_out(book),  # not lessons, not in book.md (D69)
        "outline": headings,
    }
    (out_dir / "structure.json").write_text(json.dumps(structure, ensure_ascii=False, indent=1), encoding="utf-8")
    levels = Counter(h["level"] for h in headings)
    print(f"{pdf.name}: {len(book['pages'])} pages, headings per level {dict(sorted(levels.items()))} -> {out_dir}")
    for warning in warnings + structure["warnings"]:
        print(f"   WARNING {warning}")
    return out_dir


def titles_beside(pdf: Path) -> dict[str, str]:
    """{file name without .pdf: book title} from a titles.json in the folder of the PDF, if there is one."""
    path = pdf.parent / "titles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--no-cache"]
    if not args:
        print("usage: python -m app.ingest.pdf [--no-cache] <book.pdf> [<book.pdf> ...]   (titles: titles.json beside the PDFs)")
        return 1
    use_cache = "--no-cache" not in sys.argv[1:]  # --no-cache: run Docling even when layout.json is current
    failed = 0
    for arg in args:
        try:
            convert(Path(arg), titles_beside(Path(arg)).get(Path(arg).stem), use_cache)
        except ValueError as error:  # a scan, for example: the other books go on
            print(error)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
