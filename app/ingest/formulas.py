"""The formulas of a book as LaTeX, read by a model that sees: Granite Docling V2 500M, on this CPU (D86).

pdftotext gives a formula as loose letters ("eq ( )( / ) /k / 36 12 36 12"): the fraction bars, the indices
and the order are lost. Docling already says where the formulas are (label "formula"). For each one:

    0. its rows are taken apart: Docling often gives two formulas and the sentence between them as one block
    1. a picture of it is cut out of the page
    2. every digit in the picture is painted over with a Latin one, because the model never learned Persian
       digits (3 of 20 formulas right with them, 14 of 20 without). The PDF says where each digit is
    3. the model writes the formula as LaTeX
    4. the LaTeX is used only when its letters, digits and signs are the ones the PDF has at that place
       (`same_characters`); if not, the model looks once more, closer; if that fails too, the book keeps
       the text it had

The check does not see places: an exponent written as an index passes it.

The model runs in a process of its own (`python -m app.ingest.formulas`), so its 3 GB of RAM are free again when
the book is read. What it wrote is kept in data/books/<id>/formulas.json after every formula: a run that was
stopped goes on where it was, and a change of the check needs no new run. Whatever goes wrong here (no model,
too little memory, too slow) costs only the formulas, never the book.

Needs the model in models/granite-docling-v2-500m (README, "Formulas"). 10 to 20 s a formula.
"""

import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MODEL = Path(os.environ.get("FORMULA_MODEL", "models/granite-docling-v2-500m"))
# Raise when the picture, the prompt or the settings of the model change: every formulas.json is then stale.
RECIPE = 2
SCALE = 4  # pixels per PDF point
MARGIN = 4  # PDF points around the formula
PATCHES = (4, 8)  # how closely the model looks: 10 s, then 17 s when the first answer fails the check
MAX_NEW_TOKENS = 600
THREADS = min(8, os.cpu_count() or 1)
START_SECONDS, FORMULA_SECONDS = 300, 120  # more than this for loading and for each formula: something hangs

Box = tuple[float, float, float, float]  # left, top, right, bottom in PDF points, top-left origin


@dataclass
class Char:
    c: str
    box: Box
    size: float  # font size in points
    base: float  # the line it stands on


@dataclass
class Part:
    """One row of a formula block, or the text beside or between the formulas (then latex and chars are "")."""

    box: Box
    latex: str = ""  # as the model wrote it
    chars: str = ""  # what the PDF has there, in any order

    @property
    def ok(self) -> bool:
        return same_characters(self.latex, self.chars) and is_latex(self.latex)


# --- the check ----------------------------------------------------------------------------------

# Written with letters in LaTeX and in the book.
FUNCTIONS = {"sin", "cos", "tan", "cot", "log", "ln", "lim", "max", "min", "exp"}
SIGNS = {"times": "\u00d7", "ell": "l", "pm": "\u00b1", "cdot": ".", "circ": "\u00b0"}
# Compared besides letters and digits: a lost minus is a wrong formula, and so is a lost decimal sign (6/00 -> 600).
COMPARED_SIGNS = set("+-=\u00d7\u00b1/.,\u00b0")
PERSIAN_LETTERS = str.maketrans({"\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9"})
SAME = {**PERSIAN_LETTERS, **str.maketrans({"\u2212": "-", "\u2013": "-", "\u2206": "\u0394", "\u2130": "E", "*": "\u00d7",
                                         "\u066b": "/", "\u00b7": ".", "\u22c5": ".", "\u02da": "\u00b0", "\u00ba": "\u00b0"})}


def _command(match: re.Match) -> str:
    """The letters or the sign that a LaTeX command stands for; "" for one that only shapes (\\frac, \\left)."""
    name = match[1]
    if name in FUNCTIONS:
        return name
    if name in SIGNS:
        return SIGNS[name]
    greek = name.removeprefix("var")
    try:
        return unicodedata.lookup(f"GREEK {'CAPITAL' if greek[0].isupper() else 'SMALL'} LETTER {greek.upper()}")
    except KeyError:
        return ""


def _characters(text: str) -> Counter:
    text = unicodedata.normalize("NFKC", text.translate(SAME)).translate(SAME)
    text = re.sub(r"\.{3,}", "", text)  # "..." is typed or drawn, and a blank to fill in has any number of dots
    return Counter(str(unicodedata.digit(c)) if c.isdigit() else c for c in text if c.isalnum() or c in COMPARED_SIGNS)


def latex_characters(latex: str) -> Counter:
    latex = re.sub(r"\\[\\,;:!]", " ", latex)  # a new line, a small space
    latex = re.sub(r"\\(?:begin|end)\{\w+\*?\}(?:\{[lcr|]*\})?", " ", latex)
    return _characters(re.sub(r"\\([A-Za-z]+)", _command, latex))


# What a book may draw instead of typing it: a script letter, the triangle (heat) over a reaction arrow.
DRAWN = re.compile(r"\\mathcal\{([A-Z])\}|\\xrightarrow\{\s*(?:\\Delta|\\triangle)\s*\}")


def same_characters(latex: str, chars: str) -> bool:
    """Does the LaTeX have exactly the letters, digits and signs that the PDF has there? Not where they stand."""
    found, written = _characters(chars), latex_characters(latex)
    drawn = Counter(m[1] or "\u0394" for m in DRAWN.finditer(latex))
    return bool(found) and not found - written and not written - found - drawn


def is_latex(latex: str) -> bool:
    """Can it be shown? The model sometimes writes two exponents in a row or leaves a brace open."""
    from latex2mathml.converter import convert

    try:
        convert(latex)
    except Exception:  # each fault has its own exception class
        return False
    return latex.count("{") == latex.count("}") and "$" not in latex


# --- the picture of a formula -------------------------------------------------------------------


def page_chars(page) -> list[Char]:
    """Every visible character of a pdfium page and where it stands."""
    import ctypes

    import pypdfium2.raw as raw

    left, _, _, top = page.get_cropbox()
    text, found = page.get_textpage(), []
    for i in range(text.count_chars()):
        c = chr(raw.FPDFText_GetUnicode(text.raw, i))
        if c.isspace() or not c.isprintable():
            continue
        x0, y0, x1, y1 = text.get_charbox(i)
        matrix, x, y = raw.FS_MATRIX(), ctypes.c_double(), ctypes.c_double()
        raw.FPDFText_GetMatrix(text.raw, i, matrix)
        raw.FPDFText_GetCharOrigin(text.raw, i, x, y)
        size = raw.FPDFText_GetFontSize(text.raw, i) * (abs(matrix.d) or 1)
        found.append(Char(c, (x0 - left, top - y1, x1 - left, top - y0), size, top - y.value))
    return found


def is_persian(c: Char) -> bool:
    return "\u0600" <= c.c <= "\u06ff" and c.c.isalpha()


def whole(box: Box, chars: list[Char]) -> Box:
    """The box, made larger for the letters that Docling's box cut off ("ℰav =" began in the middle of the v,
    a denominator lost its lower half). A cut Persian letter belongs to the sentence above or below."""
    left, top, right, bottom = box
    for c in chars:
        _, t, _, b = c.box
        if left <= c.box[0] and c.box[2] <= right and not is_persian(c) and min(b, box[3]) - max(t, box[1]) > (b - t) / 3:
            top, bottom = min(top, t), max(bottom, b)
    line = [c for c in chars if top <= (c.box[1] + c.box[3]) / 2 <= bottom]
    grown = True
    while grown:
        grown = False
        for c in line:
            near = 0.3 * c.size
            if c.box[0] < left <= c.box[2] + near:
                left, grown = c.box[0], True
            if c.box[2] > right >= c.box[0] - near:
                right, grown = c.box[2], True
    return left, top, right, bottom


def is_text(chars: list[Char]) -> bool:
    """A sentence, not a formula: mostly Persian letters."""
    return sum(map(is_persian, chars)) > len(chars) / 2


def rows(chars: list[Char]) -> list[list[Char]]:
    """The rows of a block, from the top. A fraction stays whole: two rows are two formulas only when both have
    a "=" (the "=" of a fraction stands between its halves and closes the gap) or both begin at the same place
    on the left, like reactions one under the other."""
    bands, end = [], None
    for c in sorted(chars, key=lambda c: c.box[1]):
        if end is None or c.box[1] - end > 0.3 * c.size:
            bands.append([])
        bands[-1].append(c)
        end = max(c.box[3], end or c.box[3])
    found = []
    for band in bands:
        before = found[-1] if found else None
        two = before and (
            all(any(c.c == "=" for c in part) for part in (before, band))
            or abs(around(before)[0] - around(band)[0]) < band[0].size / 2 and min(len(before), len(band)) > 5
        )
        if before is None or two or is_text(before) or is_text(band):
            found.append(band)
        else:
            before.extend(band)
    return found


def split_note(chars: list[Char]) -> tuple[list[Char], list[Char]]:
    """(the formula, the text beside it): "(3-4)" or "(ideal solenoid)", far from the formula and without
    a Latin letter or a sign. The model does not write it, so it is not compared; the book keeps it."""
    groups, end = [], None
    for c in sorted(chars, key=lambda c: c.box[0]):
        if end is None or c.box[0] - end > 2 * c.size:
            groups.append([])
        groups[-1].append(c)
        end = max(c.box[2], end or c.box[2])
    is_formula = [any(c.c in "=+<>" or c.c.isascii() and c.c.isalpha() or "GREEK" in unicodedata.name(c.c, "") for c in g) for g in groups]
    if not any(is_formula):
        return sum(groups, []), []
    first, last = is_formula.index(True), len(groups) - 1 - is_formula[::-1].index(True)
    return sum(groups[first : last + 1], []), sum(groups[:first] + groups[last + 1 :], [])


def around(chars: list[Char]) -> Box:
    boxes = [c.box for c in chars]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def picture(page_image, chars: list[Char], box: Box):
    """The part of the page in `box`, with Latin digits."""
    import pymupdf
    from PIL import ImageDraw, ImageFont

    image = page_image.copy()
    draw = ImageDraw.Draw(image)
    font_file = pymupdf.Font("tiro").buffer  # Nimbus Roman, inside PyMuPDF: the same on every system
    for c in chars:
        if not c.c.isdigit():
            continue
        l, t, r, b = (round(v * SCALE) for v in c.box)
        behind = max(image.crop((l - 3, t - 3, r + 4, b + 4)).getcolors(1 << 16))[1]
        draw.rectangle((l - 1, t - 1, r + 1, b + 1), fill=behind)
        font = ImageFont.truetype(io.BytesIO(font_file), max(8, round(c.size * SCALE)))
        middle = (c.box[0] + c.box[2]) / 2 * SCALE
        draw.text((middle, c.base * SCALE), str(unicodedata.digit(c.c)), font=font, fill="black", anchor="ms")
    return image.crop([int(max(0, v) * SCALE) for v in box])


def take_apart(box: Box, chars: list[Char]) -> list[tuple[Box, list[Char], Box | None]]:
    """The parts of a formula block from the top: (their box, their characters, the box to cut out for the
    model, or None for a part that is text). The cut is wider than the letters: a sign can be a drawing."""
    left, top, right, bottom = whole(box, chars)
    inside = [c for c in chars if left - 1 <= c.box[0] and c.box[2] <= right + 1 and top - 3 <= c.box[1] and c.box[3] <= bottom + 3]
    found, bands = [], rows(inside)
    for k, band in enumerate(bands):
        if is_text(band):
            found.append((around(band), band, None))
            continue
        formula, note = split_note(band)
        l, t, r, b = around(formula)
        cut = (
            l - MARGIN if any(c.box[0] < l for c in note) else min(l, left) - MARGIN,
            (around(bands[k - 1])[3] + t) / 2 if k else min(t, top) - MARGIN,
            r + MARGIN if any(c.box[0] > l for c in note) else max(r, right) + MARGIN,
            (around(bands[k + 1])[1] + b) / 2 if k + 1 < len(bands) else max(b, bottom) + MARGIN,
        )
        found.append((around(formula), formula, cut))
        if note:
            found.append((around(note), note, None))
    return found


# --- the model (its own process) ----------------------------------------------------------------


def load_model():
    """(picture, patches) -> LaTeX. float32: bfloat16 is far slower on a CPU without AVX-512."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(THREADS)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).eval()

    def read(image, patches: int) -> str:
        content = [{"type": "image", "image": image}, {"type": "text", "text": "<doclang> [<formula>]"}]
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"max_patches": patches},
        )
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    return read


def read_all(pdf: str, boxes: list[tuple[int, Box]], cache: Path, key: dict, read=None) -> None:
    """Read the formulas that are not in the cache yet, and save after each one."""
    import pypdfium2 as pdfium

    done = load_cache(cache, key)
    todo = [(page, box) for page, box in boxes if name(page, box) not in done]
    read = read or load_model()
    number, image, chars = 0, None, []
    doc = pdfium.PdfDocument(pdf)
    for page, box in sorted(todo):
        if page != number:
            pdf_page = doc[page - 1]
            number, image, chars = page, pdf_page.render(scale=SCALE).to_pil().convert("RGB"), page_chars(pdf_page)
        parts = []
        for part_box, inside, cut in take_apart(box, chars):
            part = Part(part_box)
            if cut:
                part.chars, small = "".join(c.c for c in inside), picture(image, inside, cut)
                for patches in PATCHES:
                    # On one line ($...$ never holds a line break) and with Persian letters, like the rest of the book.
                    part.latex = " ".join(read(small, patches).split()).translate(PERSIAN_LETTERS)
                    if part.ok:
                        break
            parts.append(part)
        done[name(page, box)] = parts
        save_cache(cache, key, done)


# --- the cache ----------------------------------------------------------------------------------


def name(page: int, box: Box) -> str:
    return f"{page}:" + ",".join(f"{v:.1f}" for v in box)


def load_cache(path: Path, key: dict) -> dict[str, list[Part]]:
    """What was read before, or nothing when it was read from another PDF or in another way."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["key"] != key:
            return {}
        return {k: [Part(tuple(p["box"]), p["latex"], p["chars"]) for p in parts] for k, parts in data["formulas"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def save_cache(path: Path, key: dict, formulas: dict[str, list[Part]]) -> None:
    data = {"key": key, "formulas": {k: [vars(p) for p in parts] for k, parts in formulas.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # never a half written file, even when the process dies


# --- for app.ingest.pdf -------------------------------------------------------------------------


def read_formulas(pdf: Path, pdf_sha256: str, boxes: list[tuple[int, Box]], cache: Path) -> tuple[dict[str, list[Part]], list[str]]:
    """({name(page, box): parts}, warnings) for the formulas of a book. Never raises for the model's sake."""
    key = {"pdf_sha256": pdf_sha256, "model": MODEL.name, "recipe": RECIPE}
    missing = [b for b in boxes if name(*b) not in load_cache(cache, key)]
    problem = ""
    if missing and not (MODEL / "config.json").exists():
        problem = f"the model is not in {MODEL.as_posix()} (README, Formulas)"
    elif missing:
        job = json.dumps({"pdf": str(pdf), "cache": str(cache), "key": key, "boxes": boxes})
        try:
            subprocess.run([sys.executable, "-m", "app.ingest.formulas"], input=job.encode(), check=True,
                           env={**os.environ, "HF_HUB_OFFLINE": "1"}, timeout=START_SECONDS + FORMULA_SECONDS * len(missing))
        except subprocess.TimeoutExpired:
            problem = "the model was too slow"
        except (subprocess.CalledProcessError, OSError) as error:
            problem = f"the model stopped ({getattr(error, 'returncode', type(error).__name__)}; -9: too little memory)"
    found = load_cache(cache, key)
    left = sum(name(*b) not in found for b in boxes)
    return found, [f"{left} of {len(boxes)} formulas were not read: {problem or 'unknown'}"] if left else []


def main() -> int:
    job = json.loads(sys.stdin.buffer.read())
    started = time.time()
    boxes = [(page, tuple(box)) for page, box in job["boxes"]]
    read_all(job["pdf"], boxes, Path(job["cache"]), job["key"])
    print(f"formulas: {len(boxes)} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
