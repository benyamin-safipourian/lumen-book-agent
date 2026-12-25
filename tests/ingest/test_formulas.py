"""The formulas of a book (app/ingest/formulas.py, D86) without the model: what is accepted, what the picture
shows, and that no fault of the model costs the book."""

import json
import subprocess

import pytest

from app.ingest import formulas
from app.ingest.formulas import Char, Part, around, is_latex, same_characters, split_note, take_apart, whole
from app.ingest.pdf import Block, build, put_formulas, render


def line(text, x=100.0, y=50.0):
    """Characters of 5 x 10 points side by side; a space is a gap of one character."""
    return [Char(c, (x + i * 5, y, x + (i + 1) * 5, y + 10), 10, y + 10) for i, c in enumerate(text) if c != " "]


def text_of(chars):
    return "".join(c.c for c in chars)


@pytest.mark.parametrize(
    "latex, chars, same",
    [
        (r"R_{eq}=\frac{R_{1}R_{2}}{R_{1}+R_{2}}", "eq=R1R2R1+R2R", True),
        (r"E=9/0\times10^{9}", "E=9/0×109", True),
        (r"E=9/0\times10^{9}", "E=۹/۰*۱۰۹", True),  # Persian digits; a star for the sign
        (r"E=9/0\times10^{6}", "E=9/0×109", False),  # a wrong exponent
        (r"\frac{q}{r_{2}}", "qr22", False),  # a lost exponent
        (r"N\frac{\Delta\Phi}{\Delta t}", "−N∆Φ∆t", False),  # a lost minus
        (r"-N\frac{\Delta\Phi}{\Delta t}", "−N∆Φ∆t", True),
        (r"V=600\times10^{3}", "V=6/00×103", False),  # a lost decimal sign
        (r"V=3,5\,V", "V=3.5V", False),
        (r"F=2/0\,N\cdot m", "F=2/0N.m", True),
        (r"I=\frac{V^{\circ}}{R}", "I=VR", False),  # an invented degree
        (r"R_{1}+\ldots+R_{n}", "R1++Rn", True),  # the dots are a drawing here
        (r"R_{1}+\cdots+R_{n}", "R1+…+Rn", True),
        (r"Mg+Fe_{2}O_{3}\rightarrow\ldots+\ldots", "Mg+Fe2O3.....+.....", True),  # blanks to fill in
        (r"\begin{aligned}U=1\\U=2\end{aligned}", "U=1U=2", True),
        (r"P_{\text{مصرفي}}=\sin\theta", "Pمصرفی=sinθ", True),  # Arabic yeh; a function is letters
        (r"FeO\xrightarrow{\Delta}Fe", "FeOFe", True),  # the heat triangle is a drawing in the book
        (r"\mathcal{E}=IR", "=IR", True),  # so is the script E of some books
        (r"\mathcal{E}=IRV", "=IR", False),
        (r"H_{\gamma}O", "", False),  # the formula is a picture: nothing to check it with
    ],
)
def test_the_letters_digits_and_signs_must_be_the_ones_of_the_pdf(latex, chars, same):
    assert same_characters(latex, chars) is same


def test_latex_that_cannot_be_shown_is_refused():
    assert is_latex(r"\frac{1}{R_{1}}")
    assert not is_latex(r"1^{2}^{3}")
    assert not is_latex(r"\frac{1}{R_{1}")
    assert not is_latex("a$b")


def test_the_number_beside_a_formula_is_not_part_of_it():
    formula, note = split_note(line("P=IV") + line("(۲ــ۸)", x=300))
    assert text_of(formula) == "P=IV"
    assert around(note)[0] == 300
    # A product far to the right belongs to the reaction: it has Latin letters.
    formula, note = split_note(line("FeO+C") + line("CO", x=300))
    assert len(formula) == 7 and not note


def test_a_box_that_cuts_a_letter_grows_to_the_whole_word():
    chars = line("Eav=N")  # 100 to 125
    assert whole((112, 49, 125, 61), chars)[0] == 100
    assert whole((112, 70, 125, 80), chars)[0] == 112  # another line
    # The lower half of a denominator was cut off; the sentence below, cut in the same way, stays out.
    assert whole((100, 30, 200, 55), line("4m"))[3] == 60
    assert whole((100, 30, 200, 55), line("پس"))[3] == 55


def test_a_block_is_taken_apart_into_its_rows():
    block = (100.0, 40.0, 300.0, 110.0)
    first, sentence, second = line("F=8N"), line("پروتون از رابطه", y=70), line("F=40N", y=90)
    parts = take_apart(block, first + sentence + second + line("متن بعدی", y=130))
    assert [text_of(chars) for _, chars, _ in parts] == ["F=8N", "پروتونازرابطه", "F=40N"]
    cuts = [cut for _, _, cut in parts]
    assert cuts[1] is None  # the model never sees the sentence
    assert cuts[0][3] <= 70 and cuts[2][1] >= 80  # nor a slice of it above or below a formula


def test_a_fraction_is_one_row_and_a_drawing_has_none():
    fraction = line("V", x=130, y=40) + line("P=", y=50) + line("R", x=130, y=60)
    assert len(take_apart((100, 40, 200, 70), fraction)) == 1
    apart = line("1", x=130, y=40) + line("R=2", x=130, y=60)  # a gap, but only one "="
    assert len(take_apart((100, 40, 200, 70), apart)) == 1
    assert take_apart((100, 40, 200, 70), []) == []


def test_reactions_one_under_the_other_are_two_rows():
    reactions = line("Fe+2HClFeCl2+H2") + line("Ti+MgCl2TiCl2+Mg", y=80)
    assert [text_of(chars) for _, chars, _ in take_apart((100, 40, 300, 95), reactions)] == ["Fe+2HClFeCl2+H2", "Ti+MgCl2TiCl2+Mg"]


# --- reading a PDF ---------------------------------------------------------------------------------


@pytest.fixture
def book(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "I = 12 V", fontsize=20)
    page.insert_text((72, 200), "P = 16 W", fontsize=20)
    doc.save(tmp_path / "b.pdf")
    return tmp_path / "b.pdf", [(1, (70.0, 80.0, 160.0, 106.0)), (1, (70.0, 180.0, 160.0, 206.0))]


KEY = {"pdf_sha256": "x", "model": formulas.MODEL.name, "recipe": formulas.RECIPE}


def test_every_formula_is_saved_and_read_once(book, tmp_path):
    path, boxes = book
    cache, answers, pictures = tmp_path / "formulas.json", iter(["I=1\n2V", "P=7W", "P=61W"]), []

    def read(image, patches):
        pictures.append((image, patches))
        return next(answers)

    formulas.read_all(str(path), boxes[:1], cache, KEY, read)
    formulas.read_all(str(path), boxes, cache, KEY, read)  # goes on: the first one is not read again
    found = formulas.load_cache(cache, KEY)
    assert [[p.latex for p in parts] for parts in found.values()] == [["I=1 2V"], ["P=61W"]]  # no line break
    assert [patches for _, patches in pictures] == [4, 4, 8]  # closer, because "P=7W" is not what the PDF has
    assert all(p.ok for parts in found.values() for p in parts)  # the check does not see the order
    image = pictures[0][0]
    assert image.width > 200 and image.convert("L").getextrema()[0] < 60  # black on white, 4 pixels a point
    assert formulas.load_cache(cache, {**KEY, "pdf_sha256": "another"}) == {}


@pytest.mark.parametrize(
    "fault, says",
    [
        (subprocess.TimeoutExpired("x", 1), "too slow"),
        (subprocess.CalledProcessError(-9, "x"), "-9"),
        (OSError("no"), "OSError"),
    ],
)
def test_a_fault_of_the_model_costs_only_the_formulas(book, tmp_path, monkeypatch, fault, says):
    path, boxes = book
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(formulas, "MODEL", model)

    def run(*args, **kwargs):  # one formula was saved before it stopped
        job = json.loads(kwargs["input"])
        formulas.save_cache(tmp_path / "formulas.json", job["key"], {formulas.name(*boxes[0]): [Part(boxes[0][1], "I=12V", "I=12V")]})
        raise fault

    monkeypatch.setattr(subprocess, "run", run)
    found, warnings = formulas.read_formulas(path, "x", boxes, tmp_path / "formulas.json")
    assert len(found) == 1
    assert warnings[0].startswith("1 of 2 formulas were not read") and says in warnings[0]


def test_without_the_model_the_book_is_read_as_before(book, tmp_path, monkeypatch):
    monkeypatch.setattr(formulas, "MODEL", tmp_path / "missing")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("the model was started"))
    found, warnings = formulas.read_formulas(book[0], "x", book[1], tmp_path / "formulas.json")
    assert found == {} and "2 of 2" in warnings[0] and "README" in warnings[0]


# --- into the book -----------------------------------------------------------------------------------


def test_an_accepted_formula_replaces_the_loose_letters():
    one, two = (10.0, 10.0, 200.0, 30.0), (10.0, 40.0, 200.0, 60.0)
    found = {
        formulas.name(1, one): [
            Part((10, 10, 90, 30), r"P=\frac{V^{2}}{R}", "P=V2R"),
            Part((150, 10, 200, 30)),  # its number
            Part((10, 25, 90, 30), "I=2", "I=3"),  # refused
        ],
        formulas.name(1, two): [Part(two, "I=2", "I=3")],
    }
    blocks = put_formulas([Block(1, "formula", one), Block(1, "formula", two, "I = 3"), Block(1, "text", two, "متن")], found)
    assert [(b.label, b.latex) for b in blocks] == [("formula", r"P=\frac{V^{2}}{R}"), ("text", ""), ("formula", ""), ("formula", ""), ("text", "")]
    blocks[1].text, blocks[2].text = "(2-8)", "I = 3"  # pdftotext reads these boxes
    book = build(blocks, 1)
    assert book["formulas"] == {"found": 3, "as_latex": 1}
    text = render(book)
    assert r"$P=\frac{V^{2}}{R}$" in text and "(2-8)" in text and "I=2" not in text


def test_a_large_formula_is_not_a_heading():
    blocks = [Block(1, "text", (0, 0, 9, 9), "متن ساده", 10), Block(1, "formula", (0, 20, 9, 29), latex=r"\Delta V=\frac{\Delta U}{q}", size=30)]
    assert all("level" not in item for item in build(blocks, 1, body=10)["items"][1])
