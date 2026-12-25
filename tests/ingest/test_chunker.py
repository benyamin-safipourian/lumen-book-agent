"""Chunker (D47-D50): rules checked with a word counter instead of the tokenizer.

With count = number of words, "core 10, overlap 3" means 10 and 3 words, which
makes the expected chunks easy to write down.
"""

import json
import re
import sys

import pytest

from app.ingest.chunker import Chunker, Config, parse_book

CONFIG = Config(core_tokens=10, overlap_tokens=3, max_tokens=100, path_tokens=30)


def words(text: str) -> int:
    return len(text.split())


def chunker(**kw) -> Chunker:
    return Chunker(words, Config(**{**vars(CONFIG), **kw}))


def sentence(n: int, tag: str = "w") -> str:
    """A sentence of n words ending with a full stop."""
    return " ".join(f"{tag}{i}" for i in range(n - 1)) + f" {tag}end."


def md(*parts: str) -> str:
    return "<!-- page 1 -->\n\n" + "\n\n".join(parts) + "\n"


def run(markdown: str, **kw) -> list[dict]:
    return chunker(**kw).chunk_book(markdown, "b")


# --- reading book.md ----------------------------------------------------------


def test_blank_line_in_the_middle_of_a_sentence_is_not_a_paragraph_break():
    section = parse_book(md("# فصل", "گیرنده\u200cهای مکانیکی،\n\nشیمیایی و نوری."))[0]
    assert "\n\n" not in section.text
    assert section.text == "گیرنده\u200cهای مکانیکی، شیمیایی و نوری."


def test_blank_line_after_a_full_stop_is_a_paragraph_break():
    section = parse_book(md("# فصل", "جمله اول.\n\nجمله دوم."))[0]
    assert section.text == "جمله اول.\n\nجمله دوم."


def test_numbered_question_and_caption_start_a_paragraph():
    section = parse_book(md("# تمرین", "1 معادله را حل کنید.\n2 ریشه را بیابید.\nشکل 1 نمودار تابع"))[0]
    assert section.text.split("\n\n") == ["1 معادله را حل کنید.", "2 ریشه را بیابید.", "شکل 1 نمودار تابع"]


def test_number_in_the_middle_of_a_sentence_is_not_a_new_paragraph():
    section = parse_book(md("# فصل", "دما برابر است با\n25 درجه."))[0]
    assert "\n\n" not in section.text


def test_sections_follow_the_headings_and_pages_are_tracked():
    text = "<!-- page 3 -->\n\n# الف\n\nمتن اول.\n\n<!-- page 4 -->\n\n## ب\n\nمتن دوم.\n"
    first, second = parse_book(text)
    assert first.path == ["الف"] and second.path == ["الف", "ب"]
    assert first.page_at(0) == 3 and second.page_at(0) == 4


def test_heading_without_text_has_no_section():
    assert [s.path for s in parse_book(md("# الف", "## ب", "متن."))] == [["الف", "ب"]]


# --- cutting -----------------------------------------------------------------


def test_small_section_is_one_chunk_and_has_no_overlap():
    chunks = run(md("# الف", "یک دو سه."))
    assert len(chunks) == 1
    assert chunks[0]["text"] == chunks[0]["core"] == "یک دو سه."


def test_sentences_fill_a_chunk_and_the_next_sentence_goes_whole_to_the_next_chunk():
    text = md("# الف", f"{sentence(4, 'a')} {sentence(4, 'b')} {sentence(4, 'c')}")
    cores = [c["core"] for c in run(text)]
    # 4 + 4 fit in 10 words, the third sentence does not: it is not cut.
    assert cores == [f"{sentence(4, 'a')} {sentence(4, 'b')}", sentence(4, "c")]


def test_paragraph_that_does_not_fit_is_filled_with_its_first_sentences():
    text = md("# الف", sentence(6, "a"), f"{sentence(3, 'b')} {sentence(3, 'c')} {sentence(3, 'd')}")
    cores = [c["core"] for c in run(text)]
    assert cores[0] == f"{sentence(6, 'a')}\n\n{sentence(3, 'b')}"
    assert cores[1] == f"{sentence(3, 'c')} {sentence(3, 'd')}"


def test_sentence_longer_than_a_chunk_is_cut_into_words():
    cores = [c["core"] for c in run(md("# الف", sentence(25)))]
    assert [words(c) for c in cores] == [10, 10, 5]
    assert " ".join(cores) == sentence(25)


def test_decimal_point_and_ellipsis_do_not_end_a_sentence():
    text = md("# الف", "مقدار 3.5 گرم است ... و بیشتر. جمله بعد.")
    section = parse_book(text)[0]
    sentences = chunker().sentences(section.text, 0, len(section.text))
    assert [section.text[s:e] for s, e in sentences] == ["مقدار 3.5 گرم است ... و بیشتر.", "جمله بعد."]


def test_numbered_questions_are_cut_only_between_questions():
    items = [f"{n} " + sentence(4, f"q{n}") for n in range(1, 6)]  # 5 words each
    cores = [c["core"] for c in run(md("# تمرین", "\n".join(items)))]
    assert cores == [f"{items[0]}\n\n{items[1]}", f"{items[2]}\n\n{items[3]}", items[4]]


# --- overlap -----------------------------------------------------------------


def test_overlap_is_whole_sentences_from_the_neighbours_and_inside_the_section():
    s = [sentence(3, t) for t in "abcdefgh"]  # 3 words each, core 10 words = 3 sentences
    chunks = run(md("# الف", " ".join(s)))
    assert [c["core"] for c in chunks] == [" ".join(s[0:3]), " ".join(s[3:6]), " ".join(s[6:8])]
    first, middle, last = chunks
    assert first["text"] == first["core"] + " " + s[3]  # nothing on its left
    assert middle["text"] == s[2] + " " + middle["core"] + " " + s[6]
    assert last["text"] == s[5] + " " + last["core"]  # nothing on its right


def test_no_overlap_across_a_heading():
    text = md("# الف", sentence(4, "a"), "# ب", sentence(4, "b"))
    first, second = run(text)
    assert first["text"] == first["core"] and second["text"] == second["core"]
    assert "b0" not in first["text"] and "a0" not in second["text"]


def test_overlap_longer_than_the_limit_goes_down_to_words():
    big = sentence(9, "a")  # a 9-word sentence, limit is 3
    chunks = run(md("# الف", f"{big} {sentence(6, 'b')}"))
    assert len(chunks) == 2
    tail = chunks[1]["text"][: chunks[1]["text"].find(chunks[1]["core"])]
    assert tail.split() == big.split()[-3:]


# --- the whole text ----------------------------------------------------------


def test_the_cores_cover_the_whole_text_in_order():
    paragraphs = [" ".join(sentence(n, f"p{n}{k}") for k in range(3)) for n in (5, 9, 14, 3, 12)]
    markdown = md("# الف", *paragraphs, "## ب", *paragraphs)
    chunks = run(markdown)
    for section in {c["section"] for c in chunks}:
        joined = " ".join(c["core"] for c in chunks if c["section"] == section)
        assert re.sub(r"\s+", " ", joined) == re.sub(r"\s+", " ", " ".join(paragraphs))


def test_path_pages_and_ids():
    text = "<!-- page 7 -->\n\n# فصل ۲\n\n## گفتار ۱\n\n" + sentence(8, "a") + "\n\n<!-- page 8 -->\n\n" + sentence(8, "b") + "\n"
    chunks = run(text)
    assert all(c["path"] == ["فصل ۲", "گفتار ۱"] for c in chunks)
    assert chunks[0]["search_text"].startswith("فصل ۲ › گفتار ۱\n")
    assert sorted({p for c in chunks for p in c["pages"]}) == [7, 8]
    assert [c["id"] for c in chunks] == [f"b:0:{i}" for i in range(len(chunks))]


def test_long_path_drops_the_biggest_headings_first():
    c = chunker(path_tokens=4)
    assert c.path_text(["فصل یک دو سه", "گفتار الف", "ب"]) == "گفتار الف › ب"


def test_total_size_stays_under_the_limit_by_shortening_the_overlap():
    text = md("# " + " ".join("عنوان" for _ in range(5)), *[sentence(9, f"s{k}") for k in range(30)])
    roomy = run(text, path_tokens=6, max_tokens=100)
    tight = run(text, path_tokens=6, max_tokens=18)  # path 5 + core 9 + overlaps 3 + 3 = 20 does not fit
    assert max(c["tokens"] for c in roomy) == 20
    assert max(c["tokens"] for c in tight) <= 18
    assert all(not c["oversized"] for c in tight)


def test_same_input_same_chunks():
    text = md("# الف", *[sentence(7, f"s{k}") for k in range(20)])
    assert run(text) == run(text)


def test_sibling_headings_that_skip_a_level_do_not_nest():
    # A book can have # and ## and then only #### (no ###): two #### are siblings.
    text = md("# فصل", "## بخش", "#### مثال ۱", "متن یک.", "#### تمرین ۱", "متن دو.")
    assert [s.path for s in parse_book(text)] == [["فصل", "بخش", "مثال ۱"], ["فصل", "بخش", "تمرین ۱"]]


# --- review fixes (D49-D51) ----------------------------------------------------


def question(n: int) -> str:
    return f"{n} الف b{n} c{n} d{n}. ب e{n} f{n} g{n}."  # two sentences, 8 words


def test_question_with_two_sentences_is_never_cut_between_them():
    items = "\n".join(question(n) for n in range(1, 5))
    cores = [c["core"] for c in run(md("# تمرین", items), core_tokens=14)]
    assert all(core.count("الف") == core.count("ب e") for core in cores)  # both halves, or neither
    assert [core.count("الف") for core in cores] == [1, 1, 1, 1]


def test_question_bigger_than_a_chunk_is_still_split():
    cores = [c["core"] for c in run(md("# تمرین", "1 " + sentence(30)), core_tokens=10)]
    assert len(cores) == 4


def test_options_stay_with_their_question():
    section = parse_book(md("# تمرین", "1 صورت سؤال چیست؟\n\nالف) گزینه اول.\n\nب) گزینه دوم."))[0]
    assert section.text.split("\n\n") == ["1 صورت سؤال چیست؟ الف) گزینه اول. ب) گزینه دوم."]


def test_overlap_fills_with_sentences_when_the_last_paragraph_is_tiny():
    # The core ends with a one-word caption; the sentence before it must still be used.
    text = md("# الف", sentence(9, "a") + " " + sentence(2, "b"), "کپشن.", sentence(9, "c"))
    first, second = run(text, core_tokens=12, overlap_tokens=5)
    assert second["text"].startswith(sentence(2, "b"))  # sentence(2) + the caption = 3 words, 2 more fit
    assert words(second["text"][: second["core_start"]]) == 3


def test_a_run_without_spaces_longer_than_a_chunk_is_split_and_flagged():
    letters = Chunker(len, Config(core_tokens=10, overlap_tokens=0, max_tokens=40, path_tokens=0))  # 1 token = 1 character
    chunks = letters.chunk_book(md("# الف", "اول " + "x" * 60 + " آخر"), "b")
    flagged = [c for c in chunks if c["hard_split"]]
    assert flagged and all(c["tokens"] <= 40 for c in chunks)
    assert "".join(c["core"].replace(" ", "") for c in chunks) == "اول" + "x" * 60 + "آخر"


def test_oversized_chunk_is_flagged_not_silent():
    fits = Chunker(words, Config(core_tokens=3, overlap_tokens=0, max_tokens=4, path_tokens=1))
    assert not fits.chunk_book(md("# الف", "یک دو سه."), "b")[0]["oversized"]
    # a counter that adds 5 to everything: the 3 words and the path can no longer fit in 4
    too_big = Chunker(lambda t: words(t) + 5, Config(core_tokens=3, overlap_tokens=0, max_tokens=4, path_tokens=0))
    assert too_big.chunk_book(md("# الف", "یک دو سه."), "b")[0]["oversized"]


@pytest.mark.parametrize("kw", [dict(core_tokens=0), dict(overlap_tokens=-1), dict(core_tokens=500, max_tokens=505)])
def test_config_must_make_sense(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_core_offsets_point_at_the_core_even_when_it_repeats_in_the_overlap():
    text = md("# الف", "تکرار. تکرار. تکرار. تکرار.")
    for c in run(text, core_tokens=1, overlap_tokens=1):
        assert c["text"][c["core_start"] : c["core_end"]] == c["core"]


def test_page_markers_and_headings_written_by_the_pdf_reader_are_read_back():
    from app.ingest.pdf import Block, build, render

    blocks = []
    for n in range(1, 4):
        blocks += [
            Block(n, "section_header", (10, 10, 100, 30), "فصل ۲", 24),
            Block(n, "section_header", (10, 40, 100, 60), "حواس", 28),
            Block(n, "text", (10, 70, 100, 90), f"متن صفحه {n}.", 14),
        ]
    markdown = render(build(blocks, 3, 14.0))
    sections = parse_book(markdown)
    assert sections[0].path == ["فصل ۲ حواس"]
    chunks = Chunker(words).chunk_book(markdown, "b")
    assert sorted({p for c in chunks for p in c["pages"]}) == [1, 2, 3]


def test_chunks_json_knows_which_book_md_it_came_from(tmp_path):
    from app.ingest.chunker import CHUNKER_VERSION, chunks_are_current, source_hash

    markdown = md("# الف", "متن.")
    (tmp_path / "book.md").write_text(markdown, encoding="utf-8")
    assert not chunks_are_current(tmp_path)  # no chunks.json yet
    data = {"chunker_version": CHUNKER_VERSION, "config": vars(Config()), "source_sha256": source_hash(markdown)}
    (tmp_path / "chunks.json").write_text(json.dumps(data), encoding="utf-8")
    assert chunks_are_current(tmp_path)
    (tmp_path / "book.md").write_text(markdown + "\nتغییر.", encoding="utf-8")
    assert not chunks_are_current(tmp_path)
    data["chunker_version"] = CHUNKER_VERSION - 1
    (tmp_path / "book.md").write_text(markdown, encoding="utf-8")
    (tmp_path / "chunks.json").write_text(json.dumps(data), encoding="utf-8")
    assert not chunks_are_current(tmp_path)


# --- the command line ----------------------------------------------------------


def test_command_line_explains_a_missing_tokenizer(tmp_path, monkeypatch, capsys):
    import app.ingest.chunker as module

    monkeypatch.setattr(module, "TOKENIZER_FILE", tmp_path / "missing.json")
    monkeypatch.setattr(sys, "argv", ["chunker"])
    assert module.main() == 1
    assert "tokenizer not found" in capsys.readouterr().out


def test_command_line_survives_a_book_without_chunks_and_a_missing_book(tmp_path, monkeypatch, capsys):
    import app.ingest.chunker as module

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    books = tmp_path / "books"
    (books / "empty").mkdir(parents=True)
    (books / "empty" / "book.md").write_text("<!-- page 1 -->\n\n# only a heading\n", encoding="utf-8")
    monkeypatch.setattr(module, "TOKENIZER_FILE", tmp_path / "tokenizer.json")
    monkeypatch.setattr(module, "BOOKS", books)
    monkeypatch.setattr(module, "token_counter", lambda: words)
    monkeypatch.setattr(sys, "argv", ["chunker", "empty", "nothere"])
    assert module.main() == 1  # the missing book is an error, the empty one is not
    out = capsys.readouterr().out
    assert "empty: 0 chunks" in out and "nothere" in out and "Traceback" not in out
    assert json.loads((books / "empty" / "chunks.json").read_text(encoding="utf-8"))["chunks"] == []


def test_a_formula_is_never_cut():
    formula = r"$R = \frac{V + 1}{I + 2}$"  # 7 words
    text = " ".join(f"a{i}" if i % 9 else formula for i in range(40))
    cores = [c["core"] for c in run(md("# الف", text))]
    assert " ".join(cores) == text and all(core.count("$") == 2 * core.count(formula) for core in cores)
