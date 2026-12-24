"""The index command (app/search/index.py) and the hand-search script (scripts/search.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

import app.search.index as index
from tests.search.helpers import MARKDOWN, make_book

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def library(tmp_path, monkeypatch):
    """data/books with one good book, the database in a temp folder."""
    books = tmp_path / "data" / "books"
    make_book(tmp_path / "data", "b1")
    monkeypatch.setattr(index, "BOOKS", books)
    monkeypatch.setenv("LUMEN_DB", str(tmp_path / "lumen.db"))
    return books


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["index", *args])
    return index.main()


def test_index_loads_every_book_and_skips_the_unchanged(library, monkeypatch, capsys):
    assert run(monkeypatch) == 0
    assert "b1: loaded" in capsys.readouterr().out
    assert run(monkeypatch) == 0
    assert "b1: unchanged" in capsys.readouterr().out
    assert run(monkeypatch, "--force", "b1") == 0
    assert "b1: loaded" in capsys.readouterr().out


def test_index_refuses_an_unknown_option(library, monkeypatch, capsys):
    assert run(monkeypatch, "--forse") == 2
    out = capsys.readouterr().out
    assert "unknown option" in out and "usage" in out
    assert not (library.parent.parent / "lumen.db").exists()  # nothing was loaded


def test_index_reports_a_stale_book_and_goes_on(library, monkeypatch, capsys):
    (library / "b1" / "book.md").write_text(MARKDOWN + "\nمتن تازه.\n", encoding="utf-8")
    make_book(library.parent, "b2")
    assert run(monkeypatch) == 1  # b1 is stale, b2 is fine
    out = capsys.readouterr().out
    assert "b1:" in out and "out of date" in out and "b2: loaded" in out


def test_index_explains_a_missing_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(index, "BOOKS", tmp_path / "nothing")
    assert run(monkeypatch) == 1
    assert "not found" in capsys.readouterr().out


def search_script():
    spec = importlib.util.spec_from_file_location("search_script", ROOT / "scripts" / "search.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_search_script_prints_hits_and_explains_a_missing_book(library, monkeypatch, capsys):
    assert run(monkeypatch) == 0
    capsys.readouterr()
    script = search_script()
    monkeypatch.setattr(sys, "argv", ["search", "b1", "حلزون گوش", "-k", "2"])
    assert script.main() == 0
    out = capsys.readouterr().out
    assert "hits" in out and "گفتار ۳ شنوایی" in out
    monkeypatch.setattr(sys, "argv", ["search", "nope", "حلزون"])
    assert script.main() == 1
    assert "app.search.index" in capsys.readouterr().out
