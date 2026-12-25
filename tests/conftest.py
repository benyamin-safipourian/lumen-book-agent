import pytest


@pytest.fixture(autouse=True)
def no_real_questions(tmp_path, monkeypatch):
    """An API made in a test must not write into data/questions.db."""
    monkeypatch.setenv("QUESTIONS_DB", str(tmp_path / "questions.db"))
