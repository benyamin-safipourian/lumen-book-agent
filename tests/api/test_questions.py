"""The record of the questions (app/api/questions.py): the limit of a day, the days it is kept, the costs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from app.api import questions as q
from app.api.questions import IRAN, KEEP_DAYS, QuestionStore, TooMany

NOW = datetime(2026, 12, 25, 23, 50, tzinfo=IRAN)
PATH = {"queries": ["x"], "sources": [], "steps": [{"in": 100, "out": 10}, {"in": 900, "out": 90}]}


@pytest.fixture
def clock(monkeypatch):
    now = [NOW]
    monkeypatch.setattr(q, "_now", lambda: now[0])
    return now


def test_a_new_day_starts_at_midnight_in_iran(tmp_path, clock):
    store = QuestionStore(tmp_path / "q.db", 1)
    store.start("a", "u", "b", "?")
    with pytest.raises(TooMany):
        store.start("b", "u", "b", "?")
    clock[0] += timedelta(minutes=11)
    store.start("c", "u", "b", "?")


def test_our_failures_do_not_count_but_leaving_does(tmp_path):
    store = QuestionStore(tmp_path / "q.db", 1)
    for i, status in enumerate((502, 503, 404)):
        store.start(str(i), "u", "b", "?")
        store.finish(str(i), status, None, 5, None, PATH)
    store.start("left", "u", "b", "?")
    store.finish("left", 499, None, 5, None, PATH)
    with pytest.raises(TooMany):
        store.start("more", "u", "b", "?")


def test_a_question_cut_off_by_a_restart_stops_counting(tmp_path, clock):
    clock[0] = NOW.replace(hour=12)
    store = QuestionStore(tmp_path / "q.db", 1)
    store.start("cut off", "u", "b", "?")  # and then the server dies: finish never comes
    clock[0] += timedelta(minutes=2)
    with pytest.raises(TooMany):  # it may still be on its way
        store.start("early", "u", "b", "?")
    clock[0] += timedelta(minutes=4)
    store.start("later", "u", "b", "?")


def test_the_limit_holds_when_everything_comes_at_once(tmp_path):
    def ask(i):
        try:
            QuestionStore(tmp_path / "q.db", 5).start(str(i), "u", "b", "?")  # its own store, like another process
            return 1
        except TooMany:
            return 0

    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(ask, range(40))) == 5


def test_zero_means_no_limit(tmp_path):
    store = QuestionStore(tmp_path / "q.db", 0)
    for i in range(40):
        store.start(str(i), "u", "b", "?")
    assert len(store.latest(200)) == 40


def test_questions_are_forgotten_after_30_days_even_when_nobody_asks(tmp_path, clock):
    store = QuestionStore(tmp_path / "q.db")
    store.start("old", "u", "b", "یک سؤال شخصی")
    clock[0] += timedelta(days=KEEP_DAYS)
    assert [r["trace_id"] for r in store.latest()] == ["old"]
    clock[0] += timedelta(days=1)
    assert store.latest() == [] and store.usage() == []


def test_usage_adds_up_for_each_user_and_book_the_dearest_first(tmp_path):
    store = QuestionStore(tmp_path / "q.db")
    for i, (user, book) in enumerate([("u1", "b1"), ("u2", "b1"), ("u2", "b1"), (None, "b2")]):
        store.start(str(i), user, book, "?")
        store.finish(str(i), 200, "in_book", 5, "x", PATH)
    rows = store.usage()
    assert [(r["user_id"], r["book_id"], r["questions"], r["tokens_in"], r["tokens_out"]) for r in rows][0] == ("u2", "b1", 2, 2000, 200)
    assert len(rows) == 3 and rows[0]["dollars"] == pytest.approx(2000 * 0.14 / 1e6 + 200 * 0.55 / 1e6)
