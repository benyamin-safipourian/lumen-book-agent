"""The questions of the students in SQLite (D85): the daily limit of a user, the path of each question, what it cost.

Kept KEEP_DAYS and then deleted (the owner's choice): the text belongs to the student. Every API process shares the file,
so the limit is checked and the question is noted in one step (BEGIN IMMEDIATE).
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.dbutil import enable_wal

KEEP_DAYS = 30
LONGEST = timedelta(minutes=5)  # no answer takes this long: a question still open after it was cut off by a restart of ours
IRAN = timezone(timedelta(hours=3, minutes=30))  # the day of a student starts at midnight there; no summer time since 2022
# shortcut: one price for all rows, of gapgpt-deepseek-v4.1-flash on 2026-12-25; keep the price in the row when the model changes
PRICE_IN, PRICE_OUT = 0.14, 0.55  # dollars per million tokens
SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    trace_id TEXT PRIMARY KEY, day TEXT NOT NULL, at TEXT NOT NULL, user_id TEXT, book_id TEXT NOT NULL, question TEXT NOT NULL,
    status INTEGER, kind TEXT, ms INTEGER, tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, answer TEXT, path TEXT);
CREATE INDEX IF NOT EXISTS questions_by_day ON questions(day);
CREATE INDEX IF NOT EXISTS questions_by_user ON questions(user_id, day);
PRAGMA user_version = 1;
"""


class TooMany(Exception):
    """The user has asked all the questions of today."""


def _now() -> datetime:
    return datetime.now(IRAN)


class QuestionStore:
    def __init__(self, path: Path, per_day: int = 30):
        self.path, self.per_day = Path(path), per_day  # per_day: for one user; 0 = no limit

    def _con(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)  # we begin and commit ourselves
        if not con.execute("PRAGMA user_version").fetchone()[0]:
            enable_wal(con)
            con.executescript(SCHEMA)
        return con

    def _forget(self, con: sqlite3.Connection) -> None:
        con.execute("DELETE FROM questions WHERE day < ?", ((_now() - timedelta(days=KEEP_DAYS)).date().isoformat(),))

    def start(self, trace_id: str, user_id: str | None, book_id: str, question: str) -> None:
        """Note a question before the LLM is called; TooMany when the user has none left today. A question that failed on
        our side does not count; one the student walked away from does (it cost the same). Without a user_id there is no limit."""
        now = _now()
        with closing(self._con()) as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                self._forget(con)
                if user_id and self.per_day and con.execute(
                    "SELECT count(*) FROM questions WHERE user_id = ? AND day = ? AND (status IN (200, 499) OR (status IS NULL AND at > ?))",
                    (user_id, now.date().isoformat(), (now - LONGEST).isoformat(timespec="seconds"))).fetchone()[0] >= self.per_day:
                    raise TooMany(user_id)
                con.execute("INSERT INTO questions (trace_id, day, at, user_id, book_id, question) VALUES (?, ?, ?, ?, ?, ?)",
                            (trace_id, now.date().isoformat(), now.isoformat(timespec="seconds"), user_id, book_id, question))
            finally:
                con.execute("COMMIT")

    def finish(self, trace_id: str, status: int, kind: str | None, ms: int, answer: str | None, path: dict) -> None:
        """`path`: {"queries": [...], "sources": [...], "steps": [...]}, what the agent did."""
        tokens = [sum(step[k] for step in path["steps"]) for k in ("in", "out")]
        with closing(self._con()) as con:
            con.execute("UPDATE questions SET status = ?, kind = ?, ms = ?, tokens_in = ?, tokens_out = ?, answer = ?, path = ? WHERE trace_id = ?",
                        (status, kind, ms, *tokens, answer, json.dumps(path, ensure_ascii=False), trace_id))

    def latest(self, limit: int = 50, user_id: str | None = None, trace_id: str | None = None) -> list[dict]:
        with closing(self._con()) as con:
            self._forget(con)
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM questions WHERE (? IS NULL OR user_id = ?) AND (? IS NULL OR trace_id = ?) ORDER BY rowid DESC LIMIT ?",
                               (user_id, user_id, trace_id, trace_id, limit)).fetchall()
        return [{**row, "path": json.loads(row["path"] or "null")} for row in map(dict, rows)]

    def usage(self) -> list[dict]:
        """Questions, tokens and dollars of the last KEEP_DAYS for each user and book, the dearest first."""
        with closing(self._con()) as con:
            self._forget(con)
            rows = con.execute("SELECT user_id, book_id, count(*), sum(tokens_in), sum(tokens_out) FROM questions GROUP BY user_id, book_id").fetchall()
        found = [{"user_id": user, "book_id": book, "questions": n, "tokens_in": i, "tokens_out": o,
                  "dollars": round((i * PRICE_IN + o * PRICE_OUT) / 1e6, 6)} for user, book, n, i, o in rows]
        return sorted(found, key=lambda row: -row["dollars"])
