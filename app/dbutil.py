"""SQLite helpers for files that many processes open at the same time."""

import sqlite3
import time


def enable_wal(con: sqlite3.Connection, tries: int = 200) -> None:
    """WAL lets readers and one writer work together. Switching a NEW file to WAL needs a moment alone with it,
    and the busy timeout does not wait for that, so two processes opening a fresh file may collide: try again."""
    for _ in range(tries):
        try:
            con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error):
                raise
            time.sleep(0.01)
    raise sqlite3.OperationalError("could not switch the database to WAL: it stayed locked")
