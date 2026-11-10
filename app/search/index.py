"""Load the chunks of the books into the search index (SQLite).

Usage:
    uv run python -m app.search.index              # every book in data/books
    uv run python -m app.search.index C111216      # one book
    uv run python -m app.search.index --force      # reload even if nothing changed

The database is data/lumen.db, or LUMEN_DB. A book whose book.md, chunker and
text analysis are unchanged is skipped, so it is cheap to run again.

Run it again whenever app/analysis (layer 1 or 2) or the chunker changed: the
index keeps the tokens made by the old code, and a question is analysed by the
new one. Raising ANALYSIS_VERSION or CHUNKER_VERSION makes this command reload
the books by itself.
"""

import sys
from pathlib import Path

from app.search import db_path
from app.search.sqlite_bm25 import SqliteBM25

BOOKS = Path("data/books")
USAGE = "usage: python -m app.search.index [--force] [book_id ...]"


def main() -> int:
    flags = [a for a in sys.argv[1:] if a.startswith("-")]
    stems = [a for a in sys.argv[1:] if not a.startswith("-")]
    if set(flags) - {"--force"}:
        print(f"unknown option {sorted(set(flags) - {'--force'})}\n{USAGE}")
        return 2
    if not BOOKS.is_dir():
        print(f"{BOOKS} not found: run from the root of the repo, after scripts/setup.py")
        return 1
    stems = stems or sorted(p.name for p in BOOKS.iterdir() if (p / "chunks.json").exists())
    engine = SqliteBM25(db_path())
    failed = 0
    for stem in stems:
        try:
            print(f"{stem}: {engine.load_book(BOOKS / stem, force='--force' in flags)}")
        except (ValueError, OSError) as error:
            print(f"{stem}: {error}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
