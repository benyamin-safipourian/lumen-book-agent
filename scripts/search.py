"""Try the search by hand.

Usage:
    uv run python scripts/search.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"
    uv run python scripts/search.py C111216 "سازش گیرنده" -k 3
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.search import BookNotLoaded, open_search  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("book")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=6)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        hits = open_search().search(args.book, args.question, args.k)
    except BookNotLoaded as error:
        print(error)
        return 1
    print(f"{len(hits)} hits in {1000 * (time.perf_counter() - started):.0f} ms")
    for rank, hit in enumerate(hits, start=1):
        print(f"\n#{rank}  score {hit.score:.2f}  pages {hit.pages}  {' › '.join(hit.path)}")
        print("   " + hit.core[:240].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
