"""Shared by the search, index and dev UI tests: a small book on disk, like app.ingest.chunker writes it."""

import json

from app.ingest.chunker import Chunker, Config, chunks_file

MARKDOWN = """<!-- page 5 -->

# فصل ۲ حواس

## گفتار ۱ گیرنده‌های حسی

این آن‌ها پیام را به مغز می‌فرستند.

<!-- page 6 -->

## گفتار ۲ بینایی

چشم نور را دریافت می‌کند. جانوران چشم‌های مرکب دارند. شبکیه پرتوها را به پیام عصبی تبدیل می‌کند.

## گفتار ۳ شنوایی

گوش صدا را می‌شنود. حلزون گوش پیام صدا را می‌فرستد.
"""


def words(text: str) -> int:
    return len(text.split())


def make_book(root, book_id="b1", markdown=MARKDOWN, config=None):
    """data/books/<book_id>/ with book.md and chunks.json, like app.ingest.chunker writes them."""
    book_dir = root / "books" / book_id
    book_dir.mkdir(parents=True)
    (book_dir / "book.md").write_text(markdown, encoding="utf-8")
    config = config or Config()
    chunks = Chunker(words, config).chunk_book(markdown, book_id)
    (book_dir / "chunks.json").write_text(json.dumps(chunks_file(markdown, chunks, config)), encoding="utf-8")
    return book_dir
