"""Build everything from the books in SAMPLE/ on a fresh clone.

Usage:
    uv sync
    uv run python scripts/setup.py

The tokenizer (models/e5-small/tokenizer.json) and the sample books are in git.
Only .env (the secret API key) is not: copy it by hand. This script checks the
tokenizer (downloads it again if it is missing) and runs the whole pipeline:
app.ingest.pdf (Docling + pdftotext, D61) -> app.ingest.chunker -> app.search.index (the search database).
It needs `uv sync` and Xpdf's pdftotext. Docling's result is cached per book (D65): the first run takes a few
minutes per book, a run after that about half a minute in all. Safe to run again.
"""

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingest.chunker import TOKENIZER_FILE  # noqa: E402

URL = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/tokenizer.json"
MIN_SIZE = 10_000_000  # the real file is 17 MB; a smaller one is an error page


def tokenizer() -> bool:
    if TOKENIZER_FILE.exists() and TOKENIZER_FILE.stat().st_size > MIN_SIZE:
        print(f"tokenizer: ok ({TOKENIZER_FILE.relative_to(ROOT)})")
        return True
    print(f"tokenizer: missing, downloading {URL}")
    TOKENIZER_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(URL, TOKENIZER_FILE)
    except OSError as error:
        print(f"tokenizer: download failed ({error}). Download it by hand to {TOKENIZER_FILE}")
        return False
    if TOKENIZER_FILE.stat().st_size < MIN_SIZE:
        TOKENIZER_FILE.unlink()
        print("tokenizer: the download is too small (an error page?), removed")
        return False
    return True


def main() -> int:
    if not tokenizer():
        return 1
    books = sorted((ROOT / "SAMPLE").glob("*.pdf"))
    if not books:
        print("no books in SAMPLE/")
        return 1
    print(f"sample books: {len(books)} ({', '.join(p.stem for p in books)})")
    pdfs = [str(p.relative_to(ROOT)) for p in books]
    for step in (["-m", "app.ingest.pdf", *pdfs], ["-m", "app.ingest.chunker"], ["-m", "app.search.index"]):
        print(f"\n$ python {' '.join(step[:2])} ...")
        if subprocess.run([sys.executable, *step], cwd=ROOT).returncode:
            return 1
    print("\ndone: data/books/<book>/{pages.json,book.md,structure.json,chunks.json} and data/lumen.db")
    return 0


if __name__ == "__main__":
    sys.exit(main())
