# lumen-book-agent

A study-assistant agent for the Persian textbooks of Khoshkhan Publishing (a course project of the lumen team, Iran University of Science and Technology).

A student asks a question about one specific book. The agent answers only from that book and names the source page.

> **First time in this repo?** Read this file, then the design notes: every decision D1-D60 with its reason, plus the implementation phases. The document is in Persian. A new decision is recorded as a row in the table of its section 2.

## Status

| Part | State | Decisions |
|---|---|---|
| PDF text extraction (`app/ingest/extract.py`) | done, tested | D36 |
| Layer 1 cleaning and layer 2 search tokens (`app/analysis/`) | done, tested | D39 to D45 |
| Book structure and `book.md` (`app/ingest/markdown.py`) | done, tested | D46 |
| Chunker (`app/ingest/chunker.py`) | done, tested. Open: parent-child retrieval and LLM context sentence | D47 to D51 |
| Search (BM25 in SQLite, `app/search/`) | done, tested. Swappable engine; Qdrant comes in phase 3 | D53 |
| Agent v0 (`app/agent/`): one search tool, up to 3 searches, answer with pages | done, tested with a fake LLM and tried on the real one. Slow: 25-45 s per LLM call from this machine | D56 |
| API (`app/api/`): chat, ingest (file or URL, background job), job status, delete, health; key `X-Internal-Key` | done, tested on a real book | D58, D59 |
| **LangGraph graph, Docker, server** | **next step** | sections 3, 5.5 |
| Agent loop, API, Docker | not started | sections 3, 5.4, 5.5 |

The phases and the acceptance gate of each phase are in section 7 of the design document.

## Data flow

```
SAMPLE/<book>.pdf
   |  app/ingest/extract.py       extraction: right-to-left order, ligatures, doubled letters (fake bold),
   v                      size and bold of every line
data/books/<book>/pages.json      clean text of each page   (layer 1: app/analysis/pipeline.clean)
   |
   |  app/ingest/markdown.py     headings from bold + size relative to the body text of the same book
   v
data/books/<book>/book.md         text with # headings and <!-- page N | printed M --> markers
data/books/<book>/structure.json  outline of headings (level, page, text)
   |
   |  app/ingest/chunker.py      chunk border = heading; paragraph > sentence > word inside a section;
   v                      350 tokens + 64 overlap each side, real tokenizer, whole text < 505
data/books/<book>/chunks.json     text, core, search_text (heading path + text), pages, tokens
   |
   |  app/search/index.py          chunks -> SQLite (data/lumen.db), one FTS5 table per book
   v                      BM25 tokens = heading path + core (no overlap), layer 2
search (app/search, BM25; the question goes through pipeline.query_tokens) -> agent
```

The two layers of text analysis (D39, D44):
- **Layer 1 (`clean`)**: the text that is stored and shown to the student. Unicode and punctuation normalisation that never changes the meaning.
- **Layer 2 (`search_tokens`)**: the BM25 tokens. Always applied on the output of layer 1 (`query_tokens(q) = search_tokens(clean(q))`), so that how a student types a word gives the same tokens as how the book writes it. Stemming uses shekar, but unifying alef/hamza/heh happens **after** stemming, because shekar's stemmer only accepts stems that are in its vocabulary.

## Layout

```
app/
  api/         main.py (FastAPI endpoints, D26), ingest.py (upload, URL, pipeline), jobs.py (job state in SQLite)
  agent/       agent.py (the loop), llm.py (the call of the LLM, openai library), config.py (.env), system_prompt.txt
  ingest/      PDF -> book: extract.py (PDF text), markdown.py (headings), chunker.py, book_format.py
  analysis/    text analysis: layer 1 clean, layer 2 search tokens
  search/      the search contract (base.py), BM25 in SQLite (sqlite_bm25.py), index.py (loads chunks)
  dev_ui/      a local page to try the search
scripts/       setup.py, search.py, check_llm.py; review/ = reports to look at a book by eye
tests/         mirrors app/: ingest/, analysis/, search/, dev_ui/ (+ test_books.py: whole-book checks)
SAMPLE/        the sample books (PDF)        models/   the tokenizer        data/   generated, not in git
```

## Running

**Fresh clone:** the books (`SAMPLE/`) and the tokenizer (`models/e5-small/`) are in git, so nothing has to be downloaded. Install `uv`, copy your `.env` by hand (the secret key is the only thing that is not in git), then:

```bash
uv sync
uv run python scripts/setup.py     # ingest -> book.md -> chunks -> search database, for every book in SAMPLE/ (about half a minute)
uv run pytest
```

The steps one by one:

```bash
uv sync                                              # Python 3.12 environment with uv
cp .env.example .env                                 # fill in the key yourself (.env is never committed)

uv run python -m app.ingest.extract SAMPLE/*.pdf             # pages.json
uv run python -m app.ingest.markdown SAMPLE/*.pdf           # book.md and structure.json
uv run python scripts/review/outline_check.py               # compare headings with the book's own contents page
uv run python -m app.ingest.chunker                         # chunks.json (needs the tokenizer file, see below)
uv run python -m app.search.index                           # load the chunks into data/lumen.db (SQLite, BM25)
uv run python scripts/search.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"   # try a question
uv run python scripts/ask.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"   # ask the agent (uses the LLM of .env)
INTERNAL_KEY=choose-a-key uv run uvicorn app.api.main:create_app --factory --port 8100   # the API; Swagger at /docs
uv run python -m app.dev_ui                          # a web page to try the search: http://127.0.0.1:8000
uv run pytest                                        # all tests (about 30 seconds)
```

Review scripts (output goes to `data/review/`):

| Script | What it does |
|---|---|
| `scripts/review/outline_check.py` | Headings found in each book and how many entries of its contents page they match. **The first thing to run for a new book** |
| `scripts/review/clean_report.py` | What each step of layer 1 changed, with samples |
| `scripts/review/make_text_review.py` | 5 random pages of each book for eyeball review |
| `python -m app.dev_ui` | A page in the browser to try the search: pick a book, type a question, see the chunks with the found words marked, the pages, the heading path and the tokens of the question. The button "از ایجنت بپرس" asks the agent (calls the LLM of `.env`, 30-60 s): the answer shows with [1] buttons that jump to the source chunk and its pages. Only listens on 127.0.0.1 (the books are copyrighted); development tool, not the product API |
| `scripts/check_llm.py` | Does the LLM key in `.env` work (standard library only; the key is never printed) |

The chunker counts tokens with the tokenizer of the embedding models (XLM-RoBERTa, shared by `multilingual-e5-small` and `BGE-M3`). It is `models/e5-small/tokenizer.json` (17 MB, MIT licence, committed).

`tests/test_books.py` needs the PDFs in `SAMPLE/` and is skipped without them. 

## Code rules that matter

- **Generic for any book.** The four sample PDFs are only for testing. There is no fixed font size or page number in the code; every rule is measured against the body text of the same book. The label words ("فصل", "گفتار", "درس") and the list of box titles (فعالیت, کاردرکلاس...) are at the top of `app/ingest/markdown.py` and can be changed for another publisher. Check every new rule on a book it was not tuned on.
- **Judge Persian text with tests, not by eye.** Half-spaces, invisible marks and Arabic letter forms cannot be seen in a terminal. In Python files write invisible characters (such as the half-space `U+200C`) as escapes (`"\u200c"`); some tools turn an escape into the invisible character itself.
- **Any change of `app/analysis` (layer 1 or layer 2) or of the chunker must raise `ANALYSIS_VERSION` (`app/analysis/pipeline.py`, currently 4) or `CHUNKER_VERSION`**, and the data must be rebuilt with `scripts/setup.py` (or ingest, markdown, chunker, then `python -m app.search.index`). The search index stores the tokens made by the old code while a question is analysed by the new one; raising the version makes `app.search.index` reload the books.
- **Handle shekar with care.** Its `WordSpacingNormalizer`, `VerbalSpacingNormalizer` and ya normalizer broke correct words ("یکی از", "در گذشته", "به‌یاد"), so they were dropped and a restricted version of our own in `app/analysis/filters.py` replaced them (D43). `tests/analysis/test_clean.py` locks these cases.
- **MathType symbols** (physics and chemistry formulas) are Private Use characters in the PDF. Their conversion table is `PUA_MAP` in `filters.py` (D41). A meaningful symbol is never dropped; the test `test_no_unknown_mathtype_symbols` fails when it meets a new one.
- **Fake bold.** Some books (physics) print a text twice on top of itself, so every letter comes out doubled. `ingest` removes a letter printed exactly on top of an equal letter (at most 0.3 pt apart; measured on the physics book only). Measure again for another publisher.

## The API

`INTERNAL_KEY=... uv run uvicorn app.api.main:create_app --factory --port 8100 --workers 2` (Swagger at `/docs`). Any number of worker processes works: a question is a thread waiting for the LLM, and the ingest jobs are shared through SQLite. Memory: an idle worker is about 130 MB; ingesting a 285-page book peaked at about 490 MB. Budget = workers x 130 MB + `MAX_INGEST_JOBS` x 490 MB. Every endpoint but `/health` needs the header `X-Internal-Key`; without `INTERNAL_KEY` set, everybody is refused.

| Endpoint | What |
|---|---|
| `POST /v1/chat` | `{book_id, question, history?, reader?}` -> `{answer_md, citations, case, trace_id}` |
| `POST /v1/books/{book_id}/ingest` | form field `file` (a PDF) or `url` -> `202 {job_id}`; the work runs in the background, one book at a time |
| `GET /v1/ingest-jobs/{job_id}` | `{status: queued/processing/done/failed, pages, error?}` |
| `DELETE /v1/books/{book_id}` | removes the book from the index and from the disk (`204`) |
| `GET /health` | `{status, books}` |

Settings (optional): `MAX_INGEST_JOBS` (books processed at the same time, in all the processes together; default 1), `JOBS_DB` (default `data/jobs.db`), `MAX_PDF_MB` (default 200), `LUMEN_DB`. A URL must be http(s) and point to a public address (no localhost, no inside network). A book id is letters, digits, `_` and `-`, never starting with `-`.

## A new book

`python -m app.ingest.extract` and `python -m app.ingest.markdown` check the book (`app/ingest/health.py`) and print `WARNING` lines, also kept in `pages.json` / `structure.json`:
a scan (no text layer) is refused; a warning says when the words look garbled, stretched with a repeated letter, written backwards, not Persian, or when there are too few headings. A book id is made from the file name (`The-Fourth-Industrial-Revolution.pdf` -> `The_Fourth_Industrial_Revolution_781ce4`). `SAMPLE/unseen/` is for books the rules were NOT tuned on: run the pipeline on them to see what breaks (not committed).

## Known problems (so nobody has to rediscover them)

- Formulas are scrambled in the PDF and stay that way for now (D9).
- In the physics book 6 equation numbers have reversed brackets, like `)3-3(`. Minor, not fixed.
- The line order in `pages.json` is the order of the PDF, so box titles sometimes come last on a page. Only `book.md` puts headings where they sit on the page; its body text still has the PDF order.
- The stemmer misses a few cases, recorded as `xfail` in `tests/analysis/test_tokens.py`: glued "بزرگتر" vs "بزرگ‌تر", "گیاهان" vs "گیاه", "معادلات" vs "معادله", "شیمیایی" vs "شیمی", "مسئله" vs "مساله". Dense search (phase 3) is expected to cover them.
- `ingest` does not report how many doubled letters it removed, so for a new publisher there is no way to tell whether the 0.3 pt limit was right.
- Chunks: the overlap is whole paragraphs, then whole sentences; it goes down to words (so it can start or end in the middle of a sentence) only when not even one sentence fits in 64 tokens. About 3% of the overlaps are under 16 tokens because the sentence before the border is long. Text after a box lands under the box heading because the end of a box is unknown. `kind=front/back` (cover, glossary) is not implemented.
- Three unseen books were tried (`SAMPLE/unseen/`): a book that stretches letters with a repeated "ت" (9% of the words, no headings found), a Persian translation whose running headers stay in the text (search for its title finds nothing useful), and a scan (needs OCR, not built). Only the first two are warned about, not fixed.
- Docling and Marker were not tried for building `book.md` (only `pymupdf4llm` was tried; it reversed the Persian word order and broke "لا", see D47).

## Security

- `.env` and API keys are never committed. Only `.env.example` (variable names, no values) is in the repo. Do not print the key value or put it in reports.
- The book PDFs in `SAMPLE/` are copyrighted (the tokenizer file is public and fine). While the repo is private they are committed on purpose (owner's decision) so every computer has them; `data/`, `models/` and `.env` are not. **Before the repo becomes public** the PDFs must be removed from the whole git history, not only ignored again: see the note in `.gitignore`.

## Working together

- Commit and push only with the owner's permission. So far all commits are local only.
- Decisions are taken step by step with the owner and recorded in the decision table. Do not pick between options silently.
