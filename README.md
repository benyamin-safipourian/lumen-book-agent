# lumen-book-agent

A study-assistant agent for the Persian textbooks of Khoshkhan Publishing (a course project of the lumen team, Iran University of Science and Technology).

A student asks a question about one specific book. The agent answers only from that book and names the source page.

![A question about a textbook, answered with page citations](docs/demo.png)

## Quick start

```bash
uv sync                            # Python 3.12 environment, Docling included (about 1 GB)
cp .env.example .env               # fill in GENERAL_API_KEY, DEEPSEEK_MODEL, base_url and INTERNAL_KEY yourself
uv run python scripts/setup.py     # read the sample books, chunk them, build the search index (a few minutes a book)
uv run python scripts/ask.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"   # ask the agent (uses the LLM of .env)
uv run python -m app.dev_ui        # a page to try the search: http://127.0.0.1:8000
```

It also needs Xpdf's `pdftotext`, not Poppler's (see Running). Docker, hybrid search, the API and the evaluation are described below.

## Status

| Part | State |
|---|---|
| Reading the PDF (`app/ingest/pdf.py`): Docling for blocks and heading levels, Xpdf `pdftotext` for the text | done, tested |
| Layer 1 cleaning and layer 2 search tokens (`app/analysis/`) | done, tested |
| Chunker (`app/ingest/chunker.py`) | done, tested. Open: parent-child retrieval and an LLM context sentence |
| Search (`app/search/`): BM25 in SQLite, or hybrid (BM25 + e5 vectors in Qdrant, fused by rank) | done, tested. Hybrid: Hit@6 0.85 -> 0.90 |
| Agent (`app/agent/`): three tools (search, ask back, off topic), up to 5 searches in 2 rounds, 120 s at most, answer with pages, streaming | done, tested with a fake LLM and tried on the real one. Slow: 10-70 s per answer, 95% of it the LLM |
| API (`app/api/`): chat (also streaming), ingest (file or URL, queued), job status, delete, health, usage and questions, `/admin` page; key `X-Internal-Key`, a daily limit per user | done, tested on a real book |
| Ingest worker (`app/worker.py`): takes the queued books from `data/jobs.db` and reads them | done, tested |
| Docker (`Dockerfile`, `docker-compose.yml`): one image, services `api` and `worker` sharing `./data`, plus `qdrant` and `embed` (TEI) | done, tried on a real book and a real question |
| Evaluation (`eval/`): 53 fixed questions with labelled right passages; search scores without any LLM | baseline taken (BM25: Hit@6 0.85, MRR 0.71) |
| LangGraph graph around the agent; deployment on a server | not started |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        PDF[Textbook PDF] --> API1[API: upload] --> Q[(Job queue)] --> W[Worker: Docling + pdftotext]
        W --> C[Clean and chunk]
    end
    C --> B[(SQLite FTS5: BM25)]
    C --> E[e5 embeddings] --> V[(Qdrant)]
    subgraph Ask
        S[Student question] --> A[Agent loop: LLM with tools]
        A -->|search_book| F[Rank fusion]
        A -->|ask_student / off_topic| R[Reply]
        F --> A
        A --> R2[Answer with page citations]
    end
    B --> F
    V --> F
```

## Data flow

```
SAMPLE/<book>.pdf
   |  app/ingest/pdf.py           Docling: blocks of each page in reading order (heading + level, paragraph,
   |                              box, caption, header/footer, contents); Granite Docling V2: the formulas as
   |                              LaTeX (formulas.py); Xpdf pdftotext: the text of each block;
   v                              small repairs (half-space, loose marks), then layer 1 (pipeline.clean)
data/books/<book>/pages.json      clean text of each page
data/books/<book>/book.md         text with # headings and <!-- page N | printed M --> markers
data/books/<book>/structure.json  outline of headings (level, page, text), contents pages
   |
   |  app/ingest/chunker.py      chunk border = heading; paragraph > sentence > word inside a section;
   v                      350 tokens + 64 overlap each side, real tokenizer, whole text < 505
data/books/<book>/chunks.json     text, core, search_text (heading path + text), pages, tokens
   |
   |  app/search/index.py          chunks -> SQLite (data/lumen.db), one FTS5 table per book
   v                      BM25 tokens = heading path + core (no overlap), layer 2
search (app/search, BM25; the question goes through pipeline.lexical_tokens, like the book) -> agent
```

The two layers of text analysis:
- **Layer 1 (`clean`)**: the text that is stored and shown to the student. Unicode and punctuation normalisation that never changes the meaning.
- **Layer 2 (`search_tokens`)**: the BM25 tokens. Always applied on the output of layer 1: `lexical_tokens(text) = search_tokens(clean(text))` is the one lexical pipeline that both the book text (indexing) and the question (search) go through, so that how a student types a word gives the same tokens as how the book writes it. Stemming uses shekar, but unifying alef/hamza/heh happens **after** stemming, because shekar's stemmer only accepts stems that are in its vocabulary.

## Layout

```
app/
  api/         main.py (FastAPI endpoints), ingest.py (upload, URL, pipeline), jobs.py (job state in SQLite)
  agent/       agent.py (the loop), llm.py (the call of the LLM, openai library), config.py (.env), system_prompt.txt
  ingest/      PDF -> book: pdf.py (Docling + pdftotext), formulas.py (LaTeX), chunker.py, book_format.py, health.py
  analysis/    text analysis: layer 1 clean, layer 2 search tokens
  search/      the search contract (base.py), BM25 in SQLite (sqlite_bm25.py), index.py (loads chunks)
  dev_ui/      a local page to try the search
  worker.py    the ingest worker (reads the queued books)
  dbutil.py    small SQLite helpers shared by the stores
eval/          fixed questions, run_eval.py and the baselines (results/)
scripts/       setup.py, search.py, ask.py, check_llm.py; review/ = reports to look at a book by eye
tests/         mirrors app/: ingest/, analysis/, search/, dev_ui/ (+ test_books.py: whole-book checks)
SAMPLE/        the sample books (PDF)        models/   the tokenizer        data/   generated, not in git
Dockerfile, docker-compose.yml   the image and its services (api, worker, qdrant, embed)
```

## Running

**Fresh clone:** the books (`SAMPLE/`) and the tokenizer (`models/e5-small/`) are in git. Install `uv`, copy your `.env` by hand (the secret key is the only thing that is not in git), then:

```bash
uv sync                            # with Docling (about 1 GB); its layout model downloads on the first book
uv run python scripts/setup.py     # read -> book.md -> chunks -> search database, for every book in SAMPLE/ (a few minutes a book)
uv run pytest
```

**With Docker**: it needs two secrets, `GENERAL_API_KEY` (the LLM) and `INTERNAL_KEY` (what the platform's backend sends us). They are never in the image or in git. `base_url` and `DEEPSEEK_MODEL` have defaults in `docker-compose.yml`. So has `MAX_QUESTIONS_PER_DAY` (30 questions a day for one `user_id`, over it `429`; 0 = no limit): set the variable and run `docker compose up -d` again to change it.

- On a laptop: a `.env` next to `docker-compose.yml` (copy `.env.example`); compose reads it by itself. A `base_url` in it wins over the default.
- On a server, no file: type them once as variables of the shell. Docker keeps them for the containers, also after a reboot; they are needed again only for the next `docker compose` command in a new shell.

```bash
read -rs GENERAL_API_KEY && export GENERAL_API_KEY     # paste the key, press Enter: it is not shown, nor kept in the history
read -rs INTERNAL_KEY && export INTERNAL_KEY
```

```bash
docker compose up -d --build       # api on port 8100, the worker, qdrant, embed; downloads about 2.5 GB the first time
docker compose logs -f worker      # watch a book being read
docker compose up -d               # after changing .env (no rebuild needed)
docker image prune                 # after an update, to drop the old image
```

**Hybrid search**: Docker runs it (`SEARCH_BACKEND=hybrid`); without Docker the default is BM25 alone.
The `embed` container (Hugging Face's Text Embeddings Inference) reads the model from `models/e5-small/`, never
from the internet. Everything there is in git except the weights, `model.safetensors` (470 MB): copy that one file
by hand, from another machine of the project or from
`https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/model.safetensors`.

```bash
SEARCH_BACKEND=hybrid uv run python -m app.search.index      # without Docker: vectors in data/qdrant, model run in this process
docker compose exec api uv run --no-sync python -m app.search.index   # with Docker: after the first start, for the books already in data/
SEARCH_BACKEND=hybrid uv run python -m eval.run_eval --compare bm25-baseline
```

If `embed` or `qdrant` is down, searches answer with BM25 alone and the log says `BM25 alone, the vector search is down`;
reading a new book fails until both are back.

Without Docker, `data/qdrant` can be open in one process at a time (the eval, the index command), not in the API and the
worker together: use Docker for that.

**Formulas**: a small model that sees (Granite Docling V2 500M, Apache 2.0) reads the formulas of a book as LaTeX,
on the CPU, 10-20 s each (physics: 126, about half an hour); a book without formulas skips it. An answer is used only when its letters, digits and signs
are the ones of the PDF; a refused formula keeps its old text. Its weights (1.15 GB) are not in git. Without them a book is
read as before, with a warning in `structure.json`. Download them once, on every machine that reads books:

```bash
uv run hf download ibm-granite/granite-docling-v2-500m --revision 5c755096c2bda47ca448794fb842f758dd959a58 --local-dir models/granite-docling-v2-500m
```

The worker needs 3.5 GB of RAM for it (`mem_limit` in `docker-compose.yml`). What the model wrote is kept in
`data/books/<book>/formulas.json`, after every formula: a second reading of the same PDF does not run it again.

**pdftotext must be Xpdf's, not Poppler's**. Poppler's pdftotext, the usual Linux package (`poppler-utils`), writes "مثالً" for "مثلاً". On Windows, Git for Windows ships Xpdf's (`mingw64/bin/pdftotext`); on Linux, take the command line tools from xpdfreader.com. `PDFTOTEXT=<path>` picks one; `app.ingest.pdf` refuses Poppler's.

The steps one by one:

```bash
uv sync                                              # Python 3.12 environment with uv
cp .env.example .env                                 # fill in the key yourself (.env is never committed)

uv run python -m app.ingest.pdf SAMPLE/*.pdf                # pages.json, book.md and structure.json
uv run python scripts/review/outline_check.py               # compare headings with the book's own contents page
uv run python -m app.ingest.chunker                         # chunks.json (needs the tokenizer file, see below)
uv run python -m app.search.index                           # load the chunks into data/lumen.db (SQLite, BM25)
uv run python scripts/search.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"   # try a question
uv run python scripts/ask.py C111216 "سازش گیرنده‌ها چه فایده‌ای دارد؟"   # ask the agent (uses the LLM of .env)
INTERNAL_KEY=choose-a-key uv run uvicorn app.api.main:create_app --factory --port 8100   # the API; Swagger at /docs
uv run python -m app.worker                          # the ingest worker, next to the API
uv run python -m app.dev_ui                          # a web page to try the search: http://127.0.0.1:8000
uv run pytest -m "not slow"                          # quick tests (about 40 seconds); uv run pytest = all, before a commit
```

Evaluation: the questions in `eval/questions.jsonl` are fixed; each names its right passages by page and a short sentence of the book.

```bash
uv run python -m eval.run_eval                              # search scores, a few seconds, no LLM
uv run python -m eval.run_eval --compare bm25-baseline      # after a change: before and after, and which questions moved
uv run python -m eval.run_eval --agent --save NAME          # also ask the agent (LLM of .env, a few minutes)
```

Review scripts (output goes to `data/review/`):

| Script | What it does |
|---|---|
| `scripts/review/outline_check.py` | Headings found in each book and how many entries of its contents page they match. **The first thing to run for a new book** |
| `scripts/review/clean_report.py` | What each step of layer 1 changed, with samples |
| `scripts/review/make_text_review.py` | 5 random pages of each book for eyeball review |
| `python -m app.dev_ui` | A page in the browser to try the search: pick a book, type a question, see the chunks with the found words marked, the pages, the heading path and the tokens of the question. The button "از ایجنت بپرس" asks the agent (calls the LLM of `.env`, 30-60 s): the answer shows with [1] buttons that jump to the source chunk and its pages. Only listens on 127.0.0.1 (the books are copyrighted); development tool, not the product API |
| `scripts/check_llm.py` | Does the LLM key in `.env` work (standard library only; the key is never printed) |

The chunker counts tokens with the tokenizer of the embedding models (XLM-RoBERTa, shared by `multilingual-e5-small` and `BGE-M3`). It is `models/e5-small/tokenizer.json` (17 MB, MIT licence, committed), the same file the `embed` container uses.

`tests/test_books.py` needs the PDFs in `SAMPLE/` and is skipped without them. 

## Code rules that matter

- **Generic for any book.** The sample PDFs are only for testing. Reading the PDF is left to ready-made tools (Docling, Xpdf `pdftotext`) instead of rules tuned on our books. The few rules of our own (label words "فصل", "گفتار", "درس" and the list of box titles فعالیت, کاردرکلاس...) are at the top of `app/ingest/pdf.py` and can be changed for another publisher. Check every new rule on a book it was not tuned on.
- **Judge Persian text with tests, not by eye.** Half-spaces, invisible marks and Arabic letter forms cannot be seen in a terminal. In Python files write invisible characters (such as the half-space `U+200C`) as escapes (`"\u200c"`); some tools turn an escape into the invisible character itself.
- **Any change of `app/analysis` (layer 1 or layer 2) or of the chunker must raise `ANALYSIS_VERSION` (`app/analysis/pipeline.py`) or `CHUNKER_VERSION`**, and the data must be rebuilt with `scripts/setup.py` (or `python -m app.ingest.pdf`, the chunker, then `python -m app.search.index`). The search index stores the tokens made by the old code while a question is analysed by the new one; raising the version makes `app.search.index` reload the books.
- **Handle shekar with care.** Its `WordSpacingNormalizer`, `VerbalSpacingNormalizer` and ya normalizer broke correct words ("یکی از", "در گذشته", "به‌یاد"), so they were dropped and a restricted version of our own in `app/analysis/filters.py` replaced them. `tests/analysis/test_clean.py` locks these cases.
- **MathType symbols** (physics and chemistry formulas) are Private Use characters in the PDF. Their conversion table is `PUA_MAP` in `filters.py`. A meaningful symbol is never dropped; the test `test_no_unknown_mathtype_symbols` fails when it meets a new one.
- **pdftotext must be Xpdf's** (see Running). `test_the_installed_pdftotext_is_xpdf` and `test_lam_alef_is_not_broken` fail when Poppler's is installed.

## The API

`INTERNAL_KEY=... uv run uvicorn app.api.main:create_app --factory --port 8100 --workers 2` (Swagger at `/docs`), and next to it, on the same machine (they share `data/`), **the ingest worker: `uv run python -m app.worker`**. The API only saves an uploaded PDF and queues a job in `data/jobs.db`; the worker takes it and reads the book. So a restart of the API loses nothing, and a worker that dies gives its job back to the queue once. Without a worker the jobs stay `queued`: `/health` shows `queued_jobs`. Any number of API processes works (a question is a thread waiting for the LLM). Memory: an API process is about 130 MB; a worker reading a book peaks at about 1.5 GB, or about 3 GB while the formula model runs. Budget = API processes x 130 MB + `MAX_INGEST_JOBS` x 3 GB; an 8 GB server is enough. The worker needs Xpdf `pdftotext`; without it the job fails with a message saying what to install. Every endpoint but `/health` needs the header `X-Internal-Key`; without `INTERNAL_KEY` set, everybody is refused.

| Endpoint | What |
|---|---|
| `POST /v1/chat` | `{book_id, question, history?, reader?, user_id?}` -> `{answer_md, citations, case, trace_id}` |
| `POST /v1/chat/stream` | the same body; Server-Sent Events while the answer is written: `stage` (`thinking`, `searching` with its `queries`, `writing`; clear the text shown so far), `text` (`{text}`, add it), `done` (exactly the answer of `/v1/chat`, show it instead), `error` (`{status, detail}`). Closing the connection stops the LLM |
| `GET /v1/questions`, `GET /v1/usage` | the last questions with their path (searches, sources, steps), and the questions, tokens and dollars of each user and book. For people: **`/admin`**, a page that asks for `INTERNAL_KEY` |
| `POST /v1/books/{book_id}/ingest` | form fields `title` (required: the name of the book, entered by the admin) and `file` (a PDF) or `url` -> `202 {job_id}`; the job is queued and the worker reads the book, one book at a time |
| `GET /v1/ingest-jobs/{job_id}` | `{status: queued/processing/done/failed, pages, error?}` |
| `DELETE /v1/books/{book_id}` | removes the book from the index and from the disk (`204`) |
| `GET /health` | `{status, books, queued_jobs}` (a number that only grows means no worker is running) |

Formulas in `answer_md` and in the snippets are LaTeX: between `$` signs inside a sentence, between `$$` on a line of its own. The front end must show both, left to right, for example with KaTeX and its auto-render extension (`app/dev_ui/index.html` does).

Settings (optional): `MAX_INGEST_JOBS` (books processed at the same time, in all the workers together; default 1), `JOBS_DB` (default `data/jobs.db`), `MAX_PDF_MB` (default 200), `LUMEN_DB`. A URL must be http(s) and point to a public address (no localhost, no inside network). A book id is letters, digits, `_` and `-`, never starting with `-`.

## A new book

`python -m app.ingest.pdf` checks the book (`app/ingest/health.py`) and print `WARNING` lines, also kept in `pages.json` / `structure.json`:
a scan (no text layer) is refused; a warning says when the words look garbled, stretched with a repeated letter, written backwards, not Persian, or when there are too few headings. A book id is made from the file name (`The-Fourth-Industrial-Revolution.pdf` -> `The_Fourth_Industrial_Revolution_781ce4`). `SAMPLE/unseen/` is for books the rules were NOT tuned on: run the pipeline on them to see what breaks (not committed).

## Known problems (so nobody has to rediscover them)

- Formulas are scrambled in the PDF. Most are read again as LaTeX; those that Docling does not mark as a formula (inside a sentence, a table or a picture) or that fail the check stay scrambled. The check compares letters, digits and signs, not their places: an exponent written as an index would pass.
- On Windows (case-insensitive file names) two book ids that differ only by case (`Book1`, `book1`) share one folder in `data/books/`; the search database keeps them apart. Not a problem on the Linux server.
- In the physics book 6 equation numbers have reversed brackets, like `)3-3(`. Minor, not fixed.
- Docling's reading order is followed as it is; a box or a figure label can land between two paragraphs of the main text.
- The stemmer misses a few cases, recorded as `xfail` in `tests/analysis/test_tokens.py`: glued "بزرگتر" vs "بزرگ‌تر", "گیاهان" vs "گیاه", "معادلات" vs "معادله", "شیمیایی" vs "شیمی", "مسئله" vs "مساله". Hybrid search (BM25 + e5 vectors) covers some of them.
- Chunks: the overlap is whole paragraphs, then whole sentences; it goes down to words (so it can start or end in the middle of a sentence) only when not even one sentence fits in 64 tokens. About 3% of the overlaps are under 16 tokens because the sentence before the border is long. Text after a box lands under the box heading because the end of a box is unknown. `kind=front/back` (cover, glossary) is not implemented.
- Three unseen books were tried (`SAMPLE/unseen/`): a book that stretches letters with a repeated "ت" (9% of the words, no headings found), a Persian translation whose running headers stay in the text (search for its title finds nothing useful), and a scan (needs OCR, not built). Only the first two are warned about, not fixed.
- Tools compared for reading the PDF: Xpdf `pdftotext` + Docling chosen; pdfplumber, python-bidi, Poppler `pdftotext`, Docling alone or with pypdfium, pdf-inspector and MinerU were worse on Persian; Marker was not tried.

## Security

- `.env` and API keys are never committed. Only `.env.example` (variable names, no values) is in the repo. Do not print the key value or put it in reports.
- The book PDFs in `SAMPLE/` belong to Khoshkhan Publishing; they are here as samples for the tests. `data/` (the books read, the indexes, the questions of students), the model weights and `.env` are not in git.
- `data/questions.db` holds what students asked: private, kept 30 days.

## Contributing

- Run `uv run pytest` before a commit (`-m "not slow"` is the quick set).
- A change of `app/analysis` or of the chunker raises `ANALYSIS_VERSION` or `CHUNKER_VERSION`, and the books are rebuilt (see Code rules).

## License

The code is under the [MIT License](LICENSE). It covers our code, tests and documents only. The sample books in `SAMPLE/` are the property of Khoshkhan Publishing and are not under MIT. The tokenizer files in `models/e5-small/` come from `intfloat/multilingual-e5-small` (MIT).
