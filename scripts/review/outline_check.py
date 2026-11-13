"""Compare the headings found in a book (structure.json) with its own table of contents.

Usage:
    uv run python scripts/review/outline_check.py            # all books in data/books
    uv run python scripts/review/outline_check.py C111216

Writes data/review/outline.md: the outline of each book and the contents
entries that no heading matches. The table of contents is the pages that
app.ingest.pdf found (structure.json: "toc_pages"), read from pages.json.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.ingest.pdf import DIGITS, LETTER  # noqa: E402
from app.ingest.pdf import squash as _squash  # noqa: E402

LABEL = re.compile("^(?:فصل|گفتار|درس)\\s*\\S*\\s*[-:ـ]\\s*")
SECTION_NUMBER = re.compile(f"^[{DIGITS}]+\\s*[-ـ–]+\\s*[{DIGITS}]+\\s*")


def toc_titles(pages_json: dict, toc_pages: list[int]) -> list[str]:
    titles = []
    for number in toc_pages:
        for line in pages_json["pages"][number - 1]["text"].split("\n"):
            line = re.sub(r"\.{2,}.*$", "", line).strip()  # dot leaders and the page number
            line = LABEL.sub("", line)
            line = SECTION_NUMBER.sub("", line)
            line = re.sub(f"[{DIGITS}.\\s]+$", "", line).strip(" -:")
            if len(LETTER.findall(line)) >= 4:
                titles.append(line)
    return titles


def found(title: str, headings: list[str]) -> bool:
    t = _squash(title)
    return any(t in h or (len(h) >= 4 and h in t) for h in map(_squash, headings))


def check(stem: str) -> tuple[str, int, int]:
    book = Path("data/books") / stem
    structure = json.loads((book / "structure.json").read_text(encoding="utf-8"))
    pages = json.loads((book / "pages.json").read_text(encoding="utf-8"))
    headings = [h["text"] for h in structure["outline"]]
    titles = toc_titles(pages, structure["toc_pages"])
    missing = [t for t in titles if not found(t, headings)]
    lines = [f"## {stem}", ""]
    lines.append(f"contents entries: {len(titles)}, found among headings: {len(titles) - len(missing)}")
    lines.append(f"body size {structure['body_size']:g}, contents pages {structure['toc_pages']}")
    lines += ["", "### not found", ""] + [f"- {t}" for t in missing] + ["", "### outline (levels 1-2)", ""]
    for h in structure["outline"]:
        if h["level"] <= 2:
            lines.append(f"{'  ' * (h['level'] - 1)}- p{h['page']} {h['text']}")
    return "\n".join(lines) + "\n", len(titles), len(titles) - len(missing)


def main() -> None:
    stems = sys.argv[1:] or sorted(p.name for p in Path("data/books").iterdir() if (p / "structure.json").exists())
    parts = []
    for stem in stems:
        text, total, hit = check(stem)
        share = f"{100 * hit / total:.0f}%" if total else "no contents entries"
        print(f"{stem}: {hit}/{total} contents entries found ({share})")
        parts.append(text)
    out = Path("data/review/outline.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
