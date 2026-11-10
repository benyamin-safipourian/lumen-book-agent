"""Build data/review/text-check.md: 5 random pages per extracted book for manual review."""

import json
import random
from pathlib import Path

NAMES = {"C111216": "زیست‌شناسی ۲", "C111210": "شیمی ۲", "C111244": "فیزیک ۲", "C111214": "حسابان ۱"}


def main() -> None:
    rng = random.Random(42)
    out = ['<div dir="rtl">\n\n', "# بررسی سلامت متن (گیت فاز ۱)\n\n",
           "هر صفحه را کنار PDF باز کنید و ببینید متن درست است یا نه. شماره صفحه، شماره صفحه فایل PDF است.\n"]
    for stem, name in NAMES.items():
        path = Path(f"data/books/{stem}/pages.json")
        if not path.exists():
            continue
        pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
        pool = [p for p in pages[8:-2] if len(p["text"]) > 400]
        for p in sorted(rng.sample(pool, min(5, len(pool))), key=lambda p: p["page"]):
            text = p["text"][:1800] + ("\n…" if len(p["text"]) > 1800 else "")
            out.append(f"\n---\n\n## {name} — صفحه {p['page']} (`SAMPLE/{stem}.pdf`)\n\n```text\n{text}\n```\n")
    out.append("\n</div>\n")
    Path("data/review").mkdir(parents=True, exist_ok=True)
    Path("data/review/text-check.md").write_text("".join(out), encoding="utf-8")
    print("data/review/text-check.md")


if __name__ == "__main__":
    main()
