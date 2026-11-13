"""Extract every PDF in SAMPLE/ again and report what each clean-layer step
changed. pages.json is not modified. Writes data/review/clean-report.md.

Usage:
    uv run python scripts/review/clean_report.py
"""

import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.analysis.pipeline import CLEAN_STEPS, clean_with_report  # noqa: E402
from app.ingest.pdf import repair, run_pdftotext  # noqa: E402

SAMPLES = 15


def main() -> int:
    total: Counter = Counter()
    changes: dict[str, Counter] = {}
    leftover_pua: Counter = Counter()
    for path in sorted(Path("SAMPLE").glob("*.pdf")):
        book: Counter = Counter()
        for raw in map(repair, run_pdftotext(path)):  # the raw text, before the clean layer
            text, counts, diff = clean_with_report(raw)
            book.update(counts)
            for name, pairs in diff.items():
                changes.setdefault(name, Counter()).update(pairs)
            leftover_pua.update(re.findall("[-]", text))
        total.update(book)
        print(f"{path.stem}: " + ", ".join(f"{k}={v}" for k, v in book.most_common()))

    rng = random.Random(42)
    lines = ["# Clean layer report", ""]
    for name, _ in CLEAN_STEPS:
        lines.append(f"## {name}: {total[name]} changes, {len(changes.get(name, {}))} distinct")
        lines.append("")
        pairs = list(changes.get(name, Counter()).items())
        common = sorted(pairs, key=lambda p: -p[1])[:SAMPLES]
        rest = [p for p in pairs if p not in common]
        for (before, after), n in common + rng.sample(rest, min(SAMPLES, len(rest))):
            lines.append(f"- `{before[:60]}` → `{after[:60]}` ×{n}")
        lines.append("")
    lines.append(f"Private-use codes left: {dict(leftover_pua) or 'none'}")
    out = Path("data/review/clean-report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("total:", dict(total.most_common()))
    print("PUA left:", dict(leftover_pua) or "none")
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
