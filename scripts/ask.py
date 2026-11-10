"""Ask the agent a question about one book (uses the LLM of .env).

Usage:
    uv run python scripts/ask.py C111216 "سازش گیرنده\u200cها چه فایده\u200cای دارد؟"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.agent import answer  # noqa: E402
from app.agent.llm import litellm_llm  # noqa: E402
from app.search import BookNotLoaded, open_search  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    try:
        result = answer(sys.argv[2], sys.argv[1], open_search(), litellm_llm())
    except (BookNotLoaded, RuntimeError, ValueError) as error:
        print(error)
        return 1
    print(result.text)
    print(f"\njust searched for: {result.queries}")
    for s in result.sources:
        print(f"[{s.number}] pages {s.hit.pages}  {' › '.join(s.hit.path)}")
    return 0 if result.found else 3


if __name__ == "__main__":
    sys.exit(main())
