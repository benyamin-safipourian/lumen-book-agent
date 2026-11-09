#!/usr/bin/env python3
"""Check that the LLM API key in .env works (phase 0 gate).

Standard library only, so it runs on the laptop and the server without pip.
The API key is never printed.

Usage:
    python3 scripts/check_llm.py            # reads .env from the repo root
    python3 scripts/check_llm.py path/.env  # or a specific .env file
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KEY_NAMES = ("LLM_API_KEY", "GENERAL_API_KEY", "OPENAI_API_KEY")
BASE_NAMES = ("LLM_API_BASE", "base_url", "BASE_URL", "OPENAI_API_BASE")
MODEL_NAMES = ("LLM_MODEL", "DEEPSEEK_MODEL")

QUESTION = "در یک جمله بگو گویچه قرمز در خون چه کاری انجام می‌دهد."


def load_env(path: Path) -> dict:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        env[name.strip()] = value.strip().strip('"').strip("'")
    return env


def pick(env: dict, names: tuple) -> str | None:
    for name in names:
        if env.get(name):
            return env[name]
    return None


def main() -> int:
    env_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        print(f"❌ فایل .env پیدا نشد: {env_path}")
        return 1

    env = load_env(env_path)
    key = pick(env, KEY_NAMES)
    base = pick(env, BASE_NAMES)
    model = pick(env, MODEL_NAMES)

    missing = [label for label, value in (("کلید", key), ("base_url", base), ("مدل", model)) if not value]
    if missing:
        print("❌ این‌ها در .env پیدا نشد: " + "، ".join(missing))
        return 1

    print("✅ کلید پیدا شد (نمایش داده نمی‌شود)")
    print(f"   سرویس: {base}")
    print(f"   مدل:   {model}")
    print(f"   سؤال:  {QUESTION}")

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": QUESTION}],
        "max_tokens": 200,
    }).encode("utf-8")
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )

    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300].replace(key, "***")
        hints = {401: "کلید نامعتبر است.", 402: "اعتبار حساب تمام شده.", 404: "آدرس یا اسم مدل اشتباه است.", 429: "تعداد درخواست زیاد است؛ کمی صبر کنید."}
        print(f"❌ خطای HTTP {error.code}. {hints.get(error.code, '')}")
        print(f"   پاسخ سرویس: {detail}")
        return 1
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"❌ اتصال به سرویس برقرار نشد: {getattr(error, 'reason', error)}")
        print("   اینترنت، فیلترینگ یا آدرس base_url را چک کنید.")
        return 1
    elapsed = time.monotonic() - start

    try:
        answer = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        print("❌ پاسخ سرویس شکل غیرمنتظره دارد:")
        print("   " + json.dumps(data, ensure_ascii=False)[:300])
        return 1

    usage = data.get("usage") or {}
    print("✅ مدل جواب داد")
    print(f"   جواب:  {answer}")
    print(f"   زمان:  {elapsed:.1f} ثانیه")
    print(f"   توکن:  ورودی {usage.get('prompt_tokens', '?')}، خروجی {usage.get('completion_tokens', '?')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
