"""The LLM settings, from the environment or from .env (never printed, never logged)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass(frozen=True)
class LLMConfig:
    model: str
    api_base: str
    api_key: str = field(repr=False)  # repr=False: it must not show up in a log or a traceback


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("\"'")
    return values


def load_config(env: dict[str, str] | None = None) -> LLMConfig:
    """GENERAL_API_KEY, DEEPSEEK_MODEL and base_url (GapGPT, OpenAI compatible, D4)."""
    values = {**read_env_file(), **os.environ} if env is None else env
    missing = [n for n in ("GENERAL_API_KEY", "DEEPSEEK_MODEL") if not values.get(n)]
    api_base = values.get("base_url") or values.get("BASE_URL")
    if not api_base:
        missing.append("base_url")
    if missing:
        raise RuntimeError(f"missing in .env or the environment: {', '.join(missing)}")
    return LLMConfig(model=f"openai/{values['DEEPSEEK_MODEL']}", api_base=api_base, api_key=values["GENERAL_API_KEY"])
