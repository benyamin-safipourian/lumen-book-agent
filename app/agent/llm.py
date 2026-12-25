"""One call to the LLM, in a shape that does not depend on the library (so tests use a fake)."""

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from app.agent.config import LLMConfig, load_config


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


# messages (OpenAI chat format), tools (OpenAI tool schema or None), seconds it may take -> Reply
LLM = Callable[[list[dict], list[dict] | None, float], Reply]


def clean_error(error: Exception) -> str:
    """An error for a page or an API answer: short, and without the API key even if a library put it there."""
    text = f"{type(error).__name__}: {error}"[:300]
    try:
        key = load_config().api_key
    except RuntimeError:
        return text
    return text.replace(key, "***")


@lru_cache(maxsize=4)
def _client(api_base: str, api_key: str):
    """One client for all the calls of the process: a new connection for every call cost about half a second."""
    from openai import OpenAI

    return OpenAI(base_url=api_base, api_key=api_key, max_retries=0)  # call() retries, within its own time


def openai_llm(config: LLMConfig | None = None) -> LLM:
    """The LLM of GapGPT (an OpenAI compatible service, D4) with the openai library.
    The key is read here and goes nowhere else. A call that fails at once is sent once more; one that ran out of time is not."""
    config = config or load_config()

    def call(messages: list[dict], tools: list[dict] | None = None, timeout: float = 120) -> Reply:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        client = _client(config.api_base, config.api_key)
        end = time.monotonic() + timeout
        extra = {"tools": tools} if tools else {}  # the library does not take tools=None
        for last in (False, True):
            try:
                # temperature 0: the same question gets the same answer, so eval scores move only when the code does
                response = client.chat.completions.create(model=config.model, messages=messages, temperature=0,
                                                          timeout=max(1.0, end - time.monotonic()), **extra)
                break
            except (APIConnectionError, InternalServerError, RateLimitError) as error:
                if last or isinstance(error, APITimeoutError):
                    raise
                time.sleep(1)
        message = response.choices[0].message
        calls = []
        for c in message.tool_calls or []:
            try:
                arguments = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(ToolCall(c.id, c.function.name, arguments if isinstance(arguments, dict) else {}))
        usage = getattr(response, "usage", None)
        return Reply(message.content or "", calls, getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)

    return call
