"""One call to the LLM, in a shape that does not depend on the library (so tests use a fake)."""

import json
from dataclasses import dataclass, field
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


# messages (OpenAI chat format), tools (OpenAI tool schema or None) -> Reply
LLM = Callable[[list[dict], list[dict] | None], Reply]


def openai_llm(config: LLMConfig | None = None, timeout: float = 120) -> LLM:
    """The LLM of GapGPT (an OpenAI compatible service, D4) with the openai library.
    The key is read here and goes nowhere else. One call took 24-43 s, so wait long and retry once."""
    config = config or load_config()

    def call(messages: list[dict], tools: list[dict] | None = None) -> Reply:
        from openai import OpenAI

        client = OpenAI(base_url=config.api_base, api_key=config.api_key, timeout=timeout, max_retries=1)
        extra = {"tools": tools} if tools else {}  # the library does not take tools=None
        response = client.chat.completions.create(model=config.model, messages=messages, temperature=0.2, **extra)
        message = response.choices[0].message
        calls = []
        for c in message.tool_calls or []:
            try:
                arguments = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(ToolCall(c.id, c.function.name, arguments if isinstance(arguments, dict) else {}))
        return Reply(message.content or "", calls)

    return call
