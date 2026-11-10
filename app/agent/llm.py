"""One call to the LLM, in a shape that does not depend on LiteLLM (so tests use a fake)."""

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


def litellm_llm(config: LLMConfig | None = None, timeout: float = 60) -> LLM:
    """The LLM of GapGPT through LiteLLM. The key is read here and goes nowhere else."""
    config = config or load_config()

    def call(messages: list[dict], tools: list[dict] | None = None) -> Reply:
        import litellm

        response = litellm.completion(
            model=config.model, api_base=config.api_base, api_key=config.api_key,
            messages=messages, tools=tools, temperature=0.2, timeout=timeout,
        )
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
