"""One call to the LLM, in a shape that does not depend on the library (so tests use a fake)."""

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterator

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


# messages (OpenAI chat format), tools (OpenAI tool schema or None), seconds it may take -> the Reply; a streaming LLM
# gives an iterator instead: the pieces of the text as they are written ("" while the model thinks), then the whole Reply
LLM = Callable[[list[dict], list[dict] | None, float], "Reply | Iterator[str | Reply]"]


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


def _reply(content: str | None, calls: list[tuple[str, str, str]], usage) -> Reply:
    """`calls`: id, name and the arguments as the model wrote them (JSON, sometimes broken)."""
    read = []
    for id, name, text in calls:
        try:
            arguments = json.loads(text or "{}")
        except json.JSONDecodeError:
            arguments = {}
        read.append(ToolCall(id, name, arguments if isinstance(arguments, dict) else {}))
    return Reply(content or "", read, getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)


def openai_llm(config: LLMConfig | None = None, stream: bool = False) -> LLM:
    """The LLM of GapGPT (an OpenAI compatible service, D4) with the openai library.
    The key is read here and goes nowhere else. A call that fails at once is sent once more; one that ran out of time is not."""
    config = config or load_config()

    def send(messages: list[dict], tools: list[dict] | None, end: float, **extra):
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        client = _client(config.api_base, config.api_key)
        if tools:  # the library does not take tools=None
            extra["tools"] = tools
        for last in (False, True):
            try:
                # temperature 0: the same question gets the same answer, so eval scores move only when the code does
                return client.chat.completions.create(model=config.model, messages=messages, temperature=0,
                                                      timeout=max(1.0, end - time.monotonic()), **extra)
            except (APIConnectionError, InternalServerError, RateLimitError) as error:
                if last or isinstance(error, APITimeoutError):
                    raise
                time.sleep(1)

    def call(messages: list[dict], tools: list[dict] | None = None, timeout: float = 120) -> Reply:
        response = send(messages, tools, time.monotonic() + timeout)
        message = response.choices[0].message
        calls = [(c.id, c.function.name, c.function.arguments) for c in message.tool_calls or []]
        return _reply(message.content, calls, getattr(response, "usage", None))

    def call_streaming(messages: list[dict], tools: list[dict] | None = None, timeout: float = 120) -> Iterator[str | Reply]:
        end = time.monotonic() + timeout
        text, calls, usage, finished = "", {}, None, False
        with send(messages, tools, end, stream=True, stream_options={"include_usage": True}) as chunks:  # closing it stops the model
            for chunk in chunks:
                if time.monotonic() > end:
                    raise TimeoutError(f"the LLM was still writing after {timeout:.0f} s")
                usage, piece = chunk.usage or usage, ""
                for choice in chunk.choices:
                    finished = finished or bool(choice.finish_reason)
                    piece += choice.delta.content or ""
                    for part in choice.delta.tool_calls or []:  # a call comes in parts too
                        id, name, arguments = calls.get(part.index, ("", "", ""))
                        calls[part.index] = (part.id or id, part.function.name or name, arguments + (part.function.arguments or ""))
                text += piece
                yield piece
        if not finished:
            raise ConnectionError("the LLM stopped in the middle of its answer")
        yield _reply(text, [calls[i] for i in sorted(calls)], usage)

    return call_streaming if stream else call
