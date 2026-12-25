"""One call to the LLM, in a shape that does not depend on the library (so tests use a fake)."""

import asyncio
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterator

from app.agent.config import LLMConfig, load_config


BEAT = 1.0  # seconds: how often a streamed call says that it is still waiting for the LLM
_starting = threading.Lock()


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


@lru_cache(maxsize=1)
def _start_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name="llm-streams", daemon=True).start()
    return loop


def _loop() -> asyncio.AbstractEventLoop:
    """The one event loop of the process that reads all the streamed calls, in a thread of its own."""
    with _starting:  # the first two questions may come at once
        return _start_loop()


@lru_cache(maxsize=4)
def _async_client(api_base: str, api_key: str):
    """The same for the streamed calls. Only used on the loop of `_loop`: its connections belong to that loop."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=api_base, api_key=api_key, max_retries=0, timeout=None)  # call_streaming keeps the time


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
    The key is read here and goes nowhere else. A call that fails is sent once more, unless it ran out of time or has already written something."""
    config = config or load_config()
    # temperature 0: the same question gets the same answer, so eval scores move only when the code does
    settings = {"model": config.model, "temperature": 0}

    def call(messages: list[dict], tools: list[dict] | None = None, timeout: float = 120) -> Reply:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        client = _client(config.api_base, config.api_key)
        end = time.monotonic() + timeout
        extra = {"tools": tools} if tools else {}  # the library does not take tools=None
        for last in (False, True):
            try:
                response = client.chat.completions.create(messages=messages, timeout=max(1.0, end - time.monotonic()), **settings, **extra)
                break
            except (APIConnectionError, InternalServerError, RateLimitError) as error:
                if last or isinstance(error, APITimeoutError):
                    raise
                time.sleep(1)
        message = response.choices[0].message
        calls = [(c.id, c.function.name, c.function.arguments) for c in message.tool_calls or []]
        return _reply(message.content, calls, getattr(response, "usage", None))

    async def read(messages: list[dict], tools: list[dict] | None, tell: Callable[[str], None]) -> Reply:
        """One streamed call: `tell` gets every piece of the text, "" while the model thinks."""
        from openai import APIError, APIStatusError, InternalServerError, RateLimitError

        client = _async_client(config.api_base, config.api_key)
        extra = {"tools": tools} if tools else {}
        for last in (False, True):
            text, calls, usage, finished = "", {}, None, False
            try:
                async with await client.chat.completions.create(messages=messages, stream=True, stream_options={"include_usage": True},
                                                                **settings, **extra) as chunks:
                    async for chunk in chunks:
                        usage, piece = chunk.usage or usage, ""
                        for choice in chunk.choices:
                            finished = finished or bool(choice.finish_reason)
                            piece += choice.delta.content or ""
                            for part in choice.delta.tool_calls or []:  # a call comes in parts too
                                id, name, arguments = calls.get(part.index, ("", "", ""))
                                calls[part.index] = (part.id or id, part.function.name or name, arguments + (part.function.arguments or ""))
                        text += piece
                        tell(piece)
                if not finished:
                    raise ConnectionError("the LLM stopped in the middle of its answer")
                return _reply(text, [calls[i] for i in sorted(calls)], usage)
            except (APIError, ConnectionError) as error:
                refused = isinstance(error, APIStatusError) and not isinstance(error, (InternalServerError, RateLimitError))
                if last or refused or text or calls:
                    raise
                await asyncio.sleep(1)

    def call_streaming(messages: list[dict], tools: list[dict] | None = None, timeout: float = 120) -> Iterator[str | Reply]:
        """The LLM is read on the loop of `_loop`, never by the thread that waits here: GapGPT is silent for up to a minute, and
        this way a silent call still gives "" every BEAT seconds, ends when its time is over, and is cut off when it is closed."""
        pieces: queue.SimpleQueue[str | None] = queue.SimpleQueue()

        async def in_time() -> Reply:
            try:
                async with asyncio.timeout(max(1.0, timeout)):
                    return await read(messages, tools, pieces.put)
            except TimeoutError:
                raise TimeoutError(f"the LLM was not ready after {timeout:.0f} s") from None

        reading = asyncio.run_coroutine_threadsafe(in_time(), _loop())
        reading.add_done_callback(lambda _: pieces.put(None))
        try:
            while True:
                try:
                    piece = pieces.get(timeout=BEAT)
                except queue.Empty:
                    piece = ""
                if piece is None:
                    yield reading.result()  # the Reply, or the error that ended it
                    return
                yield piece
        finally:
            reading.cancel()  # closes the connection, which stops the model

    return call_streaming if stream else call
