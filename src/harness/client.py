"""Model client for the executor models (Qwen3 via Ollama)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from harness.calllog import CallLogger

Message = dict[str, str]

_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (also an unclosed trailing one)."""
    return _THINK_RE.sub("", text).strip()


@dataclass(frozen=True)
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str


class ModelClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> ChatResult: ...


class OllamaClient:
    """Chat client for a local Ollama model with Qwen3 thinking disabled.

    `backend` is anything with an `ollama.Client.chat`-compatible method;
    it defaults to `ollama.Client(host)`. Tests inject a fake.
    `context` is free-form metadata (genotype id, task id, ...) written to the log.
    """

    def __init__(
        self,
        model: str,
        *,
        logger: CallLogger | None = None,
        host: str | None = None,
        backend: Any | None = None,
    ) -> None:
        self.model = model
        self.logger = logger
        if backend is None:
            import ollama

            backend = ollama.Client(host=host)
        self._backend = backend

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> ChatResult:
        options: dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            options["seed"] = seed
        start = time.perf_counter()
        resp = self._backend.chat(
            model=self.model, messages=messages, think=False, options=options
        )
        latency = time.perf_counter() - start

        message = _get(resp, "message")
        result = ChatResult(
            text=strip_think(_get(message, "content") or ""),
            prompt_tokens=int(_get(resp, "prompt_eval_count") or 0),
            completion_tokens=int(_get(resp, "eval_count") or 0),
            latency_s=latency,
            model=self.model,
        )
        if self.logger is not None:
            self.logger.log(
                model=result.model,
                messages=messages,
                response=result.text,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_s=result.latency_s,
                context=context,
                params=dict(options),
            )
        return result


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)
