"""Model client for the executor models (Qwen3 via Ollama)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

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
    error: str | None = None  # set when every attempt failed; `text` is then ""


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

    Errors (see `classify_error`):
    - transient (HTTP 5xx such as "token repeat limit reached", timeouts, reset
      connections): retried up to `max_retries` times, each retry with a
      different seed. If every attempt fails, `chat` does not raise: it returns
      a `ChatResult` with empty text and `error` set, and logs it. The harness
      run then sees a failed attempt, not an exception.
    - connection refused (Ollama not running): retried with exponential backoff,
      then raised. A dead server must stop the run, not score everything 0.
    - anything else (HTTP 4xx such as an unknown model, programming errors):
      raised at once.
    """

    RETRY_SEED_STEP = 100_003  # keeps retry seeds away from the interpreter's seed + call index

    def __init__(
        self,
        model: str,
        *,
        logger: CallLogger | None = None,
        host: str | None = None,
        backend: Any | None = None,
        max_retries: int = 2,
        backoff_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.logger = logger
        if backend is None:
            import ollama

            backend = ollama.Client(host=host)
        self._backend = backend
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._sleep = sleep

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> ChatResult:
        errors: list[str] = []
        resp: Any = None
        options: dict[str, Any] = {}
        start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            options = {"temperature": temperature, "num_predict": max_tokens}
            if seed is not None:
                options["seed"] = seed + attempt * self.RETRY_SEED_STEP
            try:
                resp = self._backend.chat(
                    model=self.model, messages=messages, think=False, options=options
                )
                break
            except Exception as exc:
                kind = classify_error(exc)
                if kind == "fatal":
                    raise
                errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
                if attempt == self.max_retries:
                    if kind == "connection":
                        raise
                    break
                if kind == "connection":
                    self._sleep(self.backoff_s * 2**attempt)
        latency = time.perf_counter() - start

        if resp is None:
            result = ChatResult(text="", prompt_tokens=0, completion_tokens=0,
                                latency_s=latency, model=self.model, error=errors[-1])
        else:
            message = _get(resp, "message")
            result = ChatResult(
                text=strip_think(_get(message, "content") or ""),
                prompt_tokens=int(_get(resp, "prompt_eval_count") or 0),
                completion_tokens=int(_get(resp, "eval_count") or 0),
                latency_s=latency,
                model=self.model,
            )
        if self.logger is not None:
            extra: dict[str, Any] = {"params": dict(options)}
            if errors:
                extra["attempts"] = len(errors) + (resp is not None)
                extra["errors"] = errors
            if result.error is not None:
                extra["error"] = result.error
            self.logger.log(
                model=result.model,
                messages=messages,
                response=result.text,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_s=result.latency_s,
                context=context,
                **extra,
            )
        return result


def classify_error(exc: BaseException) -> str:
    """'connection' (Ollama unreachable), 'transient' (retry, then fail softly) or 'fatal'."""
    # ollama raises the builtin ConnectionError when httpx cannot connect.
    if type(exc) in (ConnectionError, ConnectionRefusedError):
        return "connection"
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):  # ollama.ResponseError (-1 = no status, e.g. stream error)
        return "transient" if status >= 500 or status < 0 else "fatal"
    if isinstance(exc, (TimeoutError, ConnectionError)):  # reset/aborted connections
        return "transient"
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return "fatal"
    if isinstance(exc, httpx.ConnectError):
        return "connection"
    if isinstance(exc, httpx.TransportError):  # timeouts, read errors, protocol errors
        return "transient"
    return "fatal"


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)
