"""Budget-guarded Claude client for the LLM mutator.

Every call goes through `BudgetGuard.reserve` (refuses if a cap could be
exceeded), is settled with its actual cost and is logged with `CallLogger`.

The API key comes from `ANTHROPIC_API_KEY` in the environment. This module
never reads `.env`; an entry point that wants it calls
`dotenv.load_dotenv()` before building a `ClaudeClient`.

Haiku 5.5 takes no temperature; thinking is on by default and billed as
output, so calls default to `effort="low"` with thinking disabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import Any, Mapping

from evo.budget import BudgetGuard, cost_usd, prompt_tokens, usage_tokens
from harness.calllog import CallLogger

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_RUN_CAP_USD = 3.0


@dataclass(frozen=True)
class ClaudeConfig:
    """The `claude:` section of an evolution config.

    `run_cap_usd` limits this run's spend; the global $30 cap always applies.
    There is no ledger setting on purpose (see `evo.budget`).
    """

    model: str = DEFAULT_MODEL
    run_cap_usd: float = DEFAULT_RUN_CAP_USD
    max_tokens: int = 4096
    max_attempts: int = 3

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "ClaudeConfig":
        """Build from a config mapping; None values mean "default"; unknown keys raise."""
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown claude config keys {sorted(unknown)}; known: {sorted(known)}")
        kw = {k: v for k, v in d.items() if v is not None}
        cfg = cls(**kw)
        cfg = cls(model=str(cfg.model), run_cap_usd=float(cfg.run_cap_usd),
                  max_tokens=int(cfg.max_tokens), max_attempts=int(cfg.max_attempts))
        if cfg.run_cap_usd <= 0 or cfg.max_tokens <= 0 or cfg.max_attempts <= 0:
            raise ValueError(f"claude config values must be positive: {cfg}")
        return cfg


@dataclass(frozen=True)
class ClaudeResult:
    text: str
    stop_reason: str | None
    usage: dict[str, int]
    cost_usd: float
    latency_s: float
    model: str


class ClaudeClient:
    """Thin wrapper over `anthropic.Anthropic().messages.create`.

    `backend` is anything with a compatible `.messages.create`; it defaults
    to `anthropic.Anthropic(max_retries=..., timeout=...)`. Tests inject a fake.
    """

    def __init__(
        self,
        *,
        budget: BudgetGuard,
        model: str = DEFAULT_MODEL,
        logger: CallLogger | None = None,
        backend: Any | None = None,
        max_tokens: int = 4096,
        effort: str | None = "low",
        disable_thinking: bool = True,
        max_retries: int = 2,
        timeout_s: float = 120.0,
    ) -> None:
        self.budget = budget
        self.model = model
        self.logger = logger
        self.max_tokens = max_tokens
        self.effort = effort
        self.disable_thinking = disable_thinking
        if backend is None:
            import anthropic

            backend = anthropic.Anthropic(max_retries=max_retries, timeout=timeout_s)
        self.backend = backend

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> ClaudeResult:
        """One Messages API call. Raises `BudgetExceeded` before calling if a
        cap could be exceeded."""
        max_tokens = max_tokens or self.max_tokens
        reservation = self.budget.reserve(
            self.model, system=system, messages=messages, max_tokens=max_tokens
        )
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.disable_thinking:
            kwargs["thinking"] = {"type": "disabled"}
        t0 = time.monotonic()
        try:
            resp = self.backend.messages.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500 and status != 429:
                # Rejected request: not billed.
                reservation.release(f"http {status}")
            # Anything else stays reserved at worst case (conservative).
            raise
        latency = time.monotonic() - t0
        usd = reservation.settle(resp.usage)
        text = "".join(
            getattr(b, "text", "") for b in (resp.content or []) if getattr(b, "type", None) == "text"
        )
        tokens = usage_tokens(resp.usage)
        result = ClaudeResult(
            text=text,
            stop_reason=getattr(resp, "stop_reason", None),
            usage=tokens,
            cost_usd=usd,
            latency_s=latency,
            model=self.model,
        )
        if self.logger is not None:
            self.logger.log(
                model=self.model,
                messages=([{"role": "system", "content": system}] if system else []) + list(messages),
                response=text,
                prompt_tokens=prompt_tokens(tokens),
                completion_tokens=tokens["output_tokens"],
                latency_s=latency,
                context=context,
                cost_usd=usd,
                usage=tokens,
                stop_reason=result.stop_reason,
                max_tokens=max_tokens,
                request_id=getattr(resp, "_request_id", None),
            )
        return result


__all__ = ["ClaudeClient", "ClaudeConfig", "ClaudeResult", "DEFAULT_MODEL", "DEFAULT_RUN_CAP_USD", "cost_usd"]
