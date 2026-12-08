"""Hard spend limit for the Claude API (the LLM mutator).

The user allows at most `ABSOLUTE_MAX_USD` ($30) of Claude API spend, ever,
across every run, worktree and process. The account's own limit is higher,
so this module enforces it:

- One persistent, append-only JSONL ledger at a single fixed path outside
  the repository: `~/.ea-lmm/api_spend.jsonl`. There is deliberately no
  environment variable, config key or CLI flag that points production code
  at another ledger: choosing a fresh ledger would reset the $30 cap.
  `SpendLedger(path=...)` exists for tests only (temporary ledgers).
- Before every call, `BudgetGuard.reserve` takes an exclusive file lock,
  sums the ledger and refuses (raises `BudgetExceeded`) if
  spent + worst-case cost of this call would exceed the global cap or the
  optional per-run cap. Otherwise it appends a `reserve` record holding the
  worst-case cost, so concurrent threads and processes see it at once.
- After the call, `Reservation.settle(usage)` appends a `settle` record with
  the actual cost computed from the response usage (input, output including
  thinking, cache writes and cache reads) with the official price table.
  An unsettled reservation (crash, network error) keeps counting at its
  worst-case cost, so errors can only over-count.

    python -m evo.budget          # prints the total spend and the caps
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from harness.util import utc_now

ABSOLUTE_MAX_USD = 30.0
DEFAULT_GLOBAL_CAP_USD = ABSOLUTE_MAX_USD
DEFAULT_LEDGER = Path("~/.ea-lmm/api_spend.jsonl")

# --- prices ---------------------------------------------------------------------


@dataclass(frozen=True)
class PriceCard:
    """USD per million tokens."""

    input: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float
    output: float


@dataclass(frozen=True)
class ModelPrice:
    """`low` applies to requests whose prompt (all input tokens, cache reads and
    writes included) is at most `threshold` tokens; `high` applies to the
    whole request above it."""

    threshold: int
    low: PriceCard
    high: PriceCard

    def card(self, prompt_tokens: int) -> PriceCard:
        return self.low if prompt_tokens <= self.threshold else self.high


def _card(inp: float, out: float) -> PriceCard:
    # Standard cache multipliers: 5m write 1.25x, 1h write 2x, read 0.1x input.
    return PriceCard(inp, inp * 1.25, inp * 2.0, inp * 0.1, out)


# Official Claude API first-party prices (platform.claude.com pricing page,
# checked 2026-12-06). Haiku 5.5 has both cards verified. For Sonnet/Opus 5.5
# only the base card was checked; their >100K card mirrors Haiku's 5x ratio.
PRICES: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(
        100_000,
        PriceCard(0.10, 0.125, 0.20, 0.01, 0.50),
        PriceCard(0.50, 0.625, 1.00, 0.05, 2.50),
    ),
    "claude-sonnet-5-5": ModelPrice(100_000, _card(2.0, 10.0), _card(10.0, 50.0)),
    "claude-opus-5-5": ModelPrice(100_000, _card(4.0, 20.0), _card(20.0, 100.0)),
}


def model_price(model: str) -> ModelPrice:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"no price for model {model!r}; add it to evo.budget.PRICES") from None


def _get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def usage_tokens(usage: Any) -> dict[str, int]:
    """Token counts from an `anthropic.types.Usage` (or a dict / namespace)."""
    cc = _get(usage, "cache_creation")
    if cc is not None:
        w5 = _get(cc, "ephemeral_5m_input_tokens") or 0
        w1 = _get(cc, "ephemeral_1h_input_tokens") or 0
    else:
        w5 = _get(usage, "cache_creation_input_tokens") or 0
        w1 = 0
    return {
        "input_tokens": int(_get(usage, "input_tokens") or 0),
        "cache_write_5m_tokens": int(w5),
        "cache_write_1h_tokens": int(w1),
        "cache_read_tokens": int(_get(usage, "cache_read_input_tokens") or 0),
        "output_tokens": int(_get(usage, "output_tokens") or 0),  # includes thinking
    }


def prompt_tokens(usage: Any) -> int:
    """All prompt-side tokens of a response: uncached input, cache writes and cache reads."""
    t = usage if isinstance(usage, dict) and "cache_write_5m_tokens" in usage else usage_tokens(usage)
    return t["input_tokens"] + t["cache_write_5m_tokens"] + t["cache_write_1h_tokens"] + t["cache_read_tokens"]


def cost_usd(model: str, usage: Any) -> float:
    """Actual cost of one response from its usage."""
    t = usage_tokens(usage)
    p = model_price(model).card(prompt_tokens(t))
    return (
        t["input_tokens"] * p.input
        + t["cache_write_5m_tokens"] * p.cache_write_5m
        + t["cache_write_1h_tokens"] * p.cache_write_1h
        + t["cache_read_tokens"] * p.cache_read
        + t["output_tokens"] * p.output
    ) / 1e6


def estimate_input_tokens(system: str | None, messages: list[dict[str, Any]]) -> int:
    """Upper bound on input tokens: UTF-8 bytes of all text plus overhead.

    A token is at least one byte for practical purposes, so this never
    under-estimates.
    """
    n = len((system or "").encode("utf-8"))
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            n += len(content.encode("utf-8"))
        else:
            n += len(json.dumps(content, ensure_ascii=False).encode("utf-8"))
        n += 16  # role and message framing
    return n + 64


def worst_case_cost_usd(model: str, *, input_tokens: int, max_tokens: int) -> float:
    """Cost if the model reads `input_tokens` uncached and writes `max_tokens`."""
    p = model_price(model).card(input_tokens)
    return (input_tokens * p.input + max_tokens * p.output) / 1e6


# --- ledger ---------------------------------------------------------------------


def default_ledger_path() -> Path:
    """The one production ledger. Not configurable (see the module docstring)."""
    return DEFAULT_LEDGER.expanduser()


class BudgetExceeded(RuntimeError):
    """Raised before a call that could push spend over a cap."""


@dataclass(frozen=True)
class SpendSummary:
    total_usd: float
    settled_usd: float
    pending_usd: float  # unsettled reservations, counted at worst case
    calls: int
    by_run: dict[str, float]


class SpendLedger:
    """Append-only JSONL ledger shared by every process (file lock).

    `path` is for tests only (a temporary ledger). Production code always uses
    `SpendLedger()`, i.e. `default_ledger_path()`; never expose `path` through
    a config file, environment variable or CLI flag.
    """

    _thread_locks: dict[str, threading.Lock] = {}
    _thread_locks_guard = threading.Lock()

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_ledger_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        key = str(self.path.resolve())
        with SpendLedger._thread_locks_guard:
            self._tlock = SpendLedger._thread_locks.setdefault(key, threading.Lock())

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Exclusive lock across threads (in-process) and processes (flock)."""
        with self._tlock, self.lock_path.open("a") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def append(self, record: dict[str, Any]) -> None:
        """Append one record. Call while holding `locked()` if it must be
        atomic with a preceding read."""
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    # A torn line can only come from a crash mid-write; refuse
                    # to guess rather than silently drop spend.
                    raise RuntimeError(f"corrupt spend ledger line in {self.path}: {line[:200]!r}")
        return out

    def summary(self) -> SpendSummary:
        reserved: dict[str, dict[str, Any]] = {}
        settled: dict[str, float] = {}
        extra = 0.0
        by_run: dict[str, float] = {}
        for r in self.records():
            kind = r.get("kind")
            if kind == "reserve":
                reserved[r["id"]] = r
            elif kind == "settle":
                settled[r["id"]] = float(r["usd"])
                if r["id"] not in reserved:  # settle without reserve: still counts
                    extra += float(r["usd"])
                    run = r.get("run_id") or "-"
                    by_run[run] = by_run.get(run, 0.0) + float(r["usd"])
        settled_total = extra
        pending = 0.0
        for rid, r in reserved.items():
            usd = settled.get(rid)
            run = r.get("run_id") or "-"
            if usd is None:
                usd = float(r["usd"])
                pending += usd
            else:
                settled_total += usd
            by_run[run] = by_run.get(run, 0.0) + usd
        return SpendSummary(
            total_usd=settled_total + pending,
            settled_usd=settled_total,
            pending_usd=pending,
            calls=len(reserved),
            by_run=by_run,
        )

    def total(self, run_id: str | None = None) -> float:
        s = self.summary()
        return s.total_usd if run_id is None else s.by_run.get(run_id, 0.0)


def total_spend(path: str | Path | None = None) -> float:
    """Total Claude API spend recorded in the ledger (USD). `path`: tests only."""
    return SpendLedger(path).total()


# --- guard ----------------------------------------------------------------------


@dataclass
class Reservation:
    guard: "BudgetGuard"
    id: str
    model: str
    worst_case_usd: float
    settled: bool = False

    def settle(self, usage: Any) -> float:
        """Record the actual cost from `usage`; returns it."""
        usd = cost_usd(self.model, usage)
        self._write(usd, usage_tokens(usage))
        return usd

    def release(self, reason: str) -> None:
        """Record zero cost (only for calls the API certainly did not bill,
        e.g. a 4xx rejection)."""
        self._write(0.0, {"released": reason})

    def _write(self, usd: float, details: dict[str, Any]) -> None:
        if self.settled:
            raise RuntimeError(f"reservation {self.id} already settled")
        self.settled = True
        with self.guard.ledger.locked():
            self.guard.ledger.append(
                {
                    "ts": utc_now(),
                    "kind": "settle",
                    "id": self.id,
                    "run_id": self.guard.run_id,
                    "model": self.model,
                    "usd": usd,
                    "worst_case_usd": self.worst_case_usd,
                    **details,
                }
            )


class BudgetGuard:
    """Refuses Claude calls that could exceed the global or per-run cap.

    `global_cap_usd` may be lowered but never raised above `ABSOLUTE_MAX_USD`.
    `run_cap_usd` (optional) limits spend recorded under `run_id`.
    `ledger` is for tests only; production code leaves it None (the fixed ledger).
    """

    def __init__(
        self,
        ledger: SpendLedger | None = None,
        *,
        global_cap_usd: float = DEFAULT_GLOBAL_CAP_USD,
        run_cap_usd: float | None = None,
        run_id: str | None = None,
    ) -> None:
        if global_cap_usd > ABSOLUTE_MAX_USD:
            raise ValueError(f"global cap ${global_cap_usd} exceeds the absolute maximum ${ABSOLUTE_MAX_USD}")
        if run_cap_usd is not None and run_id is None:
            raise ValueError("run_cap_usd needs a run_id")
        self.ledger = ledger if ledger is not None else SpendLedger()
        self.global_cap_usd = global_cap_usd
        self.run_cap_usd = run_cap_usd
        self.run_id = run_id

    def reserve(
        self,
        model: str,
        *,
        system: str | None,
        messages: list[dict[str, Any]],
        max_tokens: int,
    ) -> Reservation:
        """Check the caps against the worst case of this call and reserve it.

        Raises `BudgetExceeded` if the call could push spend over a cap.
        """
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        worst = worst_case_cost_usd(
            model, input_tokens=estimate_input_tokens(system, messages), max_tokens=max_tokens
        )
        with self.ledger.locked():
            s = self.ledger.summary()
            if s.total_usd + worst > self.global_cap_usd:
                raise BudgetExceeded(
                    f"Claude API global cap: spent ${s.total_usd:.4f} + worst case ${worst:.4f} "
                    f"> cap ${self.global_cap_usd:.2f} (ledger {self.ledger.path})"
                )
            if self.run_cap_usd is not None:
                run_spent = s.by_run.get(self.run_id or "-", 0.0)
                if run_spent + worst > self.run_cap_usd:
                    raise BudgetExceeded(
                        f"Claude API run cap ({self.run_id}): spent ${run_spent:.4f} + worst case "
                        f"${worst:.4f} > cap ${self.run_cap_usd:.2f}"
                    )
            rid = uuid.uuid4().hex
            self.ledger.append(
                {
                    "ts": utc_now(),
                    "kind": "reserve",
                    "id": rid,
                    "run_id": self.run_id,
                    "model": model,
                    "usd": worst,
                    "max_tokens": max_tokens,
                }
            )
        return Reservation(self, rid, model, worst)

    def remaining_usd(self) -> float:
        s = self.ledger.summary()
        left = self.global_cap_usd - s.total_usd
        if self.run_cap_usd is not None:
            left = min(left, self.run_cap_usd - s.by_run.get(self.run_id or "-", 0.0))
        return left


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=f"Print the Claude API spend recorded in {DEFAULT_LEDGER}.")
    ap.parse_args(argv)
    ledger = SpendLedger()
    s = ledger.summary()
    print(f"ledger:   {ledger.path}")
    print(f"total:    ${s.total_usd:.4f} of ${ABSOLUTE_MAX_USD:.2f} cap "
          f"(settled ${s.settled_usd:.4f}, pending ${s.pending_usd:.4f}, {s.calls} calls)")
    print(f"left:     ${ABSOLUTE_MAX_USD - s.total_usd:.4f}")
    for run, usd in sorted(s.by_run.items()):
        print(f"  run {run}: ${usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
