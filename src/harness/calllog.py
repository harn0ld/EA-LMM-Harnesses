"""Append-only JSONL log of model calls.

Model-agnostic: used for the Ollama executor and, later, for the Claude mutator.
One JSON object per line.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CallLogger:
    """Appends one JSON line per model call to `path`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
        context: dict[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Append one record. `extra` holds optional fields (e.g. sampling params)."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "messages": list(messages),
            "response": response,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": latency_s,
            "context": dict(context or {}),
            **extra,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return record


def read_calls(path: str | Path) -> list[dict[str, Any]]:
    """Read every record from a call log."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
