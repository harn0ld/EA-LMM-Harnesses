"""Small helpers shared by the experiment entry points and the packages.

- `utc_now()`: ISO-8601 UTC timestamp used in every JSONL log.
- `load_config(path, defaults)`: YAML config merged over `defaults`; nested
  dict defaults (e.g. `bootstrap`, `claude`) are merged one level deep.
- `mean(xs)`: arithmetic mean, 0.0 for an empty sequence.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: str | Path, defaults: dict[str, Any]) -> dict[str, Any]:
    """Read a YAML config and merge it over `defaults` (dict values one level deep)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a config must be a YAML mapping")
    merged = {**copy.deepcopy(defaults), **cfg}
    for key, default in defaults.items():
        if isinstance(default, dict):
            merged[key] = {**default, **(cfg.get(key) or {})}
    return merged


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0
