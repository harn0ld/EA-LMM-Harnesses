"""Fixed search/val/test splits.

Splits are drawn once from a saved seed and committed as JSON under
`data/splits/` (task ids + seed + source), so every run sees the same tasks.

- GSM-Hard: search 50 / val 100 / test 200, disjoint.
- Game of 24: test 100 (held-out transfer task, never used during evolution).

The test splits must not be used during evolution or for harness selection.

Regenerate (only if the spec changes) with:

    uv run python -m eval.make_splits
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .datasets import REPO_ROOT, SOURCES, load_dataset
from .tasks import GAME24, GSM_HARD, Task

SPLITS_DIR = REPO_ROOT / "data" / "splits"
SEED = 20260601

# Order matters: ids are taken from one shuffled list in this order.
SPLIT_SIZES: dict[str, dict[str, int]] = {
    GSM_HARD: {"search": 50, "val": 100, "test": 200},
    GAME24: {"test": 100},
}


def make_split_ids(
    dataset: str, n_total: int, sizes: dict[str, int], seed: int
) -> dict[str, list[str]]:
    """Draw disjoint splits of task ids `<dataset>-NNNN` for `n_total` rows.

    Deterministic in (dataset, n_total, sizes, seed). Ids in each split are
    sorted, so the file is readable and order does not depend on the draw.
    """
    if sum(sizes.values()) > n_total:
        raise ValueError(f"splits {sizes} need more than {n_total} tasks")
    rng = random.Random(f"{dataset}:{seed}")
    indices = rng.sample(range(n_total), sum(sizes.values()))
    splits, start = {}, 0
    for name, size in sizes.items():
        chosen = sorted(indices[start : start + size])
        splits[name] = [f"{dataset}-{i:04d}" for i in chosen]
        start += size
    return splits


def split_file(dataset: str, directory: Path | None = None) -> Path:
    return Path(directory or SPLITS_DIR) / f"{dataset}.json"


def write_split_file(dataset: str, directory: Path | None = None) -> Path:
    source = SOURCES[dataset]
    sizes = SPLIT_SIZES[dataset]
    payload = {
        "dataset": dataset,
        "seed": SEED,
        "n_total": source.size,
        "sizes": sizes,
        "source": {"url": source.url, "sha256": source.sha256},
        "splits": make_split_ids(dataset, source.size, sizes, SEED),
    }
    path = split_file(dataset, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def read_split_ids(dataset: str, split: str, directory: Path | None = None) -> list[str]:
    data = json.loads(split_file(dataset, directory).read_text(encoding="utf-8"))
    if split not in data["splits"]:
        raise KeyError(f"{dataset} has no split {split!r}; have {list(data['splits'])}")
    return list(data["splits"][split])


def load_split(
    dataset: str,
    split: str,
    *,
    raw_dir: Path | None = None,
    splits_dir: Path | None = None,
) -> list[Task]:
    """Return the tasks of a fixed split, in the order stored in the split file.

    Tasks include gold answers. Hand only `task.problem()` to a harness.
    """
    ids = read_split_ids(dataset, split, splits_dir)
    by_id = {task.id: task for task in load_dataset(dataset, raw_dir)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} split ids not in raw data, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]
