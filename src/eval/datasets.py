"""Raw dataset sources, download cache and parsers.

Raw files are downloaded once into `data/raw/` (gitignored) from URLs pinned
to a fixed revision and checked against a SHA-256 hash.

Sources:
- GSM-Hard (Gao et al., 2023, PAL): Hugging Face `reasoning-machines/gsm-hard`,
  file `gsmhardv2.jsonl`, 1319 rows with fields `input`, `code`, `target`.
- Game of 24: `24.csv` from the Tree of Thoughts repository
  (Yao et al., 2023, `princeton-nlp/tree-of-thought-llm`), 1362 puzzles
  sorted by human solve time (`Rank`).

Task ids are derived from the row position in the raw file, so they are
stable as long as the pinned file is unchanged: `gsm_hard-0000` is line 1 of
`gsmhardv2.jsonl`, `game24-0000` is the first data row of `24.csv` (Rank 1).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .tasks import GAME24, GSM_HARD, Task

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    sha256: str
    size: int  # number of tasks in the file


SOURCES: dict[str, Source] = {
    GSM_HARD: Source(
        filename="gsmhardv2.jsonl",
        url=(
            "https://huggingface.co/datasets/reasoning-machines/gsm-hard/resolve/"
            "960448f73503112d4226baeb8eb41d3fb5ae2506/gsmhardv2.jsonl"
        ),
        sha256="2032b0188a49ac0ec38cbe1e695e7d62d6dddc44bbb64f920728aca710e9ddef",
        size=1319,
    ),
    GAME24: Source(
        filename="24.csv",
        url=(
            "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/"
            "733b009f627f8e5c81c3e5461391d3aa3e0dd18f/src/tot/data/24/24.csv"
        ),
        sha256="b9f12b3e36d987a3c714c4cef17d89a137d7c59da26532fcfb93b4821d8111b5",
        size=1362,
    ),
}

GAME24_QUESTION = (
    "Use the numbers {numbers} and the operations +, -, *, / (with parentheses) "
    "to make 24. Use each number exactly once."
)


def raw_dir() -> Path:
    """Directory for raw downloads. Override with EA_LMM_RAW_DIR."""
    return Path(os.environ.get("EA_LMM_RAW_DIR", DEFAULT_RAW_DIR))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_raw(dataset: str, directory: Path | None = None) -> Path:
    """Return the path of the cached raw file, downloading it if missing.

    Raises ValueError if the file's hash does not match the pinned hash.
    """
    source = SOURCES[dataset]
    directory = Path(directory) if directory is not None else raw_dir()
    path = directory / source.filename
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(source.url, timeout=60) as response:
            tmp.write_bytes(response.read())
        tmp.replace(path)
    digest = _sha256(path)
    if digest != source.sha256:
        raise ValueError(
            f"{path}: sha256 {digest} does not match pinned {source.sha256}; "
            "delete the file to download it again"
        )
    return path


def parse_gsm_hard(path: Path) -> list[Task]:
    """Parse `gsmhardv2.jsonl`. Gold is `target`; `code` stays in metadata."""
    tasks = []
    with open(path, encoding="utf-8") as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            tasks.append(
                Task(
                    id=f"{GSM_HARD}-{index:04d}",
                    dataset=GSM_HARD,
                    question=row["input"].strip(),
                    answer=float(row["target"]),
                    metadata={"code": row["code"]},
                )
            )
    return tasks


def parse_game24(path: Path) -> list[Task]:
    """Parse the Tree of Thoughts `24.csv`."""
    tasks = []
    with open(path, encoding="utf-8", newline="") as f:
        for index, row in enumerate(csv.DictReader(f)):
            numbers = tuple(int(x) for x in row["Puzzles"].split())
            puzzle = " ".join(str(n) for n in numbers)
            tasks.append(
                Task(
                    id=f"{GAME24}-{index:04d}",
                    dataset=GAME24,
                    question=GAME24_QUESTION.format(numbers=puzzle),
                    answer=24.0,
                    metadata={
                        "numbers": numbers,
                        "rank": int(row["Rank"]),
                        "solved_rate": row["Solved rate"],
                    },
                )
            )
    return tasks


PARSERS = {GSM_HARD: parse_gsm_hard, GAME24: parse_game24}


def load_dataset(dataset: str, directory: Path | None = None) -> list[Task]:
    """Load every task of a dataset from the raw cache (downloads if needed)."""
    if dataset not in SOURCES:
        raise KeyError(f"unknown dataset {dataset!r}; expected one of {list(SOURCES)}")
    return PARSERS[dataset](fetch_raw(dataset, directory))
