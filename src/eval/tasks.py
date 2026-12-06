"""Task records and the question-only view that harnesses receive.

A `Task` holds everything the evaluator needs, including the gold answer.
A `Problem` is the public view of a task: id, dataset and question text only.

Safeguard (see docs/plan.md, "Safeguards"): the harness interpreter must only
ever be given `Problem` objects (or the bare question string), never `Task`.
Gold answers and metadata such as GSM-Hard reference code stay inside
`eval`. Scoring happens here, after the harness has returned its answer text:

    for task in load_split("gsm_hard", "search"):
        answer_text = run_harness(genotype, task.problem())   # no gold
        correct = score(task, answer_text)                     # gold used here
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

GSM_HARD = "gsm_hard"
GAME24 = "game24"
DATASETS = (GSM_HARD, GAME24)


@dataclass(frozen=True, slots=True)
class Problem:
    """Question-only view of a task. Safe to pass to a harness."""

    id: str
    dataset: str
    question: str


@dataclass(frozen=True, slots=True)
class Task:
    """One evaluation item. Contains the gold answer: keep it inside `eval`.

    `answer` is the gold value: the numeric target for GSM-Hard, and the
    target value 24 for Game of 24 (any valid expression counts, see
    `eval.scoring`). `metadata` is read-only and dataset specific.
    """

    id: str
    dataset: str
    question: str
    answer: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def problem(self) -> Problem:
        """Return the question-only view that may be handed to a harness."""
        return Problem(id=self.id, dataset=self.dataset, question=self.question)

    def __repr__(self) -> str:  # keep gold out of logs that print tasks
        return f"Task(id={self.id!r}, dataset={self.dataset!r})"
