"""Tasks, splits and metrics.

Public interface:

    from eval import load_split, score
    tasks = load_split("gsm_hard", "search")     # list[Task], includes gold
    problem = tasks[0].problem()                  # Problem: id, dataset, question
    ok = score(tasks[0], harness_output_text)     # bool

Only `Problem` (or its question text) may reach a harness. `Task` carries the
gold answer and must stay inside the evaluator. See `eval.tasks`.
"""

from .datasets import load_dataset
from .scoring import check_24, extract_final_answer, extract_numeric_answer, parse_number, score
from .splits import load_split
from .tasks import DATASETS, GAME24, GSM_HARD, Problem, Task

__all__ = [
    "DATASETS",
    "GAME24",
    "GSM_HARD",
    "Problem",
    "Task",
    "check_24",
    "extract_final_answer",
    "extract_numeric_answer",
    "load_dataset",
    "load_split",
    "parse_number",
    "score",
]
