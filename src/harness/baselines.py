"""Hand-made baseline harnesses (genotype files in `experiments/harnesses/`).

    from harness.baselines import load_all, load
    harnesses = load_all()          # {"zero_shot": genotype, "cot": ..., ...}
    g = load("react_python")

Each file is validated on load (`harness.dsl.load_genotype`).
"""

from __future__ import annotations

from pathlib import Path

from harness.dsl import Genotype, load_genotype

HARNESS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "harnesses"

# Ordered roughly by cost: the order used in tables and plots.
NAMES = ("zero_shot", "cot", "pot", "react_python", "reflexion", "plan_and_execute")


def path(name: str) -> Path:
    return HARNESS_DIR / f"{name}.yaml"


def load(name: str) -> Genotype:
    """Load and validate one baseline harness by name."""
    if name not in NAMES:
        raise KeyError(f"unknown baseline {name!r} (known: {', '.join(NAMES)})")
    return load_genotype(path(name))


def load_all() -> dict[str, Genotype]:
    """All baseline harnesses, validated, in `NAMES` order."""
    return {name: load(name) for name in NAMES}
