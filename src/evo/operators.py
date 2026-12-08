"""Classical evolutionary operators on harness genotypes (see `harness.dsl`).

All operators are pure: they deep-copy the parent(s), draw every random
choice from the given `random.Random` (same seed -> same offspring) and
return an offspring that passes `dsl.validate`. When an operator cannot
produce a valid, changed offspring in `max_attempts` tries it returns an
unchanged copy of the (first) parent.

    rng = random.Random(seed)
    child = mutate_params(g, rng)
    child = add_block(g, rng); child = remove_block(g, rng); child = swap_block(g, rng)
    child = subtree_crossover(a, b, rng)
    child = classical_mutation(g, rng)        # one of the four mutations at random
"""

from __future__ import annotations

import copy
import random
from typing import Any, Callable

from harness.dsl import (
    BLOCK_SCHEMAS,
    GLOBAL_SCHEMA,
    Block,
    Genotype,
    ParamSpec,
    validate,
)

Slot = tuple[Any, Any]  # (container, key): container[key] is a block

LEAF_TYPES = ("cot", "run_python", "verify", "reflect")
WRAPPER_TYPES = ("retry", "sample_n")

# --- tree helpers -----------------------------------------------------------------


def block_slots(genotype: Genotype) -> list[Slot]:
    """Every place that holds a block, depth-first, root (`genotype['body']`) first."""
    slots: list[Slot] = []

    def walk(container: Any, key: Any) -> None:
        slots.append((container, key))
        block = container[key]
        for name, spec in BLOCK_SCHEMAS.get(block.get("type"), {}).items():
            if spec.kind == "block" and isinstance(block.get(name), dict):
                walk(block, name)
            elif spec.kind == "blocks" and isinstance(block.get(name), list):
                for i in range(len(block[name])):
                    walk(block[name], i)

    walk(genotype, "body")
    return slots


def seq_lists(genotype: Genotype) -> list[list[Block]]:
    """The `steps` lists of every seq block."""
    return [c[k]["steps"] for c, k in block_slots(genotype) if c[k].get("type") == "seq"]


def _finish(parent: Genotype, child: Genotype) -> Genotype | None:
    """`child` if it is valid and differs from `parent`, else None."""
    if child == parent or validate(child):
        return None
    return child


def _attempt(
    parent: Genotype, op: Callable[[Genotype], Genotype | None], max_attempts: int
) -> Genotype:
    for _ in range(max_attempts):
        child = op(copy.deepcopy(parent))
        if child is not None and (out := _finish(parent, child)) is not None:
            return out
    return copy.deepcopy(parent)


def new_block(rng: random.Random, btype: str | None = None) -> Block:
    """A fresh leaf block (schema defaults, a few parameters randomized)."""
    btype = btype or rng.choice(LEAF_TYPES)
    block: Block = {"type": btype}
    if btype == "run_python":
        block["max_turns"] = rng.randint(1, 4)
    elif btype == "verify":
        block["method"] = rng.choice(BLOCK_SCHEMAS["verify"]["method"].choices)
    elif btype == "reflect":
        block["rounds"] = rng.randint(1, 2)
        block["when"] = rng.choice(BLOCK_SCHEMAS["reflect"]["when"].choices)
    return block


# --- parameter mutation -----------------------------------------------------------


def _mutable(spec: ParamSpec) -> bool:
    return spec.kind in ("int", "float", "bool", "choice")


def _random_value(spec: ParamSpec, rng: random.Random) -> Any:
    if spec.kind == "int":
        return rng.randint(int(spec.low), int(spec.high))
    if spec.kind == "float":
        return round(rng.uniform(spec.low, spec.high), 2)
    if spec.kind == "bool":
        return rng.random() < 0.5
    return rng.choice(spec.choices)


def mutate_value(spec: ParamSpec, current: Any, rng: random.Random) -> Any:
    """A new value for one parameter, within the schema's range."""
    if spec.optional:
        if current is None:
            return _random_value(spec, rng)
        if rng.random() < 0.15:
            return None
    if current is None:
        current = spec.default if spec.default is not None else _random_value(spec, rng)
    if spec.kind == "bool":
        return not current
    if spec.kind == "choice":
        others = [c for c in spec.choices if c != current]
        return rng.choice(others) if others else current
    lo, hi = spec.low, spec.high
    if spec.kind == "int":
        step = max(1, round((hi - lo) * 0.25))
        value = current + rng.choice((-1, 1)) * rng.randint(1, step)
        return int(min(hi, max(lo, value)))
    value = current + rng.gauss(0.0, (hi - lo) * 0.15)
    return round(min(hi, max(lo, value)), 2)


def mutate_params(genotype: Genotype, rng: random.Random, *, n: int = 1, max_attempts: int = 10) -> Genotype:
    """Change `n` numeric / bool / choice parameters (global or block), schema-driven."""

    def op(g: Genotype) -> Genotype:
        targets: list[tuple[dict, str, ParamSpec]] = []
        if g.get("params") is None:
            g["params"] = {}
        params = g["params"]
        targets += [(params, k, s) for k, s in GLOBAL_SCHEMA.items() if _mutable(s)]
        for c, k in block_slots(g):
            block = c[k]
            targets += [(block, name, s) for name, s in BLOCK_SCHEMAS[block["type"]].items() if _mutable(s)]
        for _ in range(n):
            holder, name, spec = rng.choice(targets)
            holder[name] = mutate_value(spec, holder.get(name, spec.default), rng)
        return g

    return _attempt(genotype, op, max_attempts)


# --- structural mutations ----------------------------------------------------------


def add_block(genotype: Genotype, rng: random.Random, *, max_attempts: int = 10) -> Genotype:
    """Insert a fresh leaf into a seq, or wrap a block in retry / sample_n(+vote)."""

    def op(g: Genotype) -> Genotype:
        slots = block_slots(g)
        kind = rng.choice(("insert", "insert", "retry", "sample_n"))
        if kind == "insert":
            seqs = seq_lists(g)
            if not seqs:  # make the root a seq first
                g["body"] = {"type": "seq", "steps": [g["body"]]}
                seqs = seq_lists(g)
            steps = rng.choice(seqs)
            steps.insert(rng.randint(0, len(steps)), new_block(rng))
            return g
        c, k = rng.choice(slots)
        if kind == "retry":
            c[k] = {"type": "retry", "body": c[k], "max_retries": rng.randint(1, 3)}
        else:
            sampled = {"type": "sample_n", "body": c[k], "n": rng.randint(2, 5)}
            c[k] = {"type": "seq", "steps": [sampled, {"type": "vote"}]}
        return g

    return _attempt(genotype, op, max_attempts)


def remove_block(genotype: Genotype, rng: random.Random, *, max_attempts: int = 10) -> Genotype:
    """Drop one step of a multi-step seq, or unwrap a retry / sample_n / one-step seq."""

    def op(g: Genotype) -> Genotype | None:
        options: list[tuple[str, Any, Any]] = []
        for c, k in block_slots(g):
            block = c[k]
            if block["type"] == "seq" and len(block["steps"]) > 1:
                options += [("drop", block["steps"], i) for i in range(len(block["steps"]))]
            if block["type"] in WRAPPER_TYPES or (block["type"] == "seq" and len(block["steps"]) == 1):
                options.append(("unwrap", c, k))
        if not options:
            return None
        what, c, k = rng.choice(options)
        if what == "drop":
            del c[k]
        else:
            block = c[k]
            c[k] = block["steps"][0] if block["type"] == "seq" else block["body"]
        return g

    return _attempt(genotype, op, max_attempts)


def swap_block(genotype: Genotype, rng: random.Random, *, max_attempts: int = 10) -> Genotype:
    """Swap two steps of a seq, or replace a leaf block with a fresh one of another type."""

    def op(g: Genotype) -> Genotype | None:
        multi = [s for s in seq_lists(g) if len(s) > 1]
        if multi and rng.random() < 0.5:
            steps = rng.choice(multi)
            i, j = rng.sample(range(len(steps)), 2)
            steps[i], steps[j] = steps[j], steps[i]
            return g
        leaves = [(c, k) for c, k in block_slots(g) if c[k]["type"] in LEAF_TYPES]
        if not leaves:
            return None
        c, k = rng.choice(leaves)
        c[k] = new_block(rng, rng.choice([t for t in LEAF_TYPES if t != c[k]["type"]]))
        return g

    return _attempt(genotype, op, max_attempts)


STRUCTURAL = (add_block, remove_block, swap_block)


def classical_mutation(genotype: Genotype, rng: random.Random) -> Genotype:
    """One of parameter / add / remove / swap mutation, chosen at random."""
    op = rng.choice((mutate_params, add_block, remove_block, swap_block))
    return op(genotype, rng)


# --- crossover ---------------------------------------------------------------------


def subtree_crossover(
    a: Genotype, b: Genotype, rng: random.Random, *, max_attempts: int = 10
) -> Genotype:
    """Replace a random subtree of `a` with a copy of a random subtree of `b`.

    Global parameters come from `a`. Returns a copy of `a` if no valid,
    different child is found.
    """
    donors = [c[k] for c, k in block_slots(b)]

    def op(g: Genotype) -> Genotype:
        c, k = rng.choice(block_slots(g))
        c[k] = copy.deepcopy(rng.choice(donors))
        return g

    return _attempt(a, op, max_attempts)
