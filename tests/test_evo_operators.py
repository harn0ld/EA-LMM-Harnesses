import copy
import random

import pytest

from evo.operators import (
    add_block,
    block_slots,
    classical_mutation,
    mutate_params,
    remove_block,
    subtree_crossover,
    swap_block,
)
from harness.dsl import iter_blocks, validate

REACT = {
    "name": "react",
    "params": {"temperature": 0.0, "max_tokens": 512},
    "body": {
        "type": "retry",
        "max_retries": 1,
        "body": {
            "type": "seq",
            "steps": [
                {"type": "run_python", "max_turns": 4},
                {"type": "verify", "method": "format"},
            ],
        },
    },
}
COT = {"name": "cot", "body": {"type": "cot"}}
SC = {
    "name": "sc",
    "body": {
        "type": "seq",
        "steps": [{"type": "sample_n", "n": 5, "body": {"type": "cot"}}, {"type": "vote"}],
    },
}
PARENTS = [REACT, COT, SC]
MUTATIONS = [mutate_params, add_block, remove_block, swap_block, classical_mutation]


@pytest.mark.parametrize("op", MUTATIONS)
@pytest.mark.parametrize("parent", PARENTS)
def test_mutations_valid_pure_deterministic(op, parent):
    before = copy.deepcopy(parent)
    for seed in range(30):
        a = op(parent, random.Random(seed))
        b = op(parent, random.Random(seed))
        assert a == b
        assert validate(a) == []
    assert parent == before


@pytest.mark.parametrize("op", [mutate_params, add_block, swap_block])
def test_mutations_change_something(op):
    changed = sum(op(REACT, random.Random(s)) != REACT for s in range(20))
    assert changed == 20


def test_remove_block_on_single_leaf_returns_copy():
    child = remove_block(COT, random.Random(0))
    assert child == COT and child is not COT


def test_remove_block_shrinks():
    for s in range(20):
        child = remove_block(REACT, random.Random(s))
        assert len(list(iter_blocks(child))) < len(list(iter_blocks(REACT)))


def test_add_block_grows():
    for s in range(20):
        child = add_block(COT, random.Random(s))
        assert len(list(iter_blocks(child))) > 1


def test_mutate_params_stays_in_range_over_many_steps():
    rng = random.Random(1)
    g = SC
    for _ in range(300):
        g = mutate_params(g, rng)
        assert validate(g) == []


def test_crossover_valid_deterministic_and_mixes():
    seen_b_parts = 0
    for s in range(30):
        c1 = subtree_crossover(REACT, SC, random.Random(s))
        c2 = subtree_crossover(REACT, SC, random.Random(s))
        assert c1 == c2
        assert validate(c1) == []
        assert c1["params"] == REACT["params"]
        types = {b["type"] for _, b in iter_blocks(c1)}
        seen_b_parts += bool(types & {"sample_n", "vote"})
    assert seen_b_parts > 0


def test_block_slots_cover_all_blocks():
    assert len(block_slots(copy.deepcopy(REACT))) == len(list(iter_blocks(REACT)))


def test_long_random_walk_stays_valid():
    rng = random.Random(7)
    g = REACT
    for i in range(200):
        g = classical_mutation(g, rng) if i % 3 else subtree_crossover(g, SC, rng)
        assert validate(g) == []
