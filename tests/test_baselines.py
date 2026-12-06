import pytest

from eval import Problem
from harness import run_harness, validate
from harness.baselines import HARNESS_DIR, NAMES, load, load_all
from harness.client import ChatResult
from harness.dsl import iter_blocks
from harness.sandbox import SandboxResult

PROBLEM = Problem(id="gsm-1", dataset="gsm_hard", question="What is 6 * 7?")


class EchoClient:
    """Replies with a code block for code prompts, else a final answer and a CORRECT verdict."""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, temperature, max_tokens, seed=None, context=None):
        self.calls += 1
        last = messages[-1]["content"]
        if "```python" in last and "Observation" not in last:
            text = "Thought: compute it.\n```python\nprint(6 * 7)\n```"
        else:
            text = "6 * 7 = 42\nFinal answer: 42\nVERDICT: CORRECT"
        return ChatResult(text=text, prompt_tokens=10, completion_tokens=5, latency_s=0.0, model="fake")


def fake_sandbox(code, *, timeout_s, memory_mb):
    return SandboxResult(stdout="42\n", stderr="", exception=None, traceback=None, timed_out=False,
                         memory_exceeded=False, output_truncated=False, returncode=0, duration_s=0.01)


def test_files_match_names():
    assert sorted(p.stem for p in HARNESS_DIR.glob("*.yaml")) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_baseline_validates(name):
    g = load(name)
    assert validate(g) == []
    assert g["name"] == name


def test_load_all_order():
    assert list(load_all()) == list(NAMES)


def test_unknown_name():
    with pytest.raises(KeyError):
        load("nope")


def test_methods_use_the_expected_blocks():
    types = {name: [b["type"] for _, b in iter_blocks(g)] for name, g in load_all().items()}
    assert types["zero_shot"] == ["cot"]
    assert types["cot"] == ["cot"]
    assert types["pot"] == ["run_python"]
    assert load("pot")["body"]["max_turns"] == 1
    assert types["react_python"] == ["run_python"]
    assert load("react_python")["body"]["max_turns"] > 1
    assert types["reflexion"] == ["retry", "seq", "cot", "verify"]
    assert types["plan_and_execute"] == ["seq", "cot", "cot"]


@pytest.mark.parametrize("name", NAMES)
def test_baseline_runs_end_to_end(name):
    client = EchoClient()
    res = run_harness(load(name), PROBLEM, client, sandbox=fake_sandbox)
    assert "Final answer: 42" in res.answer
    assert not res.budget_exhausted
    assert 1 <= res.calls <= load(name)["params"]["max_calls"]
