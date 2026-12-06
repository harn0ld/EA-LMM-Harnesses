import json
import sys
from pathlib import Path

import pytest

from eval import Problem, Task, score
from harness.client import ChatResult
from harness.dsl import InvalidGenotype, validate
from harness.interpreter import answer_key, extract_code, parse_verdict, run_harness
from harness.sandbox import SandboxResult

PROBLEM = Problem(id="gsm-1", dataset="gsm_hard", question="What is 6 * 7?")
TASK = Task(id="gsm-1", dataset="gsm_hard", question="What is 6 * 7?", answer=42.0)


class ScriptedClient:
    """Returns scripted replies in order and records every call."""

    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, *, temperature, max_tokens, seed=None, context=None):
        self.calls.append(
            {"messages": [dict(m) for m in messages], "temperature": temperature,
             "max_tokens": max_tokens, "seed": seed, "context": context}
        )
        if not self.replies:
            raise AssertionError("client called more often than scripted")
        reply = self.replies.pop(0)
        return ChatResult(text=reply, prompt_tokens=10, completion_tokens=5, latency_s=0.0, model="fake")


def ok_run(stdout):
    return SandboxResult(stdout=stdout, stderr="", exception=None, traceback=None, timed_out=False,
                         memory_exceeded=False, output_truncated=False, returncode=0, duration_s=0.01)


def err_run(exc):
    tb = f"Traceback (most recent call last):\n  File \"main.py\", line 1, in <module>\n{exc}"
    return SandboxResult(stdout="", stderr=tb, exception=exc, traceback=tb, timed_out=False,
                         memory_exceeded=False, output_truncated=False, returncode=1, duration_s=0.01)


class FakeSandbox:
    def __init__(self, results):
        self.results = list(results)
        self.codes = []

    def __call__(self, code, *, timeout_s, memory_mb):
        self.codes.append(code)
        return self.results.pop(0)


def code(src):
    return f"Let me compute.\n```python\n{src}\n```"


def run(genotype, replies, sandbox_results=(), **kw):
    client = ScriptedClient(replies)
    sandbox = FakeSandbox(sandbox_results)
    result = run_harness(genotype, PROBLEM, client, sandbox=sandbox, **kw)
    assert not client.replies, "unused scripted replies"
    assert not sandbox.results, "unused sandbox results"
    return result, client, sandbox


# --- genotypes resembling the hand-made baselines (#6) -------------------------

ZERO_SHOT = {"name": "zero_shot", "body": {"type": "cot", "prompt": "{question}\n\n{answer_format}"}}
COT = {"name": "cot", "body": {"type": "cot"}}
POT = {"name": "pot", "body": {"type": "run_python", "max_turns": 1, "final_from_stdout": True}}
REACT = {"name": "react_python", "body": {"type": "run_python", "max_turns": 4}}
REFLEXION = {
    "name": "reflexion",
    "body": {"type": "retry", "max_retries": 2, "body": {"type": "seq", "steps": [
        {"type": "run_python", "max_turns": 3},
        {"type": "verify", "method": "model"},
    ]}},
}
PLAN_EXECUTE = {
    "name": "plan_execute",
    "body": {"type": "seq", "steps": [
        {"type": "cot", "prompt": "Problem: {question}\n\nWrite a short numbered plan. Do not solve it yet."},
        {"type": "run_python", "prompt": "Now carry out the plan with Python code. {answer_format}"},
    ]},
}
SELF_CONSISTENCY = {
    "name": "self_consistency",
    "params": {"max_calls": 8},
    "body": {"type": "seq", "steps": [
        {"type": "sample_n", "n": 3, "temperature": 0.8, "body": {"type": "cot"}},
        {"type": "vote", "method": "majority"},
    ]},
}


def test_baseline_genotypes_are_valid():
    for g in (ZERO_SHOT, COT, POT, REACT, REFLEXION, PLAN_EXECUTE, SELF_CONSISTENCY):
        assert validate(g) == [], g["name"]


# --- cot ----------------------------------------------------------------------


def test_cot_single_call_and_costs():
    res, client, _ = run(COT, ["6*7 = 42.\nFinal answer: 42"], seed=5)
    assert res.answer.endswith("Final answer: 42")
    assert score(TASK, res.answer)
    assert (res.calls, res.prompt_tokens, res.completion_tokens, res.sandbox_runs) == (1, 10, 5, 0)
    assert res.total_tokens == 15
    call = client.calls[0]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 1024 and call["seed"] == 5
    assert call["context"] == {"genotype": "cot", "problem_id": "gsm-1", "block": "body"}
    prompt = call["messages"][-1]["content"]
    assert "What is 6 * 7?" in prompt and "Final answer" in prompt
    assert res.trace[0]["event"] == "model_call" and res.trace[0]["response"].endswith("42")
    json.dumps(res.to_dict())  # serializable for JSONL logs


def test_global_params_system_and_overrides():
    g = {"params": {"temperature": 0.3, "max_tokens": 200, "system": "You are terse.",
                    "answer_format": "Write 'Final answer: N'."},
         "body": {"type": "seq", "steps": [
             {"type": "cot", "prompt": "Plan: {question}"},
             {"type": "cot", "prompt": "Solve. {answer_format}", "temperature": 0.9, "max_tokens": 100},
         ]}}
    res, client, _ = run(g, ["plan", "Final answer: 42"])
    first, second = client.calls
    assert first["messages"][0] == {"role": "system", "content": "You are terse."}
    assert (first["temperature"], first["max_tokens"]) == (0.3, 200)
    assert (second["temperature"], second["max_tokens"]) == (0.9, 100)
    # the second cot continues the conversation
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "user"]
    assert second["messages"][-1]["content"] == "Solve. Write 'Final answer: N'."
    assert second["seed"] is None


def test_new_conversation_resets_history():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "cot", "new_conversation": True}]}}
    _, client, _ = run(g, ["a", "Final answer: 1"])
    assert len(client.calls[1]["messages"]) == 1


# --- run_python -----------------------------------------------------------------


def test_pot_uses_stdout_as_answer():
    res, client, sandbox = run(POT, [code("print(6*7)")], [ok_run("42\n")])
    assert sandbox.codes == ["print(6*7)"]
    assert res.answer.endswith("Final answer: 42")
    assert score(TASK, res.answer)
    assert (res.calls, res.sandbox_runs) == (1, 1)


def test_react_fixes_error_then_answers():
    replies = [code("print(6*x)"), code("print(6*7)"), "The output is 42.\nFinal answer: 42"]
    res, client, sandbox = run(REACT, replies, [err_run("NameError: name 'x' is not defined"), ok_run("42\n")])
    assert (res.calls, res.sandbox_runs) == (3, 2)
    assert score(TASK, res.answer)
    # the error was shown to the model, then the successful output
    second_prompt = client.calls[1]["messages"][-1]["content"]
    assert "NameError" in second_prompt and second_prompt.startswith("Output of your code:")
    assert "42" in client.calls[2]["messages"][-1]["content"]
    assert [m["role"] for m in client.calls[2]["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    events = [e["event"] for e in res.trace]
    assert events == ["model_call", "sandbox", "model_call", "sandbox", "model_call"]
    assert res.trace[1]["ok"] is False and "NameError" in res.trace[1]["result"]


def test_run_python_answer_without_code_stops_loop():
    res, _, sandbox = run(REACT, ["Easy. Final answer: 42"])
    assert res.calls == 1 and res.sandbox_runs == 0 and score(TASK, res.answer)


def test_run_python_stops_after_max_turns():
    g = {"body": {"type": "run_python", "max_turns": 2}}
    res, client, _ = run(g, [code("1/0"), code("2/0")],
                         [err_run("ZeroDivisionError: division by zero")] * 2)
    assert res.calls == 2 and res.sandbox_runs == 2
    assert not score(TASK, res.answer)


def test_extract_code():
    assert extract_code("x\n```python\na=1\n```\ny\n```py\nb=2\n```") == "b=2"
    assert extract_code("```\nprint(1)\n```") == "print(1)"
    assert extract_code("```python\nprint(1)\n") == "print(1)"  # unclosed fence
    assert extract_code("no code") is None


# --- retry ----------------------------------------------------------------------


def test_retry_on_missing_answer_with_note():
    g = {"body": {"type": "retry", "max_retries": 2, "body": {"type": "cot"}}}
    res, client, _ = run(g, ["I am not sure.", "Final answer: 42"])
    assert res.calls == 2 and score(TASK, res.answer)
    retry_prompt = client.calls[1]["messages"][-1]["content"]
    assert retry_prompt.startswith("A previous attempt failed.")
    assert "I am not sure." in retry_prompt and "Final answer" in retry_prompt
    assert len(client.calls[1]["messages"]) == 1  # conversation restored, not continued
    assert [e for e in res.trace if e["event"] == "retry"][0]["attempt"] == 1


def test_retry_gives_up_after_max_retries():
    g = {"body": {"type": "retry", "max_retries": 2, "note": "", "body": {"type": "cot"}}}
    res, client, _ = run(g, ["no", "no", "no"])
    assert res.calls == 3
    assert client.calls[1]["messages"][-1]["content"] == client.calls[0]["messages"][-1]["content"]


def test_no_retry_when_ok():
    g = {"body": {"type": "retry", "body": {"type": "cot"}}}
    res, _, _ = run(g, ["Final answer: 42"])
    assert res.calls == 1


# --- verify ---------------------------------------------------------------------


def test_reflexion_verify_model_rejects_then_accepts():
    replies = [
        "Final answer: 41",
        "6*7 is 42, not 41. VERDICT: INCORRECT",
        "Final answer: 42",
        "Looks right. VERDICT: CORRECT",
    ]
    res, client, _ = run(REFLEXION, replies)
    assert res.calls == 4 and score(TASK, res.answer)
    retry_prompt = client.calls[2]["messages"][-1]["content"]
    assert "not 41" in retry_prompt  # verifier feedback carried into the retry
    verdicts = [e["passed"] for e in res.trace if e["event"] == "verify"]
    assert verdicts == [False, True]


def test_verify_format_needs_no_call():
    g = {"body": {"type": "retry", "max_retries": 1,
                  "body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "verify", "method": "format"}]}}}
    res, _, _ = run(g, ["42", "Final answer: 42"])
    assert res.calls == 2


def test_verify_skips_model_when_no_answer():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "verify", "method": "model"}]}}
    res, _, _ = run(g, ["no idea"])
    assert res.calls == 1
    assert res.trace[-1] == {"event": "verify", "path": "body.steps[1]", "method": "model", "passed": False}


@pytest.mark.parametrize("stdout, passed", [("True\n", True), ("checking\nFalse\n", False)])
def test_verify_code(stdout, passed):
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "verify", "method": "code"}]}}
    res, client, sandbox = run(g, ["Final answer: 42", code("print(6*7 == 42)")], [ok_run(stdout)])
    assert sandbox.codes == ["print(6*7 == 42)"]
    assert "Final answer: 42" in client.calls[1]["messages"][-1]["content"]
    assert res.trace[-1]["passed"] is passed
    assert res.answer == "Final answer: 42"  # verify never changes the answer


def test_verify_code_error_fails():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "verify", "method": "code"}]}}
    res, _, _ = run(g, ["Final answer: 42", code("assert False")], [err_run("AssertionError")])
    assert res.trace[-1]["passed"] is False


def test_parse_verdict():
    assert parse_verdict("ok\nVERDICT: CORRECT") is True
    assert parse_verdict("**Verdict:** incorrect") is False
    assert parse_verdict("VERDICT: INCORRECT") is False
    assert parse_verdict("nothing") is None


# --- reflect --------------------------------------------------------------------


def test_reflect_revises():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "reflect", "rounds": 2}]}}
    replies = ["Final answer: 41", "Wrong product.", "Final answer: 42", "Now fine. VERDICT: CORRECT"]
    res, client, _ = run(g, replies)
    assert res.calls == 4 and score(TASK, res.answer)
    revise_prompt = client.calls[2]["messages"][-1]["content"]
    assert "Final answer: 41" in revise_prompt and "Wrong product." in revise_prompt
    assert "Final answer: 42" in client.calls[3]["messages"][-1]["content"]


def test_reflect_when_failed_skips_ok_state():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "reflect", "when": "failed"}]}}
    res, _, _ = run(g, ["Final answer: 42"])
    assert res.calls == 1


# --- sample_n + vote ------------------------------------------------------------


def test_self_consistency_majority():
    res, client, _ = run(SELF_CONSISTENCY, ["Final answer: 41", "Final answer: 42.0", "So **Final answer:** $42"],
                         seed=1)
    assert score(TASK, res.answer) and res.answer == "Final answer: 42.0"
    assert all(c["temperature"] == 0.8 for c in client.calls)
    assert [c["seed"] for c in client.calls] == [1, 2, 3]
    assert all(len(c["messages"]) == 1 for c in client.calls)  # independent samples
    vote = [e for e in res.trace if e["event"] == "vote"][0]
    assert vote["counts"] == {"41.0": 1, "42.0": 2}


def test_vote_prefers_ok_candidates_and_first_ok():
    g = {"body": {"type": "seq", "steps": [
        {"type": "sample_n", "n": 3, "body": {"type": "seq", "steps": [
            {"type": "cot"}, {"type": "verify", "method": "model"}]}},
        {"type": "vote", "method": "majority"},
    ]}}
    replies = ["Final answer: 41", "VERDICT: INCORRECT",
               "Final answer: 41", "VERDICT: INCORRECT",
               "Final answer: 42", "VERDICT: CORRECT"]
    res, _, _ = run(g, replies)
    assert score(TASK, res.answer)

    g["body"]["steps"][1] = {"type": "vote", "method": "first_ok"}
    res, _, _ = run(g, replies)
    assert score(TASK, res.answer)


def test_sample_n_without_vote_takes_first_ok():
    g = {"body": {"type": "sample_n", "n": 2, "temperature": None, "body": {"type": "cot"}}}
    res, client, _ = run(g, ["hmm", "Final answer: 42"])
    assert score(TASK, res.answer)
    assert client.calls[0]["temperature"] == 0.0  # null inherits the global temperature


def test_vote_without_candidates_is_noop():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "vote"}]}}
    res, _, _ = run(g, ["Final answer: 42"])
    assert res.answer == "Final answer: 42"


def test_answer_key():
    assert answer_key("Final answer: 1,000") == answer_key("Final answer: $1000.00") == 1000.0
    assert answer_key("Final answer: (10 - 4) * (13 - 9)") == "(10-4)*(13-9)"
    assert answer_key("no answer") is None


# --- composition, budget, safeguards --------------------------------------------


def test_plan_and_execute():
    replies = ["1. multiply", code("print(6*7)"), "Final answer: 42"]
    res, client, _ = run(PLAN_EXECUTE, replies, [ok_run("42\n")])
    assert score(TASK, res.answer)
    exec_msgs = client.calls[1]["messages"]
    assert exec_msgs[1] == {"role": "assistant", "content": "1. multiply"}
    assert exec_msgs[2]["content"].startswith("Now carry out the plan")


def test_budget_cap_stops_run():
    g = {"params": {"max_calls": 2}, "body": {"type": "seq", "steps": [
        {"type": "sample_n", "n": 4, "body": {"type": "cot"}}, {"type": "vote"}]}}
    res, _, _ = run(g, ["Final answer: 1", "Final answer: 2"])
    assert res.calls == 2 and res.budget_exhausted
    assert res.answer == "Final answer: 1"
    assert res.trace[-1]["event"] == "budget_exhausted"


def test_rejects_task_with_gold_and_invalid_genotype():
    with pytest.raises(TypeError):
        run_harness(COT, TASK, ScriptedClient([]))
    with pytest.raises(InvalidGenotype):
        run_harness({"body": {"type": "cot", "rounds": 3}}, PROBLEM, ScriptedClient([]))


def test_failure_trace_text():
    res, _, _ = run(REACT, [code("print(6*x)"), "Final answer: 41"], [err_run("NameError: x")])
    text = res.failure_trace()
    assert "PROMPT:" in text and "CODE RESULT (ok=False)" in text and "NameError" in text
    assert text.endswith("Final answer: 41")
    assert len(res.failure_trace(max_chars=300)) < 400


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="needs macOS sandbox-exec")
def test_pot_with_real_sandbox():
    client = ScriptedClient([code("print(6 * 7)")])
    res = run_harness(POT, PROBLEM, client)
    assert res.sandbox_runs == 1 and score(TASK, res.answer)


# --- failed model calls (OllamaClient gave up: empty text + error) -----------------


class FailingClient:
    """Every call fails the way `OllamaClient` reports a persistent transient error."""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, temperature, max_tokens, seed=None, context=None):
        self.calls += 1
        return ChatResult(text="", prompt_tokens=0, completion_tokens=0, latency_s=0.0, model="fake",
                          error="ResponseError: token repeat limit reached (status code: 500)")


@pytest.mark.parametrize("genotype", [ZERO_SHOT, COT, POT, REACT, REFLEXION, PLAN_EXECUTE,
                                      SELF_CONSISTENCY], ids=lambda g: g["name"])
def test_empty_failed_responses_are_a_wrong_answer_not_a_crash(genotype):
    client = FailingClient()
    res = run_harness(genotype, PROBLEM, client, sandbox=FakeSandbox([]), seed=0)
    assert not score(TASK, res.answer)
    assert res.calls == client.calls >= 1 and res.sandbox_runs == 0
    calls = [e for e in res.trace if e["event"] == "model_call"]
    assert calls and all("token repeat limit" in e["error"] for e in calls)
    assert "MODEL ERROR" in res.failure_trace()
