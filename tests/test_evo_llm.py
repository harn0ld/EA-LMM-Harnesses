"""Budget guard, Claude client and LLM operators. The Anthropic client is fully
mocked: these tests make zero real API calls."""

import json
import multiprocessing as mp
import random
import threading
from types import SimpleNamespace

import pytest

from evo import budget as budget_mod
from evo.budget import (
    ABSOLUTE_MAX_USD,
    BudgetExceeded,
    BudgetGuard,
    SpendLedger,
    cost_usd,
    estimate_input_tokens,
    total_spend,
    worst_case_cost_usd,
)
from evo.claude import ClaudeClient
from evo.llm_operators import LLMOperators, parse_genotype
from harness.calllog import read_calls
from harness.dsl import validate

COT = {"name": "cot", "body": {"type": "cot"}}
PY = {"name": "pot", "body": {"type": "run_python", "max_turns": 1, "final_from_stdout": True}}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Never touch the real ledger; make any real Anthropic client fail."""
    monkeypatch.setattr(budget_mod, "DEFAULT_LEDGER", tmp_path / "default_ledger.jsonl")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import anthropic

    def _no_real_client(*a, **k):
        raise AssertionError("a real Anthropic client was constructed in a test")

    monkeypatch.setattr(anthropic, "Anthropic", _no_real_client)


def usage(inp=1000, out=500, w5=0, read=0):
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation=None,
        cache_creation_input_tokens=w5,
        cache_read_input_tokens=read,
    )


class FakeBackend:
    """Mimics `anthropic.Anthropic().messages.create`."""

    def __init__(self, replies, usage_=None, error=None):
        self.replies = list(replies)
        self.usage = usage_ or usage()
        self.error = error
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        text = self.replies.pop(0)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=text),
            ],
            stop_reason="end_turn",
            usage=self.usage,
            _request_id="req_test",
        )


def guard(tmp_path, **kw):
    return BudgetGuard(SpendLedger(tmp_path / "spend.jsonl"), **kw)


# --- pricing ----------------------------------------------------------------------


def test_cost_haiku_low_and_high_card():
    assert cost_usd("claude-haiku-5-5", usage(4000, 1500)) == pytest.approx(0.0004 + 0.00075)
    # cache tokens count toward the 100K threshold; above it the high card applies to everything
    u = usage(1000, 1000, read=100_000)
    assert cost_usd("claude-haiku-5-5", u) == pytest.approx((1000 * 0.5 + 100_000 * 0.05 + 1000 * 2.5) / 1e6)
    u = SimpleNamespace(
        input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=999,
        cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=1000, ephemeral_1h_input_tokens=1000),
    )
    assert cost_usd("claude-haiku-5-5", u) == pytest.approx((1000 * 0.125 + 1000 * 0.20) / 1e6)


def test_unknown_model_has_no_price():
    with pytest.raises(ValueError):
        cost_usd("claude-unknown", usage())


def test_worst_case_is_upper_bound():
    msgs = [{"role": "user", "content": "x" * 5000}]
    est = estimate_input_tokens("sys", msgs)
    assert est >= 5003
    wc = worst_case_cost_usd("claude-haiku-5-5", input_tokens=est, max_tokens=4096)
    assert wc >= cost_usd("claude-haiku-5-5", usage(5003, 4096))


# --- budget guard -------------------------------------------------------------------


def test_refuses_at_global_cap(tmp_path):
    g = guard(tmp_path, global_cap_usd=0.01)
    msgs = [{"role": "user", "content": "hi"}]
    spent = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(100):
            r = g.reserve("claude-haiku-5-5", system=None, messages=msgs, max_tokens=4096)
            r.settle(usage(1000, 4000))
            spent += 1
    assert 0 < spent < 100
    assert g.ledger.total() <= 0.01


def test_precheck_uses_worst_case_not_actual(tmp_path):
    # $0.001 cap; one call with max_tokens=4096 is worst-case ~$0.002 -> refused
    g = guard(tmp_path, global_cap_usd=0.001)
    with pytest.raises(BudgetExceeded):
        g.reserve("claude-haiku-5-5", system=None, messages=[{"role": "user", "content": "x"}], max_tokens=4096)
    # a small max_tokens fits
    r = g.reserve("claude-haiku-5-5", system=None, messages=[{"role": "user", "content": "x"}], max_tokens=100)
    assert r.worst_case_usd < 0.001
    assert g.ledger.records() and g.ledger.records()[0]["kind"] == "reserve"


def test_unsettled_reservation_counts_at_worst_case(tmp_path):
    g = guard(tmp_path)
    r = g.reserve("claude-haiku-5-5", system=None, messages=[{"role": "user", "content": "x"}], max_tokens=4096)
    s = g.ledger.summary()
    assert s.pending_usd == pytest.approx(r.worst_case_usd)
    r.settle(usage(10, 10))
    s = g.ledger.summary()
    assert s.pending_usd == 0 and s.total_usd == pytest.approx(cost_usd("claude-haiku-5-5", usage(10, 10)))


def test_ledger_persists_across_instances(tmp_path):
    path = tmp_path / "spend.jsonl"
    g1 = BudgetGuard(SpendLedger(path), global_cap_usd=0.01)
    g1.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=10).settle(usage(0, 18_000))  # $0.009
    g2 = BudgetGuard(SpendLedger(path), global_cap_usd=0.01)
    assert g2.ledger.total() == pytest.approx(0.009)
    assert total_spend(path) == pytest.approx(0.009)
    with pytest.raises(BudgetExceeded):
        g2.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=4096)


def test_per_run_cap(tmp_path):
    path = tmp_path / "spend.jsonl"
    a = BudgetGuard(SpendLedger(path), run_id="a", run_cap_usd=0.005)
    a.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=10).settle(usage(0, 8000))  # $0.004
    with pytest.raises(BudgetExceeded, match="run cap"):
        a.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=4096)
    b = BudgetGuard(SpendLedger(path), run_id="b", run_cap_usd=0.005)
    b.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=4096)


def test_global_cap_cannot_exceed_absolute_max(tmp_path):
    with pytest.raises(ValueError):
        guard(tmp_path, global_cap_usd=ABSOLUTE_MAX_USD + 1)
    assert guard(tmp_path).global_cap_usd == 30.0


def test_default_ledger_cannot_be_redirected(tmp_path, monkeypatch):
    """Choosing another ledger would reset the $30 cap: no env override, no config key."""
    assert SpendLedger().path == tmp_path / "default_ledger.jsonl"  # the fixture's stand-in
    monkeypatch.setenv("EA_LMM_SPEND_LEDGER", str(tmp_path / "fresh.jsonl"))
    assert SpendLedger().path == tmp_path / "default_ledger.jsonl"
    assert not hasattr(budget_mod, "LEDGER_ENV")
    assert budget_mod.default_ledger_path() == budget_mod.DEFAULT_LEDGER.expanduser()


def test_threads_never_exceed_cap(tmp_path):
    g = guard(tmp_path, global_cap_usd=0.02)
    refused = []

    def worker():
        for _ in range(20):
            try:
                r = g.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=4096)
            except BudgetExceeded:
                refused.append(1)
                return
            r.settle(usage(100, 4096))

    ts = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert refused
    assert g.ledger.total() <= 0.02


def _proc_worker(path, n):
    g = BudgetGuard(SpendLedger(path), global_cap_usd=0.02)
    for _ in range(n):
        try:
            g.reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=4096)  # never settled
        except BudgetExceeded:
            return


def test_processes_never_exceed_cap(tmp_path):
    path = str(tmp_path / "spend.jsonl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_proc_worker, args=(path, 20)) for _ in range(4)]
    [p.start() for p in ps]
    [p.join(60) for p in ps]
    total = SpendLedger(path).total()
    assert 0.015 < total <= 0.02


def test_cli_prints_total(tmp_path, capsys):
    BudgetGuard().reserve("claude-haiku-5-5", system=None, messages=[], max_tokens=10).settle(usage(0, 2000))
    assert budget_mod.main([]) == 0
    assert "$0.0010" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        budget_mod.main(["--ledger", str(tmp_path / "other.jsonl")])


# --- Claude client ------------------------------------------------------------------


def test_client_call_settles_and_logs(tmp_path):
    from harness.calllog import CallLogger

    backend = FakeBackend(["hello"], usage(4000, 1500))
    g = guard(tmp_path, run_id="r1")
    c = ClaudeClient(budget=g, backend=backend, logger=CallLogger(tmp_path / "calls.jsonl"))
    res = c.complete([{"role": "user", "content": "hi"}], system="sys", context={"gen": 1})
    assert res.text == "hello"
    assert res.cost_usd == pytest.approx(0.00115)
    kw = backend.calls[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["thinking"] == {"type": "disabled"} and kw["output_config"] == {"effort": "low"}
    assert "temperature" not in kw
    assert g.ledger.total() == pytest.approx(0.00115)
    rec = read_calls(tmp_path / "calls.jsonl")[0]
    assert rec["cost_usd"] == pytest.approx(0.00115) and rec["context"] == {"gen": 1}
    assert rec["messages"][0] == {"role": "system", "content": "sys"}


def test_client_refuses_before_calling(tmp_path):
    backend = FakeBackend(["never"])
    c = ClaudeClient(budget=guard(tmp_path, global_cap_usd=0.0001), backend=backend)
    with pytest.raises(BudgetExceeded):
        c.complete([{"role": "user", "content": "hi"}])
    assert backend.calls == []


def test_client_error_handling(tmp_path):
    class Err(Exception):
        def __init__(self, status):
            self.status_code = status

    g = guard(tmp_path)
    with pytest.raises(Err):
        ClaudeClient(budget=g, backend=FakeBackend([], error=Err(400))).complete([{"role": "user", "content": "x"}])
    assert g.ledger.total() == 0  # rejected request released
    with pytest.raises(Err):
        ClaudeClient(budget=g, backend=FakeBackend([], error=Err(529))).complete([{"role": "user", "content": "x"}])
    assert g.ledger.total() > 0  # unknown outcome stays reserved at worst case


def test_default_backend_is_not_built_without_key_in_tests(tmp_path):
    with pytest.raises(AssertionError, match="real Anthropic client"):
        ClaudeClient(budget=guard(tmp_path))


# --- parsing ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"name": "x", "body": {"type": "cot"}}\n```',
        'I changed it.\n```\n{"name": "x", "body": {"type": "cot"}}\n```\nDone.',
        'Here: {"name": "x", "body": {"type": "cot", "prompt": "Q: {question} {answer_format} }"}} ok',
        '{"genotype": {"name": "x", "body": {"type": "cot"}}}',
        "```yaml\nname: x\nbody:\n  type: cot\n```",
        '{"type": "cot"}',
    ],
)
def test_parse_genotype_variants(text):
    g = parse_genotype(text)
    assert g is not None and g["body"]["type"] == "cot"


def test_parse_genotype_garbage():
    assert parse_genotype("sorry, no") is None


# --- LLM operators ------------------------------------------------------------------


def make_ops(tmp_path, replies, **kw):
    from harness.calllog import CallLogger

    backend = FakeBackend(replies)
    client = ClaudeClient(budget=guard(tmp_path), backend=backend, logger=CallLogger(tmp_path / "calls.jsonl"))
    return LLMOperators(client, rng=random.Random(0), **kw), backend


def fenced(g):
    return "Changed.\n```json\n" + json.dumps(g) + "\n```"


def test_llm_mutation_valid_first_try(tmp_path):
    ops, backend = make_ops(tmp_path, [fenced(PY)])
    trace = SimpleNamespace(failure_trace=lambda max_chars: "PROMPT: q\nRESPONSE: wrong")
    out = ops.mutate(COT, failures=[trace, "plain trace text"])
    assert out.source == "llm" and out.genotype == PY and out.attempts == 1
    prompt = backend.calls[0]["messages"][0]["content"]
    assert "RESPONSE: wrong" in prompt and "plain trace text" in prompt and '"cot"' in prompt
    assert "run_python" in backend.calls[0]["system"]
    assert len(read_calls(tmp_path / "calls.jsonl")) == 1


def test_llm_mutation_retries_with_errors(tmp_path):
    bad = {"body": {"type": "cot", "max_tokens": 99999}}
    ops, backend = make_ops(tmp_path, ["no json here", fenced(bad), fenced(PY)])
    out = ops.mutate(COT)
    assert out.source == "llm" and out.attempts == 3 and len(out.errors) == 2
    last = backend.calls[2]["messages"]
    assert last[-1]["role"] == "user" and "out of range" in last[-1]["content"]
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]


def test_llm_mutation_falls_back_after_max_attempts(tmp_path):
    ops, backend = make_ops(tmp_path, ["junk", fenced(COT)], max_attempts=2)
    out = ops.mutate(COT)
    assert out.source == "fallback" and len(backend.calls) == 2
    assert validate(out.genotype) == []
    assert "identical" in out.errors[1][0]


def test_llm_mutation_no_fallback_raises(tmp_path):
    ops, _ = make_ops(tmp_path, ["junk"], max_attempts=1, fallback=False)
    with pytest.raises(ValueError):
        ops.mutate(COT)


def test_llm_crossover(tmp_path):
    child = {"name": "child", "body": {"type": "seq", "steps": [PY["body"], {"type": "verify"}]}}
    ops, backend = make_ops(tmp_path, [fenced(child)])
    out = ops.crossover(COT, PY, ["fail a"], ["fail b"])
    assert out.source == "llm" and out.genotype == child
    content = backend.calls[0]["messages"][0]["content"]
    assert "Parent A" in content and "fail b" in content


def test_llm_operator_stops_on_budget(tmp_path):
    backend = FakeBackend([fenced(PY)])
    client = ClaudeClient(budget=guard(tmp_path, global_cap_usd=0.0001), backend=backend)
    with pytest.raises(BudgetExceeded):
        LLMOperators(client, rng=random.Random(0)).mutate(COT)
    assert backend.calls == []


def test_prompt_tokens_helper():
    u = SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation=None,
                        cache_creation_input_tokens=20, cache_read_input_tokens=30)
    assert budget_mod.prompt_tokens(u) == 60
    assert budget_mod.prompt_tokens(budget_mod.usage_tokens(u)) == 60


def test_claude_config_normalised():
    from evo.claude import DEFAULT_MODEL, DEFAULT_RUN_CAP_USD, ClaudeConfig

    c = ClaudeConfig.from_dict({"model": None, "run_cap_usd": None, "max_tokens": "2048"})
    assert c == ClaudeConfig(DEFAULT_MODEL, DEFAULT_RUN_CAP_USD, 2048, 3)
    assert ClaudeConfig.from_dict(None) == ClaudeConfig()
    for bad in ({"ledger": "/tmp/x.jsonl"}, {"run_cap_usd": 0}, {"max_attempts": -1}):
        with pytest.raises(ValueError):
            ClaudeConfig.from_dict(bad)
