"""NSGA-II, evaluator, logging and the evolve.py entry point.

Fake executor (ModelClient) and fake sandbox; the Anthropic backend is mocked
and the spend ledger is a temp file. No real Ollama or Claude calls.
"""

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.tasks import GSM_HARD, Task
from evo import budget as budget_mod
from evo.nsga2 import (
    NSGA2,
    Evaluator,
    Fitness,
    Individual,
    NSGA2Config,
    crowding_distance,
    dominates,
    genotype_hash,
    non_dominated_sort,
    plot_fitness,
    random_genotype,
    read_generations,
    select_survivors,
)
from harness.baselines import load_all
from harness.client import ChatResult
from harness.dsl import validate
from harness.sandbox import SandboxResult

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Never touch the real ledger or .env; make any real Anthropic/Ollama client fail."""
    monkeypatch.setattr(budget_mod, "DEFAULT_LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import anthropic
    import dotenv
    import ollama

    def _forbidden(*a, **k):
        raise AssertionError("a real API client was constructed in a test")

    monkeypatch.setattr(anthropic, "Anthropic", _forbidden)
    monkeypatch.setattr(ollama, "Client", _forbidden)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


# --- fakes -------------------------------------------------------------------------


class FakeExecutor:
    """Answers 42 (correct) when the conversation mentions Python, else 1."""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, temperature, max_tokens, seed=None, context=None):
        self.calls += 1
        text = " ".join(m["content"] for m in messages)
        ans = 42 if "python" in text.lower() else 1
        return ChatResult(text=f"Final answer: {ans}", prompt_tokens=20, completion_tokens=5,
                          latency_s=0.0, model="fake")


def fake_sandbox(code, *, timeout_s, memory_mb):
    return SandboxResult(stdout="42\n", stderr="", exception=None, traceback=None, timed_out=False,
                         memory_exceeded=False, output_truncated=False, returncode=0, duration_s=0.0)


def tasks(n, prefix="t"):
    return [Task(id=f"{prefix}{i}", dataset=GSM_HARD, question=f"Question {i}?", answer=42.0)
            for i in range(n)]


class FakeClaude:
    """Mimics `anthropic.Anthropic().messages.create`; each reply is a fresh valid genotype."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        i = len(self.calls)
        g = {"name": "x", "body": {"type": "cot", "prompt": f"Variant {i}. Use Python mentally.\n"
                                                             "{question}\n{answer_format}"}}
        text = "Changed the prompt.\n```json\n" + json.dumps(g) + "\n```"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1000, output_tokens=300, cache_creation=None,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=0),
            _request_id="req_test",
        )


def classical_only(**kw):
    base = dict(pop_size=6, generations=2, minibatch_size=4, seed=1,
                operator_probs={"classical_mutation": 0.7, "classical_crossover": 0.3})
    return NSGA2Config(**{**base, **kw})


def make_algo(tmp_path, cfg, *, llm_ops=None, search=None, val=None):
    ev = Evaluator(FakeExecutor(), sandbox=fake_sandbox, log_path=tmp_path / "evaluations.jsonl", run_id="t")
    return NSGA2(cfg, ev, search or tasks(8), val_tasks=val if val is not None else tasks(5, "v"),
                 seeds=load_all(), llm_ops=llm_ops, out_dir=tmp_path, run_id="t", log=lambda s: None)


# --- pure NSGA-II --------------------------------------------------------------------


def test_dominates():
    assert dominates((0, 0), (1, 1))
    assert dominates((0, 1), (1, 1))
    assert not dominates((1, 1), (1, 1))
    assert not dominates((0, 2), (1, 1))


def test_non_dominated_sort():
    objs = [(1, 5), (2, 3), (3, 1), (2, 4), (4, 4), (5, 5), (2, 3)]
    fronts = non_dominated_sort(objs)
    assert [sorted(f) for f in fronts] == [[0, 1, 2, 6], [3], [4], [5]]


def test_crowding_distance():
    objs = [(0.0, 4.0), (1.0, 2.0), (2.0, 1.0), (4.0, 0.0)]
    d = crowding_distance(objs, [0, 1, 2, 3])
    assert math.isinf(d[0]) and math.isinf(d[3])
    assert d[1] == pytest.approx(2 / 4 + 3 / 4)
    assert d[2] == pytest.approx(3 / 4 + 2 / 4)
    assert all(math.isinf(v) for v in crowding_distance(objs, [1, 2]).values())


def test_select_survivors_elitist_with_crowding():
    # front 0: 0,1,2,3 (a line); front 1: 4
    objs = [(0.0, 4.0), (1.0, 3.0), (1.1, 2.9), (4.0, 0.0), (5.0, 5.0)]
    chosen = select_survivors(objs, 3)
    assert 4 not in chosen
    assert {0, 3} <= set(chosen)  # boundary points are kept
    assert sorted(select_survivors(objs, 5)) == [0, 1, 2, 3, 4]


def test_constraint_domination_puts_zero_accuracy_last():
    # (acc 0, cost 0) would be non-dominated on cost alone (pilot g4-37 / g5-48)
    objs = [(-0.0, 0.0), (-0.5, 1.0), (-0.6, 2.0), (-0.4, 3.0)]
    viol = [1.0, 0.0, 0.0, 0.0]
    assert [sorted(f) for f in non_dominated_sort(objs)] == [[0, 1, 2], [3]]
    assert [sorted(f) for f in non_dominated_sort(objs, viol)] == [[1, 2], [3], [0]]
    assert 0 not in select_survivors(objs, 3, viol)
    # all infeasible: still a valid ordering (same violation -> one front)
    assert [sorted(f) for f in non_dominated_sort(objs[:2], [1.0, 1.0])] == [[0, 1]]


# --- genotypes and fitness -------------------------------------------------------------


def test_genotype_hash_ignores_name_and_defaults():
    a = {"name": "a", "body": {"type": "cot"}}
    b = {"name": "b", "params": {}, "body": {"type": "cot", "new_conversation": False}}
    c = {"name": "a", "body": {"type": "cot", "temperature": 0.3}}
    assert genotype_hash(a) == genotype_hash(b)
    assert genotype_hash(a) != genotype_hash(c)


def test_random_genotypes_are_valid():
    rng = random.Random(0)
    for _ in range(50):
        assert validate(random_genotype(rng)) == []


def test_evaluator_caches_per_genotype_and_task(tmp_path):
    ex = FakeExecutor()
    ev = Evaluator(ex, sandbox=fake_sandbox, log_path=tmp_path / "e.jsonl")
    g = load_all()["cot"]
    fit, failures = ev.evaluate(g, tasks(3))
    assert fit.accuracy == 0.0 and fit.mean_calls == 1.0 and fit.mean_tokens == 25.0
    assert len(failures) == 3 and "FINAL ANSWER TEXT" in failures[0].failure_trace()
    calls = ex.calls
    ev.evaluate({**g, "name": "renamed"}, tasks(3))  # same hash -> cached
    assert ex.calls == calls
    ev.evaluate(g, tasks(4))  # one new task
    assert ex.calls == calls + 1
    assert len((tmp_path / "e.jsonl").read_text().splitlines()) == 4


# --- the algorithm ---------------------------------------------------------------------


def test_run_classical_logs_generations_and_selects_on_val(tmp_path):
    algo = make_algo(tmp_path, classical_only())
    result = algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    assert [r["gen"] for r in recs] == [0, 1, 2]
    assert [p["operator"] for p in recs[0]["population"]][:6] == [f"seed:{n}" for n in load_all()]
    for r in recs:
        assert len(r["population"]) == 6
        assert len(r["minibatch"]) == 4
        assert {"genotype", "accuracy", "cost", "rank", "operator", "hash"} <= set(r["population"][0])
        assert r["claude_spend_usd"] == 0.0
        assert any(p["rank"] == 0 for p in r["population"])
        # elite re-evaluation: every survivor was evaluated on this generation's minibatch
        for p in r["population"]:
            assert p["fitness"]["n_tasks"] == 4
            assert all((p["hash"], t) in algo.evaluator.cache for t in r["minibatch"])
    assert all(len(r["offspring"]) == 6 for r in recs[1:])
    ops = {o["operator"].split("+")[0] for r in recs[1:] for o in r["offspring"]}
    assert ops <= {"classical_mutation", "classical_crossover"}
    # final selection: best on val among the Pareto front
    assert result["val_tasks"] == [f"v{i}" for i in range(5)]
    front_val = [f["val"]["accuracy"] for f in result["front"]]
    assert result["best"]["val"]["accuracy"] == max(front_val)
    assert all(f["rank"] == 0 for f in result["front"])
    assert (tmp_path / "best.yaml").exists() and (tmp_path / "final.json").exists()
    png = plot_fitness(tmp_path / "generations.jsonl")
    assert png.exists() and png.stat().st_size > 0


def test_seeded_population_beats_or_matches_initial_best(tmp_path):
    algo = make_algo(tmp_path, classical_only(generations=3, minibatch_size=8))
    algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    # fixed 8-task minibatch == whole search set, so elitism makes best accuracy monotone
    best = [r["best_accuracy"] for r in recs]
    assert best == sorted(best)


def test_random_init(tmp_path):
    algo = make_algo(tmp_path, classical_only(init="random", generations=1))
    algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    assert all(p["operator"] == "random" for p in recs[0]["population"])


def test_resume_from_checkpoint(tmp_path):
    algo = make_algo(tmp_path, classical_only(generations=1))
    algo.run()
    algo2 = make_algo(tmp_path, classical_only(generations=2))
    assert algo2.resume()
    assert algo2.gen == 1
    runs_before = algo2.evaluator.runs
    algo2.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    assert [r["gen"] for r in recs] == [0, 1, 2]
    assert algo2.evaluator.runs > runs_before


def test_config_validation():
    with pytest.raises(ValueError):
        NSGA2Config(cost_metric="time")
    with pytest.raises(ValueError):
        NSGA2Config(operator_probs={"magic": 1.0})


def _ind(iid, acc, calls, phenotype):
    g = {"name": iid, "body": {"type": "cot", "prompt": f"{iid} {{question}} {{answer_format}}"}}
    ind = Individual(iid, g, genotype_hash(g), 0, "test")
    ind.fitness = Fitness(acc, calls, 10.0 * calls, 0.0, 15, phenotype)
    return ind


def test_select_removes_phenotypic_duplicates_and_infeasible(tmp_path):
    algo = make_algo(tmp_path, classical_only(pop_size=4))
    pool = [
        _ind("a", 0.333, 1.0, "P1"),  # parent
        _ind("b", 0.333, 1.0, "P1"),  # g2-22-like: same behaviour as a
        _ind("c", 0.333, 1.0, "P1"),
        _ind("d", 0.467, 1.93, "P2"),
        _ind("e", 0.467, 1.93, "P2"),  # g4-35-like duplicate of d
        _ind("f", 0.0, 0.0, "P3"),  # degenerate: no answer, no cost
        _ind("g", 0.2, 3.0, "P4"),  # distinct but dominated
    ]
    chosen = algo._select(pool)
    assert [i.id for i in chosen] == ["a", "d", "g", "f"]  # uniques first, oldest copy kept
    algo._rank(chosen)
    assert {i.id for i in chosen if i.rank == 0} == {"a", "d"}
    assert next(i for i in chosen if i.id == "f").rank == max(i.rank for i in chosen)
    # too few distinct phenotypes: duplicates fill the remaining slots
    algo.cfg.pop_size = 6
    assert [i.id for i in algo._select(pool)][:4] == ["a", "d", "g", "f"]
    assert len(algo._select(pool)) == 6


def test_phenotype_signature_ignores_unused_parameters(tmp_path):
    ex = FakeExecutor()
    ev = Evaluator(ex, sandbox=fake_sandbox)
    pot = load_all()["pot"]
    unused = json.loads(json.dumps(pot))
    unused["body"]["timeout_s"] = 8.03  # pilot g0-9: the fake sandbox never times out
    assert genotype_hash(pot) != genotype_hash(unused)
    f1, _ = ev.evaluate(pot, tasks(3))
    f2, _ = ev.evaluate(unused, tasks(3))
    f3, _ = ev.evaluate(load_all()["cot"], tasks(3))
    assert f1.phenotype and f1.phenotype == f2.phenotype != f3.phenotype


def test_tracking_subset_and_baselines_on_val(tmp_path):
    algo = make_algo(tmp_path, classical_only(track_size=3, minibatch_size=3))
    result = algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    track = recs[0]["track_tasks"]
    assert len(track) == 3 and all(r["track_tasks"] == track for r in recs)
    for r in recs:
        assert 0.0 <= r["track_best_accuracy"] <= 1.0
        assert all(p["track_accuracy"] is not None for p in r["population"])
        assert r["distinct_phenotypes"] >= 1 and "infeasible" in r
    phases = {json.loads(line)["phase"] for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()}
    assert {"search", "track", "val", "val_baseline"} <= phases
    # same tracking subset after a resume (own RNG, not the main stream)
    assert [t.id for t in make_algo(tmp_path, classical_only(track_size=3)).track_tasks] == track
    # hand-made baselines on the same val tasks
    assert [b["name"] for b in result["baselines"]] == list(load_all())
    assert all(b["val"]["n_tasks"] == 5 for b in result["baselines"])
    assert result["best_baseline"] in load_all()
    assert isinstance(result["beats_best_baseline"], bool)
    assert json.loads((tmp_path / "final.json").read_text())["baselines"] == result["baselines"]
    assert plot_fitness(tmp_path / "generations.jsonl").exists()


def test_no_zero_call_individuals(tmp_path):
    algo = make_algo(tmp_path, classical_only(generations=4))
    algo.run()
    for r in read_generations(tmp_path / "generations.jsonl"):
        for p in r["population"] + r["offspring"]:
            assert p["fitness"]["mean_calls"] > 0, p["genotype"]


# --- LLM operators via the entry point (mocked Claude) --------------------------------


def load_evolve():
    spec = importlib.util.spec_from_file_location("evolve", ROOT / "experiments" / "evolve.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evolve"] = mod
    spec.loader.exec_module(mod)
    return mod


def pilot_cfg(evolve, **kw):
    cfg = evolve.load_config(ROOT / "experiments" / "pilot_1.7b.yaml")
    cfg.update(pop_size=6, generations=2, minibatch_size=4, val_size=3, val_max_candidates=2, seed=3)
    cfg.update(kw)
    return cfg


def test_pilot_config_loads():
    evolve = load_evolve()
    cfg = evolve.load_config(ROOT / "experiments" / "pilot_1.7b.yaml")
    ncfg = evolve.nsga2_config(cfg)
    assert cfg["model"] == "qwen3:1.7b"
    assert evolve.uses_llm(ncfg) and ncfg.init == "baselines"
    assert cfg["claude"]["run_cap_usd"] == 3.0


def test_evolve_with_mocked_claude(tmp_path, monkeypatch):
    evolve = load_evolve()
    import dotenv

    import evo.claude as claude_mod

    order = []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: order.append("dotenv"))
    real_init = claude_mod.ClaudeClient.__init__
    caps = []

    def spy_init(self, *, budget, **kw):
        order.append("claude")
        caps.append((budget.run_cap_usd, budget.global_cap_usd, budget.run_id))
        real_init(self, budget=budget, **kw)

    monkeypatch.setattr(claude_mod.ClaudeClient, "__init__", spy_init)
    cfg = pilot_cfg(evolve, claude={"run_cap_usd": None})  # None -> default $3
    backend = FakeClaude()
    out = tmp_path / "run1"
    result = evolve.run(cfg, out, executor=FakeExecutor(), claude_backend=backend, sandbox=fake_sandbox,
                        search_tasks=tasks(8), val_tasks=tasks(5, "v"))
    assert order[:2] == ["dotenv", "claude"]
    assert caps == [(3.0, budget_mod.ABSOLUTE_MAX_USD, "run1")]
    assert backend.calls, "LLM operators were never used"
    recs = read_generations(out / "generations.jsonl")
    ops = [o["operator"] for r in recs[1:] for o in r["offspring"]]
    assert any(op.startswith("llm_") for op in ops)
    assert recs[-1]["claude_spend_usd"] > 0
    assert recs[-1]["claude_spend_usd"] >= recs[1]["claude_spend_usd"]
    mutator_log = (out / "mutator_calls.jsonl").read_text().splitlines()
    assert len(mutator_log) == len(backend.calls)
    assert json.loads(mutator_log[0])["context"]["operator"] in ("llm_mutation", "llm_crossover")
    assert (out / "fitness_curve.png").exists() and (out / "config.yaml").exists()
    assert result["claude_spend_usd"] == pytest.approx(recs[-1]["claude_spend_usd"])


def test_budget_exceeded_switches_llm_off(tmp_path):
    evolve = load_evolve()
    cfg = pilot_cfg(evolve, claude={"run_cap_usd": 1e-6})
    backend = FakeClaude()
    out = tmp_path / "run2"
    evolve.run(cfg, out, executor=FakeExecutor(), claude_backend=backend, sandbox=fake_sandbox,
               search_tasks=tasks(8), val_tasks=tasks(5, "v"))
    assert backend.calls == []  # refused before any call
    recs = read_generations(out / "generations.jsonl")
    assert recs[-1]["llm_enabled"] is False
    ops = [o["operator"] for r in recs[1:] for o in r["offspring"]]
    assert all(not op.startswith("llm_") for op in ops)
    assert len(recs) == 3


def test_failure_traces_reach_llm_mutation(tmp_path):
    evolve = load_evolve()
    cfg = pilot_cfg(evolve, operator_probs={"llm_mutation": 1.0}, generations=1)
    backend = FakeClaude()
    evolve.run(cfg, tmp_path / "run3", executor=FakeExecutor(), claude_backend=backend, sandbox=fake_sandbox,
               search_tasks=tasks(8), val_tasks=tasks(5, "v"))
    prompts = [c["messages"][0]["content"] for c in backend.calls]
    # zero-shot / cot parents fail every task (answer 1), so their traces are sent
    assert any("failed trace 1" in p and "FINAL ANSWER TEXT" in p for p in prompts)


def test_evaluator_survives_ollama_errors(tmp_path):
    """Persistent Ollama 500s become wrong answers; the evaluation does not crash."""
    from harness.client import OllamaClient

    class Always500:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            err = Exception("token repeat limit reached")
            err.status_code = 500
            raise err

    backend = Always500()
    client = OllamaClient("fake", backend=backend, sleep=lambda s: None)
    ev = Evaluator(client, sandbox=fake_sandbox, log_path=tmp_path / "e.jsonl")
    for g in load_all().values():
        fit, failures = ev.evaluate(g, tasks(2))
        assert fit.accuracy == 0.0 and fit.mean_calls >= 1 and fit.mean_tokens == 0
        assert len(failures) == 2 and "MODEL ERROR" in failures[0].failure_trace()
    assert backend.calls == 3 * sum(r["calls"] for r in map(json.loads, (tmp_path / "e.jsonl").read_text().splitlines()))


# --- review fixes: config validation, elite resampling, diversity, logging ----------


def test_cost_metric_is_an_enum_and_validated(tmp_path):
    from evo.nsga2 import CostMetric

    assert NSGA2Config(cost_metric="tokens").cost_metric is CostMetric.TOKENS
    fit = Fitness(0.5, 2.0, 30.0, 0.0, 4)
    assert fit.cost(CostMetric.CALLS) == 2.0 and fit.cost("tokens") == 30.0
    with pytest.raises(ValueError):
        fit.cost("time")
    algo = make_algo(tmp_path, classical_only(generations=0))
    algo.run()
    log = tmp_path / "generations.jsonl"
    assert read_generations(log)[0]["cost_metric"] is CostMetric.CALLS
    rec = json.loads(log.read_text().splitlines()[0])
    for bad in ({**rec, "cost_metric": "time"}, {k: v for k, v in rec.items() if k != "cost_metric"}):
        bad_log = tmp_path / "bad.jsonl"
        bad_log.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError):
            read_generations(bad_log)
        with pytest.raises(ValueError):
            plot_fitness(bad_log, tmp_path / "bad.png")


def test_evolve_config_rejects_unknown_keys_and_ledger(tmp_path):
    import yaml

    evolve = load_evolve()
    base = yaml.safe_load((ROOT / "experiments" / "pilot_1.7b.yaml").read_text())
    bad_cfgs = [
        {**base, "ledger": str(tmp_path / "fresh.jsonl")},
        {**base, "claude": {**base["claude"], "ledger": str(tmp_path / "fresh.jsonl")}},
        {**base, "cost_metric": "time"},
    ]
    for i, cfg in enumerate(bad_cfgs):
        p = tmp_path / f"c{i}.yaml"
        p.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError):
            evolve.load_config(p)


def test_build_llm_ops_rng_seeded_from_run_seed(tmp_path):
    from evo.budget import SpendLedger

    evolve = load_evolve()
    states = []
    for seed in (3, 3, 4):
        cfg = pilot_cfg(evolve, seed=seed)
        ops, _ = evolve.build_llm_ops(cfg, "r", tmp_path, backend=FakeClaude(),
                                      _test_ledger=SpendLedger(tmp_path / "l.jsonl"))
        states.append(ops.rng.getstate())
    assert states[0] == states[1] != states[2]


def test_pilot_final_selection_uses_whole_front_and_full_val():
    evolve = load_evolve()
    ncfg = evolve.nsga2_config(evolve.load_config(ROOT / "experiments" / "pilot_1.7b.yaml"))
    assert ncfg.val_size is None and ncfg.val_max_candidates is None
    assert ncfg.generations == 5 and ncfg.elite_rounds >= 2


def stochastic(g):
    g = json.loads(json.dumps(g))
    g.setdefault("params", {})["temperature"] = 0.7
    return g


def test_elite_reevaluation_resamples_stochastic_genotypes(tmp_path):
    from evo.nsga2 import ROUND_SEED_STRIDE, is_stochastic

    seeds_seen = []

    class SeedRecorder(FakeExecutor):
        def chat(self, messages, *, seed=None, **kw):
            seeds_seen.append(seed)
            return super().chat(messages, seed=seed, **kw)

    ev = Evaluator(SeedRecorder(), sandbox=fake_sandbox, log_path=tmp_path / "e.jsonl", run_id="t")
    cot = load_all()["cot"]
    hot = stochastic(cot)
    assert is_stochastic(hot) and not is_stochastic(cot)
    assert is_stochastic({"name": "s", "body": {"type": "sample_n", "n": 2, "body": {"type": "cot"}}})
    ts = tasks(3)
    f1, _ = ev.evaluate(hot, ts)
    n1 = ev.runs
    f2, _ = ev.evaluate(hot, ts, rounds=2)  # round 0 cached, round 1 resampled
    assert ev.runs == n1 + 3 and f2.rounds == 2 and f2.n_tasks == 3
    assert f2.phenotype == f1.phenotype
    h = genotype_hash(hot)
    assert all((h, t.id) in ev.cache and (h, t.id, 1) in ev.cache for t in ts)
    assert ROUND_SEED_STRIDE in seeds_seen and 0 in seeds_seen
    # a deterministic (T = 0) genotype is not resampled: it would repeat the greedy output
    ev.evaluate(cot, ts)
    n2 = ev.runs
    f3, _ = ev.evaluate(cot, ts, rounds=2)
    assert ev.runs == n2 and f3.rounds == 1
    recs = [json.loads(line) for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert {r["round"] for r in recs} == {0, 1}


def test_elites_get_extra_rounds_in_the_loop(tmp_path):
    seeds = {n: stochastic(g) for n, g in load_all().items()}
    ev = Evaluator(FakeExecutor(), sandbox=fake_sandbox, log_path=tmp_path / "evaluations.jsonl", run_id="t")
    algo = NSGA2(classical_only(generations=2, elite_rounds=2), ev, tasks(8), val_tasks=tasks(3, "v"),
                 seeds=seeds, out_dir=tmp_path, run_id="t", log=lambda s: None)
    algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    assert all(p["fitness"]["rounds"] == 1 for p in recs[0]["population"])
    elders = [p for p in recs[2]["population"] if p["born"] < 2]
    assert elders and all(p["fitness"]["rounds"] == 2 for p in elders)


def test_genotype_distance_and_diversity_logged(tmp_path):
    from evo.nsga2 import genotype_distance, mean_pairwise_distance

    b = load_all()
    assert genotype_distance(b["cot"], {**b["cot"], "name": "other"}) == 0.0
    d = genotype_distance(b["cot"], b["reflexion"])
    assert 0.0 < d <= 1.0 and d == genotype_distance(b["reflexion"], b["cot"])
    assert 0.0 < genotype_distance(b["cot"], stochastic(b["cot"])) < d
    assert mean_pairwise_distance([b["cot"]]) == 0.0
    assert mean_pairwise_distance(list(b.values())) > 0.0
    algo = make_algo(tmp_path, classical_only())
    algo.run()
    recs = read_generations(tmp_path / "generations.jsonl")
    assert all(0.0 <= r["diversity"] <= 1.0 for r in recs) and recs[0]["diversity"] > 0
    assert plot_fitness(tmp_path / "generations.jsonl").stat().st_size > 0


def test_evaluation_records_join_call_log(tmp_path):
    from harness.calllog import CallLogger, read_calls
    from harness.client import OllamaClient

    class Echo:
        def chat(self, **kwargs):
            return {"message": {"content": "Final answer: 42"}, "prompt_eval_count": 7, "eval_count": 3}

    client = OllamaClient("fake", backend=Echo(), logger=CallLogger(tmp_path / "calls.jsonl"))
    ev = Evaluator(client, sandbox=fake_sandbox, log_path=tmp_path / "e.jsonl", run_id="r1")
    g = load_all()["cot"]
    ev.evaluate(g, tasks(2), context={"gen": 0, "ind": "g0-1", "phase": "search"})
    recs = [json.loads(line) for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    r = recs[0]
    assert r["genotype_hash"] == genotype_hash(g) and r["ind"] == "g0-1" and r["run"] == "r1"
    assert r["score"] == 1.0 and r["correct"] is True and r["round"] == 0
    assert {"calls", "tokens", "prompt_tokens", "completion_tokens"} <= set(r)
    calls = read_calls(tmp_path / "calls.jsonl")
    key = ("run", "genotype_hash", "task", "round")
    assert {tuple(e[k] for k in key) for e in recs} == {tuple(c["context"][k] for k in key) for c in calls}
