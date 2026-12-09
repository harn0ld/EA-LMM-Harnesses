"""RQ1 runner with a fake client: no Ollama, no network."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from eval import Task
from harness.calllog import CallLogger
from harness.client import ChatResult
from harness.sandbox import SandboxResult

ROOT = Path(__file__).resolve().parents[1]


def load_rq1():
    spec = importlib.util.spec_from_file_location("rq1", ROOT / "experiments" / "rq1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq1"] = mod
    spec.loader.exec_module(mod)
    return mod


rq1 = load_rq1()

TASKS = [Task(id=f"t{i}", dataset="gsm_hard", question=f"What is {i} + 0?", answer=a)
         for i, a in enumerate([42, 7, 42])]


def fake_sandbox(code, *, timeout_s, memory_mb):
    value = code.split("print(")[1].split(")")[0]
    return SandboxResult(stdout=f"{value}\n", stderr="", exception=None, traceback=None, timed_out=False,
                         memory_exceeded=False, output_truncated=False, returncode=0, duration_s=0.0)


class FakeClient:
    """Offline stand-in for the executor: writes code for code prompts, else a final answer.

    The answer depends on the seed only (42 or 7), so runs differ across samples.
    """

    def __init__(self, model: str, logger: CallLogger | None = None) -> None:
        self.model = model
        self.logger = logger

    def chat(self, messages, *, temperature, max_tokens, seed=None, context=None) -> ChatResult:
        h = int(hashlib.sha256(f"{self.model}|{seed}".encode()).hexdigest(), 16)
        value = 42 if h % 2 else 7
        last = messages[-1]["content"]
        if "```python" in last and "Observation" not in last:
            text = f"Thought: compute it.\n```python\nprint({value})\n```"
        else:
            text = f"The result is {value}.\nFinal answer: {value}\nVERDICT: CORRECT"
        res = ChatResult(text=text, prompt_tokens=len(last) // 4, completion_tokens=len(text) // 4,
                         latency_s=0.0, model=self.model)
        if self.logger is not None:
            self.logger.log(model=self.model, messages=messages, response=text,
                            prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                            latency_s=0.0, context=context,
                            params={"temperature": temperature, "num_predict": max_tokens, "seed": seed})
        return res


class CountingBackend(rq1.Backend):
    def __init__(self, fail_on=None):
        self.created, self.released, self.chats = [], [], 0
        self.fail_on = fail_on

    def client(self, model, logger):
        self.created.append(model)
        inner = FakeClient(model, logger)
        backend = self

        class Wrapped:
            def __init__(self):
                self.model = model

            def chat(self, messages, **kw):
                backend.chats += 1
                if backend.fail_on and backend.fail_on(model, kw):
                    raise RuntimeError("token repeat limit reached")
                return inner.chat(messages, **kw)

        return Wrapped()

    def release(self, model):
        self.released.append(model)


def small_cfg(**kw):
    cfg = rq1.load_config(ROOT / "experiments" / "rq1.yaml")
    cfg.update(models=["m-small", "m-big"], harnesses=["zero_shot", "cot", "pot", "reflexion"],
               n_samples=2, bootstrap={"B": 200, "alpha": 0.05, "seed": 0})
    cfg.update(kw)
    return cfg


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_config_uses_instruct_4b_and_plan_settings():
    cfg = rq1.load_config(ROOT / "experiments" / "rq1.yaml")
    assert cfg["models"] == ["qwen3:0.6b", "qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M"]
    assert "qwen3:4b" not in cfg["models"]
    assert cfg["harnesses"] == ["zero_shot", "cot", "pot", "react_python", "reflexion", "plan_and_execute"]
    assert cfg["n_samples"] == 4 and cfg["temperature"] > 0 and cfg["ks"] == [1, 4]
    assert cfg["split"] == "test"
    # per-call seeds of different samples never collide
    assert cfg["seed_stride"] > max(rq1.load(h)["params"]["max_calls"] for h in cfg["harnesses"])


def test_sampled_genotype_overrides_temperature():
    g = rq1.sampled_genotype("cot", 0.7)
    assert g["params"]["temperature"] == 0.7
    assert rq1.load("cot")["params"]["temperature"] == 0.0


def test_run_logs_runs_and_calls_sequentially(tmp_path):
    cfg = small_cfg()
    be = CountingBackend()
    stats = rq1.run(cfg, TASKS, tmp_path, be, sandbox=fake_sandbox, log=lambda s: None)
    assert stats == {"done": 2 * 3 * 4 * 2, "skipped": 0, "errors": 0}
    # one model at a time, each released after use
    assert be.created == be.released == ["m-small", "m-big"]
    runs = read(tmp_path / "runs.jsonl")
    assert len(runs) == 48
    assert len({rq1.run_key(r) for r in runs}) == 48
    # task-major within a model
    first = [r["task_id"] for r in runs[:8]]
    assert set(first) == {"t0"}
    r0 = runs[0]
    assert r0["temperature"] == 0.7 and r0["seed"] == 0 and runs[1]["seed"] == 1000
    assert {"correct", "answer", "calls", "prompt_tokens", "completion_tokens", "time_s", "trace"} <= set(r0)
    calls = read(tmp_path / "calls.jsonl")
    assert len(calls) == sum(r["calls"] for r in runs) == be.chats
    assert calls[0]["params"]["temperature"] == 0.7
    assert calls[0]["context"]["sample"] == 0 and calls[0]["context"]["harness"] == "zero_shot"
    # the fake answers depend on the seed, so samples differ and some runs are correct
    assert 0 < sum(r["correct"] for r in runs) < len(runs)
    assert (tmp_path / "config.yaml").exists() and (tmp_path / "models.jsonl").exists()


def test_resume_skips_done_runs(tmp_path):
    cfg = small_cfg()
    rq1.run(cfg, TASKS[:2], tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    be = CountingBackend()
    stats = rq1.run(cfg, TASKS, tmp_path, be, sandbox=fake_sandbox, log=lambda s: None)
    assert stats["skipped"] == 2 * 2 * 4 * 2
    assert stats["done"] == 2 * 1 * 4 * 2
    runs = read(tmp_path / "runs.jsonl")
    assert len(runs) == len({rq1.run_key(r) for r in runs}) == 48
    # a complete run loads no model at all
    be2 = CountingBackend()
    stats = rq1.run(cfg, TASKS, tmp_path, be2, sandbox=fake_sandbox, log=lambda s: None)
    assert stats["done"] == 0 and be2.created == []


def test_resume_survives_truncated_last_line(tmp_path):
    cfg = small_cfg(models=["m-small"], harnesses=["cot"])
    rq1.run(cfg, TASKS[:1], tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    with (tmp_path / "runs.jsonl").open("a") as f:
        f.write('{"model": "m-small", "harn')  # interrupted write
    stats = rq1.run(cfg, TASKS[:1], tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    assert stats["done"] == 0


def test_errors_count_as_wrong_and_are_retried(tmp_path):
    cfg = small_cfg(models=["m-small"], harnesses=["cot"])
    fail = CountingBackend(fail_on=lambda model, kw: kw["seed"] == 1000)  # sample 1 fails
    stats = rq1.run(cfg, TASKS, tmp_path, fail, sandbox=fake_sandbox, log=lambda s: None)
    assert stats["errors"] == 3
    errs = [r for r in read(tmp_path / "runs.jsonl") if r["error"]]
    assert len(errs) == 3 and not any(r["correct"] for r in errs)
    stats = rq1.run(cfg, TASKS, tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    assert stats["done"] == 3 and stats["errors"] == 0
    latest = rq1.read_runs(tmp_path / "runs.jsonl")
    assert len(latest) == 6 and not any(r["error"] for r in latest)


def test_stops_after_consecutive_errors(tmp_path):
    cfg = small_cfg(models=["m-small", "m-big"], harnesses=["cot"], max_consecutive_errors=3)
    be = CountingBackend(fail_on=lambda model, kw: True)
    with pytest.raises(rq1.TooManyErrors):
        rq1.run(cfg, TASKS, tmp_path, be, sandbox=fake_sandbox, log=lambda s: None)
    assert be.released == ["m-small"]
    assert len(read(tmp_path / "runs.jsonl")) == 3


def test_analyze_writes_table_and_plot(tmp_path):
    cfg = small_cfg()
    rq1.run(cfg, TASKS, tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    rows = rq1.analyze(cfg, tmp_path)
    assert len(rows) == 2 * 4
    assert [(r["model"], r["harness"]) for r in rows[:4]] == [("m-small", h) for h in cfg["harnesses"]]
    for r in rows:
        assert 0 <= r["pass@1_lo"] <= r["pass@1"] <= r["pass@1_hi"] <= 1
        assert r["tasks"] == 3 and r["mean_calls"] >= 1
    header = (tmp_path / "summary.csv").read_text().splitlines()[0]
    assert "pass@1_lo" in header and "pass@4" in header and "mean_tokens" in header
    md = (tmp_path / "summary.md").read_text()
    assert "| m-big | reflexion |" in md and "Harness effect" in md
    assert (tmp_path / "acc_vs_cost.png").stat().st_size > 1000


def test_analyze_rescores_stored_answers(tmp_path):
    """--analyze trusts the answer text, not the run-time `correct` field."""
    cfg = small_cfg(models=["m"], harnesses=["cot", "pot"], n_samples=1)

    def rec(harness, task_id, correct, answer):
        return {"model": "m", "harness": harness, "task_id": task_id, "sample": 0, "correct": correct,
                "answer": answer, "calls": 1, "prompt_tokens": 1, "completion_tokens": 1,
                "sandbox_runs": 0, "budget_exhausted": False, "time_s": 0.1, "error": None}

    def make_runs():
        return [
            rec("cot", "t0", False, "**Final answer:**\n$$\n\\boxed{42}\n$$"),  # old scorer missed it
            rec("cot", "t1", True, "Final answer: 42"),  # stored wrongly as correct (gold 7)
            rec("cot", "t2", True, "Final answer: 42"),
            rec("pot", "t0", False, "Final answer: 41"),
            rec("pot", "t1", False, "Final answer: 7"),
            rec("pot", "x9", True, "anything"),  # task not in the split: stored value kept
        ]

    rows = rq1.analyze(cfg, tmp_path, runs=make_runs(), tasks=TASKS)
    acc = {r["harness"]: r["pass@1"] for r in rows}
    assert acc["cot"] == pytest.approx(2 / 3)
    md = (tmp_path / "summary.md").read_text()
    assert "## Re-scoring" in md
    assert "| m | cot | 3 | 0.667 | 0.667 | 1 | 1 |" in md
    assert "| m | pot | 3 | 0.333 | 0.667 | 1 | 0 |" in md
    assert "1 runs had no task in the split" in md
    stored = {r["harness"]: r["pass@1"] for r in rq1.analyze(cfg, tmp_path, runs=make_runs(), use_stored=True)}
    assert stored["pot"] == pytest.approx(1 / 3)
    assert "Re-scoring" not in (tmp_path / "summary.md").read_text()


def test_main_limit_smoke_with_fake_backend(tmp_path, capsys):
    out = tmp_path / "smoke"
    argv = [str(ROOT / "experiments" / "rq1.yaml"), "--limit", "1", "--out", str(out),
            "--models", "fake-a", "fake-b"]
    assert rq1.main(argv, backend=CountingBackend(), tasks=TASKS, sandbox=fake_sandbox) == 0
    runs = read(out / "runs.jsonl")
    assert len(runs) == 2 * 6 * 4  # 2 models x 6 harnesses x 1 task x 4 samples
    assert {r["task_id"] for r in runs} == {"t0"}
    capsys.readouterr()
    assert rq1.main(argv + ["--analyze"]) == 0
    printed = capsys.readouterr().out
    assert "Caveat:" in printed and "T = 0.7" in printed and "expected single-sample accuracy" in printed
    assert "expected single-sample accuracy at T = 0.7" in (out / "summary.md").read_text()
    assert (out / "summary.md").exists() and (out / "acc_vs_cost.png").exists()


def test_fake_option_removed():
    with pytest.raises(SystemExit):
        rq1.main([str(ROOT / "experiments" / "rq1.yaml"), "--fake", "--limit", "1"], tasks=TASKS)


def test_run_record_format_is_resume_compatible(tmp_path):
    """The live RQ1 run resumes from runs.jsonl: keep the record keys and the sampling."""
    cfg = small_cfg(models=["m"], harnesses=["cot"])
    rq1.run(cfg, TASKS[:1], tmp_path, CountingBackend(), sandbox=fake_sandbox, log=lambda s: None)
    r = read(tmp_path / "runs.jsonl")[0]
    assert list(r) == ["model", "harness", "task_id", "sample", "seed", "temperature", "correct", "answer",
                       "calls", "prompt_tokens", "completion_tokens", "sandbox_runs", "budget_exhausted",
                       "time_s", "error", "timestamp", "trace"]
    full = rq1.load_config(ROOT / "experiments" / "rq1.yaml")
    assert (full["temperature"], full["n_samples"], full["seed_base"], full["seed_stride"]) == (0.7, 4, 0, 1000)


# --- M2 extensions: harness files, reused runs, contrasts -----------------------------

M2_CONFIGS = sorted((ROOT / "experiments" / "m2").glob("*.yaml"))


@pytest.mark.parametrize("path", M2_CONFIGS, ids=lambda p: p.stem)
def test_m2_configs_load_every_genotype(path):
    cfg = rq1.load_config(path)
    for h in cfg["harnesses"]:
        g = rq1.sampled_genotype(h, float(cfg["temperature"]), cfg["harness_files"])
        assert g["params"]["temperature"] == cfg["temperature"]
        # per-call seeds of different samples never collide
        assert cfg["seed_stride"] > g["params"]["max_calls"]
    assert set(cfg["harness_files"]) <= set(cfg["harnesses"])
    for a, b in cfg["contrasts"]:
        assert a in cfg["harnesses"] and (b in cfg["harnesses"] or b == rq1.BEST_HANDMADE)
    for p in cfg["reuse_runs"]:
        assert cfg["out_dir"] != str(Path(p).parent), "reused runs must not be this config's own log"


def test_equal_budget_baselines_use_three_calls():
    for name in ("best_of_3", "self_consistency_3"):
        g = rq1.sampled_genotype(name, 0.7, {name: f"experiments/m2/harnesses/{name}.yaml"})
        assert g["params"]["max_calls"] == 3


def test_harness_file_runs_and_reused_runs_are_skipped(tmp_path):
    base = tmp_path / "base"
    rq1.run(small_cfg(models=["m-small"], harnesses=["cot"]), TASKS, base, CountingBackend(), sandbox=fake_sandbox)
    files = {"sc3": "experiments/m2/harnesses/self_consistency_3.yaml"}
    cfg = small_cfg(models=["m-small"], harnesses=["cot", "sc3"], harness_files=files,
                    reuse_runs=[str(base / "runs.jsonl")], contrasts=[["sc3", "best_handmade"]])
    backend = CountingBackend()
    out = tmp_path / "m2"
    stats = rq1.run(cfg, TASKS, out, backend, sandbox=fake_sandbox)
    own = read(out / "runs.jsonl")
    assert {r["harness"] for r in own} == {"sc3"}            # cot came from the reused log
    assert stats["skipped"] == len(TASKS) * 2 and stats["done"] == len(TASKS) * 2
    assert all(r["calls"] == 3 for r in own)
    rows = rq1.analyze(cfg, out, tasks=TASKS)
    assert {r["harness"] for r in rows} == {"cot", "sc3"}
    md = (out / "summary.md").read_text()
    assert "## Contrasts" in md and "| m-small | sc3 | cot |" in md


def test_contrast_best_handmade_ignores_non_baselines():
    rows = [{"model": "m", "harness": h, "pass@1": p, "mean_calls": 1.0}
            for h, p in [("cot", 0.4), ("pot", 0.5), ("evo", 0.9), ("sc", 0.95)]]
    runs = [{"model": "m", "harness": h, "task_id": f"t{i}", "sample": 0, "correct": bool(i % 2)}
            for h in ("cot", "pot", "evo", "sc") for i in range(4)]
    cfg = {"contrasts": [["evo", "best_handmade"]], "bootstrap": {"B": 50, "alpha": 0.05, "seed": 0}}
    (c,) = rq1.contrasts(runs, rows, cfg)
    assert (c["a"], c["b"]) == ("evo", "pot")
