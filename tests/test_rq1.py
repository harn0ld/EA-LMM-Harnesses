"""RQ1 runner with a fake client: no Ollama, no network."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from eval import Task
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


class CountingBackend(rq1.FakeBackend):
    def __init__(self, fail_on=None):
        self.created, self.released, self.chats = [], [], 0
        self.fail_on = fail_on

    def client(self, model, logger):
        self.created.append(model)
        inner = rq1.FakeClient(model, logger)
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


def test_main_limit_fake_smoke(tmp_path):
    out = tmp_path / "smoke"
    argv = [str(ROOT / "experiments" / "rq1.yaml"), "--fake", "--limit", "1", "--out", str(out),
            "--models", "fake-a", "fake-b"]
    assert rq1.main(argv, tasks=TASKS, sandbox=fake_sandbox) == 0
    runs = read(out / "runs.jsonl")
    assert len(runs) == 2 * 6 * 4  # 2 models x 6 harnesses x 1 task x 4 samples
    assert {r["task_id"] for r in runs} == {"t0"}
    assert rq1.main(argv + ["--analyze"]) == 0
    assert (out / "summary.md").exists() and (out / "acc_vs_cost.png").exists()


def test_fake_requires_out(tmp_path):
    with pytest.raises(SystemExit):
        rq1.main([str(ROOT / "experiments" / "rq1.yaml"), "--fake", "--limit", "1"], tasks=TASKS)
