"""Loaders, cache and splits. No network: fixtures only."""

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from eval import datasets, splits
from eval.datasets import Source, fetch_raw, parse_game24, parse_gsm_hard
from eval.splits import SEED, SPLIT_SIZES, load_split, make_split_ids, split_file
from eval.tasks import GAME24, GSM_HARD, Problem, Task

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_gsm_hard():
    tasks = parse_gsm_hard(FIXTURES / "gsmhardv2.jsonl")
    assert [t.id for t in tasks] == ["gsm_hard-0000", "gsm_hard-0001", "gsm_hard-0002"]
    first = tasks[0]
    assert first.dataset == GSM_HARD
    assert first.question.startswith("Janet")
    assert first.answer == -9867630.0
    assert "def solution" in first.metadata["code"]


def test_parse_game24():
    tasks = parse_game24(FIXTURES / "24.csv")
    assert [t.id for t in tasks] == [f"game24-{i:04d}" for i in range(5)]
    assert tasks[0].metadata["numbers"] == (1, 1, 4, 6)
    assert tasks[3].metadata["rank"] == 900
    assert "1 1 4 6" in tasks[0].question
    assert tasks[0].answer == 24


def test_problem_view_has_no_gold():
    task = parse_gsm_hard(FIXTURES / "gsmhardv2.jsonl")[0]
    problem = task.problem()
    assert isinstance(problem, Problem)
    assert {f.name for f in dataclasses.fields(problem)} == {"id", "dataset", "question"}
    assert "9867630" not in repr(problem)
    assert "9867630" not in repr(task)


def test_task_is_immutable():
    task = parse_game24(FIXTURES / "24.csv")[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.answer = 0  # type: ignore[misc]
    with pytest.raises(TypeError):
        task.metadata["numbers"] = (24, 1, 1, 1)  # type: ignore[index]


def _fixture_source(tmp_path, monkeypatch, dataset, filename, n):
    path = FIXTURES / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(
        datasets.SOURCES, dataset, Source(filename, "http://invalid.example/x", digest, n)
    )
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    shutil.copy(path, raw / filename)
    return raw


def _no_network(*args, **kwargs):
    raise AssertionError("network used")


def test_fetch_raw_uses_cache_without_network(tmp_path, monkeypatch):
    raw = _fixture_source(tmp_path, monkeypatch, GSM_HARD, "gsmhardv2.jsonl", 3)
    monkeypatch.setattr(datasets.urllib.request, "urlopen", _no_network)
    assert fetch_raw(GSM_HARD, raw) == raw / "gsmhardv2.jsonl"


def test_fetch_raw_rejects_hash_mismatch(tmp_path, monkeypatch):
    raw = _fixture_source(tmp_path, monkeypatch, GSM_HARD, "gsmhardv2.jsonl", 3)
    (raw / "gsmhardv2.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="sha256"):
        fetch_raw(GSM_HARD, raw)


def test_fetch_raw_downloads_when_missing(tmp_path, monkeypatch):
    body = (FIXTURES / "24.csv").read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    monkeypatch.setitem(
        datasets.SOURCES, GAME24, Source("24.csv", "http://invalid.example/24.csv", digest, 5)
    )

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return body

    monkeypatch.setattr(datasets.urllib.request, "urlopen", lambda url, timeout: FakeResponse())
    path = fetch_raw(GAME24, tmp_path / "raw")
    assert path.read_bytes() == body


def test_load_split_returns_tasks_in_file_order(tmp_path, monkeypatch):
    raw = _fixture_source(tmp_path, monkeypatch, GAME24, "24.csv", 5)
    monkeypatch.setattr(datasets.urllib.request, "urlopen", _no_network)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    ids = ["game24-0004", "game24-0001"]
    (splits_dir / "game24.json").write_text(json.dumps({"splits": {"test": ids}}))
    tasks = load_split(GAME24, "test", raw_dir=raw, splits_dir=splits_dir)
    assert [t.id for t in tasks] == ids
    assert all(isinstance(t, Task) for t in tasks)
    with pytest.raises(KeyError):
        load_split(GAME24, "search", raw_dir=raw, splits_dir=splits_dir)


def test_load_split_rejects_unknown_ids(tmp_path, monkeypatch):
    raw = _fixture_source(tmp_path, monkeypatch, GAME24, "24.csv", 5)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "game24.json").write_text(json.dumps({"splits": {"test": ["game24-9999"]}}))
    with pytest.raises(KeyError):
        load_split(GAME24, "test", raw_dir=raw, splits_dir=splits_dir)


def test_make_split_ids_is_deterministic_and_disjoint():
    sizes = {"search": 5, "val": 10, "test": 20}
    a = make_split_ids("demo", 100, sizes, seed=7)
    assert a == make_split_ids("demo", 100, sizes, seed=7)
    assert a != make_split_ids("demo", 100, sizes, seed=8)
    assert {k: len(v) for k, v in a.items()} == sizes
    all_ids = [i for ids in a.values() for i in ids]
    assert len(set(all_ids)) == len(all_ids)
    with pytest.raises(ValueError):
        make_split_ids("demo", 10, sizes, seed=7)


@pytest.mark.parametrize("dataset", list(SPLIT_SIZES))
def test_committed_split_files_match_seed(dataset):
    data = json.loads(split_file(dataset).read_text())
    source = datasets.SOURCES[dataset]
    assert data["seed"] == SEED
    assert data["n_total"] == source.size
    assert data["source"]["sha256"] == source.sha256
    assert data["sizes"] == SPLIT_SIZES[dataset]
    assert data["splits"] == make_split_ids(dataset, source.size, SPLIT_SIZES[dataset], SEED)


def test_expected_split_sizes():
    assert SPLIT_SIZES[GSM_HARD] == {"search": 50, "val": 100, "test": 200}
    assert SPLIT_SIZES[GAME24] == {"test": 100}
    assert splits.SPLITS_DIR.parent.name == "data"
