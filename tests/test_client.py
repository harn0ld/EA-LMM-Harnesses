import pytest

from harness.calllog import CallLogger, read_calls
from harness.client import ChatResult, ModelClient, OllamaClient, classify_error, strip_think


class FakeBackend:
    def __init__(self, content="Hello", prompt_tokens=7, completion_tokens=3):
        self.content = content
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "model": kwargs["model"],
            "message": {"role": "assistant", "content": self.content},
            "prompt_eval_count": self.prompt_tokens,
            "eval_count": self.completion_tokens,
        }


MSGS = [{"role": "user", "content": "hi"}]


def test_chat_returns_result_and_disables_thinking():
    backend = FakeBackend()
    client = OllamaClient("qwen3:0.6b", backend=backend)
    res = client.chat(MSGS, temperature=0.2, max_tokens=50, seed=3)

    assert isinstance(res, ChatResult)
    assert res.text == "Hello"
    assert (res.prompt_tokens, res.completion_tokens) == (7, 3)
    assert res.model == "qwen3:0.6b"
    assert res.latency_s >= 0
    call = backend.calls[0]
    assert call["think"] is False
    assert call["options"] == {"temperature": 0.2, "num_predict": 50, "seed": 3}


def test_seed_omitted_when_none():
    backend = FakeBackend()
    OllamaClient("m", backend=backend).chat(MSGS, temperature=0, max_tokens=5)
    assert "seed" not in backend.calls[0]["options"]


def test_think_blocks_are_stripped():
    backend = FakeBackend(content="<think>\nhmm\n</think>\n\nAnswer: 4")
    res = OllamaClient("m", backend=backend).chat(MSGS, temperature=0, max_tokens=5)
    assert res.text == "Answer: 4"


def test_strip_think_handles_unclosed_and_empty():
    assert strip_think("<think></think>ok") == "ok"
    assert strip_think("x <think>never closed") == "x"
    assert strip_think("no tags") == "no tags"


def test_missing_token_counts_default_to_zero():
    class Bare:
        def chat(self, **kw):
            return {"message": {"content": "x"}}

    res = OllamaClient("m", backend=Bare()).chat(MSGS, temperature=0, max_tokens=5)
    assert (res.prompt_tokens, res.completion_tokens) == (0, 0)


def test_every_call_is_logged(tmp_path):
    log_path = tmp_path / "logs" / "calls.jsonl"
    client = OllamaClient("m", backend=FakeBackend(), logger=CallLogger(log_path))
    client.chat(MSGS, temperature=0, max_tokens=5, context={"genotype": "g1", "task": "t1"})
    client.chat(MSGS, temperature=0.7, max_tokens=5, seed=1)

    records = read_calls(log_path)
    assert len(records) == 2
    r = records[0]
    assert r["model"] == "m"
    assert r["messages"] == MSGS
    assert r["response"] == "Hello"
    assert (r["prompt_tokens"], r["completion_tokens"]) == (7, 3)
    assert r["context"] == {"genotype": "g1", "task": "t1"}
    assert "timestamp" in r and "latency_s" in r
    assert records[1]["context"] == {}
    assert records[1]["params"]["seed"] == 1


def test_logger_is_append_only(tmp_path):
    path = tmp_path / "c.jsonl"
    for i in range(2):
        CallLogger(path).log(
            model="claude",
            messages=[],
            response=str(i),
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.1,
        )
    assert [r["response"] for r in read_calls(path)] == ["0", "1"]


def test_ollama_client_satisfies_protocol():
    client: ModelClient = OllamaClient("m", backend=FakeBackend())
    assert client.model == "m"


# --- error handling -----------------------------------------------------------------


class StatusError(Exception):
    """Stands in for `ollama.ResponseError` (has `status_code`)."""

    def __init__(self, msg, status_code):
        super().__init__(msg)
        self.status_code = status_code


class FlakyBackend(FakeBackend):
    """Raises the scripted exceptions first, then answers normally."""

    def __init__(self, failures, **kw):
        super().__init__(**kw)
        self.failures = list(failures)

    def chat(self, **kwargs):
        if self.failures:
            self.calls.append(kwargs)
            raise self.failures.pop(0)
        return super().chat(**kwargs)


REPEAT = StatusError("token repeat limit reached", 500)


def client_for(backend, **kw):
    sleeps = []
    return OllamaClient("m", backend=backend, sleep=sleeps.append, **kw), sleeps


def test_transient_error_is_retried_with_a_different_seed(tmp_path):
    backend = FlakyBackend([REPEAT])
    client, sleeps = client_for(backend, logger=CallLogger(tmp_path / "c.jsonl"))
    res = client.chat(MSGS, temperature=0.2, max_tokens=5, seed=3)

    assert res.text == "Hello" and res.error is None
    seeds = [c["options"]["seed"] for c in backend.calls]
    assert len(seeds) == 2 and seeds[0] == 3 and seeds[1] != 3
    assert sleeps == []
    (rec,) = read_calls(tmp_path / "c.jsonl")
    assert rec["attempts"] == 2 and "token repeat limit" in rec["errors"][0]
    assert rec["params"]["seed"] == seeds[1] and "error" not in rec


def test_persistent_transient_error_returns_empty_result_and_logs_it(tmp_path):
    backend = FlakyBackend([REPEAT, REPEAT, TimeoutError("read timed out")])
    client, _ = client_for(backend, logger=CallLogger(tmp_path / "c.jsonl"), max_retries=2)
    res = client.chat(MSGS, temperature=0, max_tokens=5, seed=0, context={"task": "t1"})

    assert res.text == "" and (res.prompt_tokens, res.completion_tokens) == (0, 0)
    assert "TimeoutError" in res.error
    assert len(backend.calls) == 3
    (rec,) = read_calls(tmp_path / "c.jsonl")
    assert rec["response"] == "" and rec["error"] == res.error
    assert rec["attempts"] == 3 and len(rec["errors"]) == 3
    assert rec["context"] == {"task": "t1"}


def test_unseeded_retries_stay_unseeded():
    backend = FlakyBackend([REPEAT])
    client, _ = client_for(backend)
    assert client.chat(MSGS, temperature=0, max_tokens=5).text == "Hello"
    assert all("seed" not in c["options"] for c in backend.calls)


def test_connection_refused_raises_after_retries_with_backoff():
    backend = FlakyBackend([ConnectionError("Failed to connect to Ollama")] * 3)
    client, sleeps = client_for(backend, max_retries=2, backoff_s=1.0)
    with pytest.raises(ConnectionError):
        client.chat(MSGS, temperature=0, max_tokens=5)
    assert len(backend.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_connection_refused_recovers_if_ollama_comes_back():
    backend = FlakyBackend([ConnectionError("Failed to connect to Ollama")])
    client, sleeps = client_for(backend)
    assert client.chat(MSGS, temperature=0, max_tokens=5).text == "Hello"
    assert sleeps == [2.0]


@pytest.mark.parametrize("exc", [StatusError("model 'x' not found", 404), TypeError("bug")])
def test_client_errors_and_bugs_raise_at_once(exc):
    backend = FlakyBackend([exc])
    client, _ = client_for(backend)
    with pytest.raises(type(exc)):
        client.chat(MSGS, temperature=0, max_tokens=5)
    assert len(backend.calls) == 1


def test_classify_error():
    import httpx

    assert classify_error(REPEAT) == "transient"
    assert classify_error(StatusError("stream error", -1)) == "transient"
    assert classify_error(StatusError("bad request", 400)) == "fatal"
    assert classify_error(ConnectionError("refused")) == "connection"
    assert classify_error(ConnectionRefusedError()) == "connection"
    assert classify_error(ConnectionResetError()) == "transient"
    assert classify_error(httpx.ConnectError("refused")) == "connection"
    assert classify_error(httpx.ReadTimeout("slow")) == "transient"
    assert classify_error(ValueError("x")) == "fatal"


def test_real_ollama_errors_are_classified():
    ollama = pytest.importorskip("ollama")
    assert classify_error(ollama.ResponseError("token repeat limit reached", 500)) == "transient"
    assert classify_error(ollama.ResponseError("model not found", 404)) == "fatal"
