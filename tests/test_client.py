from harness.calllog import CallLogger, read_calls
from harness.client import ChatResult, ModelClient, OllamaClient, strip_think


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
