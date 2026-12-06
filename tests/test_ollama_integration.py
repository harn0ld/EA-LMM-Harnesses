import pytest

from harness.calllog import CallLogger, read_calls
from harness.client import OllamaClient


def _ollama_reachable() -> bool:
    try:
        import ollama

        ollama.Client().list()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.ollama,
    pytest.mark.skipif(not _ollama_reachable(), reason="Ollama not reachable"),
]


def test_tiny_qwen3_call(tmp_path):
    log = tmp_path / "calls.jsonl"
    client = OllamaClient("qwen3:0.6b", logger=CallLogger(log))
    res = client.chat(
        [{"role": "user", "content": "Reply with the single word: yes"}],
        temperature=0,
        max_tokens=20,
        seed=0,
    )
    assert res.text
    assert "<think>" not in res.text
    assert res.prompt_tokens > 0 and res.completion_tokens > 0
    assert res.latency_s > 0
    assert len(read_calls(log)) == 1
