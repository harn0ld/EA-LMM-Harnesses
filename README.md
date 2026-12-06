# EA-LMM-Harnesses

Evolving harnesses for small language models. See `docs/plan.md` for the specification.

## Layout

```
src/harness/   DSL, interpreter, sandbox, model client
src/evo/       operators, NSGA-II, MAP-Elites
src/eval/      tasks, splits, metrics
experiments/   run configurations
results/       JSONL logs (*.jsonl is gitignored) and plots
tests/
```

The packages are importable as `harness`, `evo` and `eval`. The name `eval`
matches the spec layout. No stdlib module is called `eval`, so the only clash
is with the builtin `eval()` function, and only inside a module that does
`import eval`. Prefer `from eval import ...` or `import eval as ev` to keep the
builtin usable.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```sh
uv sync                      # create .venv and install deps (incl. dev)
ollama pull qwen3:0.6b
ollama pull qwen3:1.7b
ollama pull qwen3:4b
uv run pytest
```

The mutator calls the Anthropic API. Put `ANTHROPIC_API_KEY=...` in a `.env`
file at the repo root (gitignored). It is loaded at runtime with
`python-dotenv`. Never commit keys.
