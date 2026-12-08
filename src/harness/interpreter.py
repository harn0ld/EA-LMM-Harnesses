"""Interpreter for harness genotypes (see `harness.dsl`).

    result = run_harness(genotype, task.problem(), client)
    result.answer        # text to hand to eval.score
    result.calls, result.prompt_tokens, result.completion_tokens,
    result.sandbox_runs, result.latency_s, result.trace

Execution state shared by the blocks:

- `history`: the current conversation (cot / run_python continue it unless
  `new_conversation` is set);
- `draft`: the current candidate answer (the last model output that produced one);
- `failed` + `feedback`: set by run_python (code error), verify (rejected) and
  read by retry / reflect(when=failed); the state is *ok* when it is not
  failed and the draft has a `Final answer:` line;
- `candidates`: filled by sample_n, consumed by vote.

Block semantics:

- seq: run steps in order.
- cot: one model call with `prompt`; the reply becomes the draft.
- run_python: up to `max_turns` model calls. Each reply with a ```python
  block is run in the sandbox and the `observation` is sent back; a reply
  with a final answer and no code ends the loop. max_turns=1 with
  final_from_stdout=true is program-of-thought.
- retry: run body; while the state is not ok and retries remain, restore the
  conversation from before the body, queue `note` (prepended to the next
  user message) and run the body again.
- verify: format (no call) / model (VERDICT: CORRECT|INCORRECT) / code (the
  model writes a checker that prints True/False). Sets failed + feedback.
- reflect: `rounds` x (critique, revise) in fresh conversations; the revised
  reply becomes the draft. when=failed skips it if the state is ok.
- sample_n: run body n times from the same starting state (temperature
  override inside); records candidates; the draft becomes the first ok one.
- vote: pick a candidate by majority of normalized final answers or first ok.

Safeguards: only an `eval.Problem` is accepted (never a `Task` with gold),
and `max_calls` caps model calls per problem (the run stops and returns the
current draft when the cap is hit).
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from eval.scoring import extract_final_answer, parse_number
from eval.tasks import Problem
from harness.client import ModelClient
from harness.dsl import (
    PROMPT_VERIFY_CODE,
    PROMPT_VERIFY_MODEL,
    Block,
    Genotype,
    check,
    render,
    with_defaults,
)
from harness.sandbox import SandboxResult, format_result, run_python

Sandbox = Callable[..., SandboxResult]  # (code, *, timeout_s, memory_mb)


@dataclass
class RunResult:
    answer: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    sandbox_runs: int = 0
    latency_s: float = 0.0
    budget_exhausted: bool = False
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form (for JSONL logs)."""
        return asdict(self)

    def failure_trace(self, max_chars: int = 4000) -> str:
        """Readable, truncated trace for the LLM mutator."""
        lines: list[str] = []
        for ev in self.trace:
            kind = ev["event"]
            if kind == "model_call":
                lines.append(f"[{ev['path']}] PROMPT:\n{ev['prompt']}\n[{ev['path']}] RESPONSE:\n{ev['response']}")
                if ev.get("error"):
                    lines.append(f"[{ev['path']}] MODEL ERROR (empty response): {ev['error']}")
            elif kind == "sandbox":
                lines.append(f"[{ev['path']}] CODE RESULT (ok={ev['ok']}):\n{ev['result']}")
            else:
                details = {k: v for k, v in ev.items() if k not in ("event", "path")}
                lines.append(f"[{ev['path']}] {kind.upper()}: {details}")
        lines.append(f"FINAL ANSWER TEXT:\n{self.answer}")
        text = "\n\n".join(lines)
        if len(text) > max_chars:
            half = max_chars // 2
            text = text[:half] + f"\n... [{len(text) - max_chars} chars truncated] ...\n" + text[-half:]
        return text


class _BudgetExhausted(Exception):
    pass


@dataclass
class _Candidate:
    draft: str
    ok: bool
    history: list[dict[str, str]]


@dataclass
class _State:
    history: list[dict[str, str]] = field(default_factory=list)
    draft: str = ""
    failed: bool = False
    feedback: str = ""
    result: str = ""
    note: str = ""  # prepended to the next user message
    candidates: list[_Candidate] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed and has_final_answer(self.draft)

    def snapshot(self) -> dict[str, Any]:
        return {"history": list(self.history), "note": self.note}

    def restore(self, snap: dict[str, Any]) -> None:
        self.history = list(snap["history"])
        self.note = snap["note"]


def has_final_answer(text: str) -> bool:
    return bool(text) and extract_final_answer(text) is not None


_CODE_RE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
_VERDICT_RE = re.compile(r"VERDICT\s*:\s*\**\s*(CORRECT|INCORRECT)", re.IGNORECASE)


def extract_code(text: str) -> str | None:
    """Last fenced code block (an unclosed trailing fence counts)."""
    blocks = [b.strip() for b in _CODE_RE.findall(text)]
    blocks = [b for b in blocks if b]
    return blocks[-1] if blocks else None


def parse_verdict(text: str) -> bool | None:
    found = _VERDICT_RE.findall(text)
    return None if not found else found[-1].upper() == "CORRECT"


class _Run:
    def __init__(
        self,
        genotype: Genotype,
        problem: Problem,
        client: ModelClient,
        sandbox: Sandbox,
        seed: int | None,
        context: dict[str, Any] | None,
    ) -> None:
        self.g = genotype
        self.params = genotype["params"]
        self.problem = problem
        self.client = client
        self.sandbox = sandbox
        self.seed = seed
        self.context = dict(context or {})
        self.result = RunResult(answer="")
        self.temperature_override: float | None = None

    # --- helpers -------------------------------------------------------------

    def values(self, st: _State) -> dict[str, str]:
        return {
            "question": self.problem.question,
            "answer_format": self.params["answer_format"],
            "draft": st.draft,
            "feedback": st.feedback,
            "result": st.result,
        }

    def system_messages(self) -> list[dict[str, str]]:
        system = self.params["system"]
        return [{"role": "system", "content": system}] if system else []

    def user_message(self, st: _State, template: str) -> dict[str, str]:
        text = render(template, self.values(st))
        if st.note:
            text = st.note + "\n\n" + text
            st.note = ""
        return {"role": "user", "content": text}

    def call(self, path: str, block: Block, messages: list[dict[str, str]]) -> str:
        if self.result.calls >= self.params["max_calls"]:
            raise _BudgetExhausted
        temperature = block.get("temperature")
        if temperature is None:
            temperature = self.temperature_override
        if temperature is None:
            temperature = self.params["temperature"]
        max_tokens = block.get("max_tokens") or self.params["max_tokens"]
        seed = None if self.seed is None else self.seed + self.result.calls
        ctx = {**self.context, "genotype": self.g.get("name", ""), "problem_id": self.problem.id, "block": path}
        res = self.client.chat(
            messages, temperature=temperature, max_tokens=max_tokens, seed=seed, context=ctx
        )
        r = self.result
        r.calls += 1
        r.prompt_tokens += res.prompt_tokens
        r.completion_tokens += res.completion_tokens
        entry = {
            "event": "model_call",
            "path": path,
            "block": block["type"],
            "prompt": messages[-1]["content"],
            "response": res.text,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "temperature": temperature,
        }
        error = getattr(res, "error", None)
        if error is not None:  # the client gave up; the empty reply is a failed attempt
            entry["error"] = error
        r.trace.append(entry)
        return res.text

    def run_code(self, path: str, code: str, timeout_s: float, memory_mb: int) -> SandboxResult:
        out = self.sandbox(code, timeout_s=timeout_s, memory_mb=memory_mb)
        self.result.sandbox_runs += 1
        self.result.trace.append(
            {"event": "sandbox", "path": path, "code": code, "ok": out.ok, "result": format_result(out)}
        )
        return out

    def event(self, path: str, name: str, **data: Any) -> None:
        self.result.trace.append({"event": name, "path": path, **data})

    # --- blocks ----------------------------------------------------------------

    def exec(self, path: str, block: Block, st: _State) -> None:
        getattr(self, "_" + block["type"])(path, block, st)

    def _seq(self, path: str, b: Block, st: _State) -> None:
        for i, step in enumerate(b["steps"]):
            self.exec(f"{path}.steps[{i}]", step, st)

    def _start(self, b: Block, st: _State) -> None:
        if b["new_conversation"] or not st.history:
            st.history = self.system_messages()

    def _cot(self, path: str, b: Block, st: _State) -> None:
        self._start(b, st)
        st.history.append(self.user_message(st, b["prompt"]))
        reply = self.call(path, b, st.history)
        st.history.append({"role": "assistant", "content": reply})
        st.draft = reply
        st.failed = False

    def _run_python(self, path: str, b: Block, st: _State) -> None:
        self._start(b, st)
        st.history.append(self.user_message(st, b["prompt"]))
        last_run: SandboxResult | None = None
        reply, code = "", None
        for turn in range(b["max_turns"]):
            reply = self.call(path, b, st.history)
            st.history.append({"role": "assistant", "content": reply})
            st.draft = reply
            code = extract_code(reply)
            if code is None:
                last_run = None
                break
            last_run = self.run_code(path, code, b["timeout_s"], b["memory_mb"])
            st.result = format_result(last_run)
            st.failed = not last_run.ok
            st.feedback = st.result if st.failed else ""
            if turn + 1 < b["max_turns"]:
                st.history.append(self.user_message(st, b["observation"]))
        if code is None and has_final_answer(reply):
            st.failed = False
        # The last reply was code (no answer after seeing its output): use stdout.
        if b["final_from_stdout"] and code is not None and last_run is not None and last_run.ok:
            lines = [ln.strip() for ln in last_run.stdout.splitlines() if ln.strip()]
            if lines:
                st.draft = f"{reply}\n\nFinal answer: {lines[-1]}"

    def _retry(self, path: str, b: Block, st: _State) -> None:
        snap = st.snapshot()
        self.exec(f"{path}.body", b["body"], st)
        for attempt in range(1, b["max_retries"] + 1):
            if st.ok:
                return
            if not st.feedback and not has_final_answer(st.draft):
                st.feedback = "The response did not contain a 'Final answer:' line."
            self.event(path, "retry", attempt=attempt, feedback=st.feedback)
            st.restore(snap)
            if b["note"]:
                note = render(b["note"], self.values(st))
                st.note = f"{st.note}\n\n{note}".strip() if st.note else note
            st.failed = False
            self.exec(f"{path}.body", b["body"], st)

    def _verify(self, path: str, b: Block, st: _State) -> None:
        method = b["method"]
        if not has_final_answer(st.draft):
            passed, feedback = False, "The response did not contain a 'Final answer:' line."
        elif method == "format":
            passed, feedback = True, ""
        elif method == "model":
            msgs = self.system_messages() + [
                {"role": "user", "content": render(b["prompt"] or PROMPT_VERIFY_MODEL, self.values(st))}
            ]
            reply = self.call(path, b, msgs)
            passed, feedback = parse_verdict(reply) is not False, reply
        else:  # code
            msgs = self.system_messages() + [
                {"role": "user", "content": render(b["prompt"] or PROMPT_VERIFY_CODE, self.values(st))}
            ]
            reply = self.call(path, b, msgs)
            code = extract_code(reply)
            if code is None:
                passed, feedback = True, ""  # no checker: do not reject the answer
            else:
                out = self.run_code(path, code, 10.0, 512)
                lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
                passed = out.ok and not (lines and lines[-1] == "False")
                feedback = "" if passed else "Checker code output:\n" + format_result(out)
        st.failed = not passed
        st.feedback = feedback
        self.event(path, "verify", method=method, passed=passed)

    def _reflect(self, path: str, b: Block, st: _State) -> None:
        if b["when"] == "failed" and st.ok:
            return
        for _ in range(b["rounds"]):
            msgs = self.system_messages() + [
                {"role": "user", "content": render(b["critique_prompt"], self.values(st))}
            ]
            critique = self.call(path, b, msgs)
            if b["stop_when_correct"] and parse_verdict(critique) is True and has_final_answer(st.draft):
                st.failed = False
                return
            st.feedback = critique
            msgs = self.system_messages() + [self.user_message(st, b["revise_prompt"])]
            revised = self.call(path, b, msgs)
            st.history = msgs + [{"role": "assistant", "content": revised}]
            st.draft = revised
            st.failed = False

    def _sample_n(self, path: str, b: Block, st: _State) -> None:
        snap = st.snapshot()
        start = (st.draft, st.failed, st.feedback, st.result)
        outer = self.temperature_override
        if b["temperature"] is not None:
            self.temperature_override = b["temperature"]
        candidates: list[_Candidate] = []
        try:
            for i in range(b["n"]):
                st.restore(snap)
                st.draft, st.failed, st.feedback, st.result = start
                try:
                    self.exec(f"{path}.body", b["body"], st)
                finally:
                    candidates.append(_Candidate(st.draft, st.ok, list(st.history)))
        finally:
            self.temperature_override = outer
            st.candidates = candidates
            pick = next((c for c in candidates if c.ok), candidates[0] if candidates else None)
            if pick is not None:
                st.draft, st.history, st.failed = pick.draft, list(pick.history), not pick.ok
            self.event(path, "sample_n", n=len(candidates), ok=sum(c.ok for c in candidates))

    def _vote(self, path: str, b: Block, st: _State) -> None:
        pool = st.candidates
        if not pool:
            return
        if b["prefer_ok"] and any(c.ok for c in pool):
            pool = [c for c in pool if c.ok]
        if b["method"] == "first_ok":
            chosen = next((c for c in pool if c.ok), pool[0])
            counts: dict[str, int] = {}
        else:
            keys = [answer_key(c.draft) for c in pool]
            counts = Counter(k for k in keys if k is not None)
            if counts:
                best = max(counts.values())
                winner = next(k for k in keys if k is not None and counts[k] == best)
                chosen = pool[keys.index(winner)]
            else:
                chosen = pool[0]
        st.draft, st.history, st.failed = chosen.draft, list(chosen.history), not chosen.ok
        self.event(path, "vote", method=b["method"], counts={str(k): v for k, v in counts.items()},
                   chosen=extract_final_answer(chosen.draft))


_NUMERIC_SPAN = re.compile(r"[\s$\-+\d.,/%eE]*")


def answer_key(text: str) -> str | float | None:
    """Normalized final answer for voting: a rounded number or squashed text."""
    span = extract_final_answer(text) if text else None
    if span is None:
        return None
    if _NUMERIC_SPAN.fullmatch(span):
        num = parse_number(f"Final answer: {span}")
        if num is not None:
            return round(num, 6)
    return re.sub(r"\s+", "", span).lower().rstrip(".")


def run_harness(
    genotype: Genotype,
    problem: Problem,
    client: ModelClient,
    *,
    sandbox: Sandbox = run_python,
    seed: int | None = None,
    context: dict[str, Any] | None = None,
) -> RunResult:
    """Run `genotype` on one problem. Raises `InvalidGenotype` if it is invalid.

    `seed` (optional) is passed to the client, incremented per call.
    `context` is extra metadata forwarded to `client.chat` (and its call log).
    """
    if not isinstance(problem, Problem):
        raise TypeError(f"run_harness takes an eval.Problem (question only), got {type(problem).__name__}")
    check(genotype)
    g = with_defaults(genotype)
    run = _Run(g, problem, client, sandbox, seed, context)
    st = _State()
    start = time.perf_counter()
    try:
        run.exec("body", g["body"], st)
    except _BudgetExhausted:
        run.result.budget_exhausted = True
        run.event("body", "budget_exhausted", max_calls=g["params"]["max_calls"])
    run.result.latency_s = time.perf_counter() - start
    run.result.answer = st.draft
    return run.result
