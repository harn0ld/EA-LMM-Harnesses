"""LLM operators: mutation and crossover of harness genotypes via Claude.

The mutator receives the genotype (JSON) plus failed execution traces
(`RunResult.failure_trace()`) and returns a changed genotype; crossover
receives two parents and returns one child. Every offspring must pass
`dsl.validate`. An invalid or unparsable answer is sent back with the
errors for another try (at most `max_attempts` calls); after that the
operator falls back to a classical operator (or raises if `fallback=False`).

Haiku 5.5 takes no temperature, so diversity comes from the prompt: each
call gets a randomly chosen focus (prompt wording, structure, parameters).

    llm = LLMOperators(ClaudeClient(budget=BudgetGuard(run_id="run1")), rng=random.Random(0))
    out = llm.mutate(genotype, failures=[run_result, ...])
    out.genotype, out.source            # "llm" or "fallback"
    out = llm.crossover(parent_a, parent_b)
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

import yaml

from evo.operators import classical_mutation, subtree_crossover
from harness.dsl import (
    BLOCK_SCHEMAS,
    GLOBAL_SCHEMA,
    MAX_BLOCKS,
    MAX_DEPTH,
    PLACEHOLDERS,
    Genotype,
    ParamSpec,
    to_json,
    validate,
)


class Completer(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> Any: ...  # returns an object with `.text`


# --- DSL description for the prompt --------------------------------------------------


def _describe_spec(name: str, spec: ParamSpec) -> str:
    if spec.kind in ("int", "float"):
        desc = f"{spec.kind} in [{spec.low:g}, {spec.high:g}]"
    elif spec.kind == "choice":
        desc = "one of " + " | ".join(map(str, spec.choices))
    elif spec.kind == "block":
        desc = "one block (required)"
    elif spec.kind == "blocks":
        desc = f"list of blocks (at least {spec.min_items}, required)"
    else:
        desc = spec.kind
    if spec.optional:
        desc += " or null"
    if not spec.is_child and spec.kind != "text":
        desc += f", default {json.dumps(spec.default)}"
    if spec.doc:
        desc += f" - {spec.doc}"
    return f"  - {name}: {desc}"


def dsl_reference() -> str:
    """Plain-text description of the genotype format, generated from the schema."""
    lines = [
        "A harness genotype is a JSON object {\"name\": str, \"params\": {...}, \"body\": <block>}.",
        "Global params (all optional):",
        *(_describe_spec(k, s) for k, s in GLOBAL_SCHEMA.items()),
        "  answer_format must ask for a line 'Final answer: <answer>'.",
        "A block is an object with a \"type\" and that type's parameters (missing ones take the default).",
    ]
    for btype, schema in BLOCK_SCHEMAS.items():
        lines.append(f"Block {btype}:")
        lines += [_describe_spec(k, s) for k, s in schema.items()]
    lines += [
        "Text parameters are prompt templates. Allowed placeholders: "
        + ", ".join(f"{{{k}}} ({v})" for k, v in PLACEHOLDERS.items())
        + ". No other {name} fields; write {{ and }} for literal braces.",
        f"Limits: at most {MAX_BLOCKS} blocks, nesting depth at most {MAX_DEPTH}.",
        "Semantics: seq runs steps in order; cot is one model call; run_python lets the model write "
        "Python, runs it and shows the output; retry reruns its body while the answer is missing or "
        "failed; verify checks the draft (format/model/code); reflect critiques and revises; sample_n "
        "runs its body n times and a following vote picks the answer. Every model call costs; the "
        "executor is a small local model (Qwen3 0.6B-8B), so prompts must be short and explicit.",
    ]
    return "\n".join(lines)


SYSTEM = (
    "You improve harnesses (inference-time programs) that make a small language model solve math "
    "word problems with a Python sandbox. You edit harness genotypes written in a JSON DSL.\n\n"
    + dsl_reference()
    + "\n\nAnswer with the complete new genotype as one JSON object in a ```json code block, "
    "preceded by at most two sentences saying what you changed and why. The genotype must be "
    "valid under the DSL above."
)

MUTATION_FOCUS = (
    "Rewrite one or more prompt templates so the model avoids the failures shown.",
    "Change the structure: add, remove, reorder or wrap blocks to fix the failures shown.",
    "Tune numeric and choice parameters (turns, retries, samples, temperatures, token limits).",
    "Make the harness cheaper (fewer model calls) without hurting accuracy on these failures.",
    "Make one targeted change you judge most likely to fix the failures shown.",
)


# --- parsing -------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_-]*)[ \t]*\n(.*?)```", re.DOTALL)


def _balanced_objects(text: str) -> list[str]:
    """Top-level `{...}` spans, respecting JSON strings."""
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start : i + 1])
    return out


def _load(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None


def _unwrap(obj: Any) -> Any:
    if isinstance(obj, dict) and "body" not in obj:
        for key in ("genotype", "harness", "child", "offspring"):
            if isinstance(obj.get(key), dict):
                return obj[key]
        if "type" in obj and obj.get("type") in BLOCK_SCHEMAS:
            return {"body": obj}  # a bare root block
    return obj


def parse_genotype(text: str) -> Genotype | None:
    """Best-effort extraction of a genotype dict from a model reply.

    Tries fenced code blocks (last first), then top-level `{...}` spans
    (largest first), then the whole text; JSON first, YAML as a fallback.
    Returns None if nothing parses to a mapping.
    """
    candidates: list[str] = [m.group(2) for m in _FENCE_RE.finditer(text)][::-1]
    candidates += sorted(_balanced_objects(text), key=len, reverse=True)
    candidates.append(text)
    first_dict: Genotype | None = None
    for cand in candidates:
        obj = _unwrap(_load(cand))
        if isinstance(obj, dict):
            if "body" in obj:
                return obj
            first_dict = first_dict or obj
    return first_dict


# --- operators -----------------------------------------------------------------------


@dataclass
class LLMOutcome:
    genotype: Genotype
    source: str  # "llm" | "fallback"
    attempts: int
    errors: list[list[str]] = field(default_factory=list)  # validation errors per failed attempt
    cost_usd: float = 0.0


def _trace_text(failure: Any, max_chars: int) -> str:
    if hasattr(failure, "failure_trace"):
        return failure.failure_trace(max_chars=max_chars)
    text = str(failure)
    return text if len(text) <= max_chars else text[:max_chars] + "\n... [truncated]"


def _failures_block(failures: Iterable[Any] | None, max_failures: int, max_chars: int) -> str:
    items = list(failures or [])[:max_failures]
    if not items:
        return "No failed traces are available."
    return "\n\n".join(
        f"--- failed trace {i + 1} ---\n{_trace_text(f, max_chars)}" for i, f in enumerate(items)
    )


class LLMOperators:
    """LLM mutation and crossover with validation, bounded retries and fallback."""

    def __init__(
        self,
        client: Completer,
        *,
        rng: random.Random,
        max_attempts: int = 3,
        fallback: bool = True,
        max_failures: int = 3,
        trace_chars: int = 3000,
        max_tokens: int = 4096,
    ) -> None:
        self.client = client
        self.rng = rng
        self.max_attempts = max_attempts
        self.fallback = fallback
        self.max_failures = max_failures
        self.trace_chars = trace_chars
        self.max_tokens = max_tokens

    def mutate(
        self,
        genotype: Genotype,
        failures: Iterable[Any] | None = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> LLMOutcome:
        """Changed prompt(s) or structure of `genotype`, guided by failed traces
        (strings or `RunResult`s)."""
        focus = self.rng.choice(MUTATION_FOCUS)
        prompt = (
            "Current harness genotype:\n```json\n"
            + to_json(genotype, indent=2)
            + "\n```\n\nFailed execution traces of this harness (problems it got wrong):\n\n"
            + _failures_block(failures, self.max_failures, self.trace_chars)
            + f"\n\nTask: {focus}\nReturn the full mutated genotype."
        )
        return self._run(
            prompt,
            parents=[genotype],
            fallback=lambda: classical_mutation(genotype, self.rng),
            context={"operator": "llm_mutation", "focus": focus, **(context or {})},
        )

    def crossover(
        self,
        a: Genotype,
        b: Genotype,
        failures_a: Iterable[Any] | None = None,
        failures_b: Iterable[Any] | None = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> LLMOutcome:
        """One child combining the strengths of parents `a` and `b`."""
        prompt = (
            "Parent A:\n```json\n" + to_json(a, indent=2) + "\n```\n\n"
            "Failed traces of parent A:\n\n"
            + _failures_block(failures_a, self.max_failures, self.trace_chars)
            + "\n\nParent B:\n```json\n" + to_json(b, indent=2) + "\n```\n\n"
            "Failed traces of parent B:\n\n"
            + _failures_block(failures_b, self.max_failures, self.trace_chars)
            + "\n\nTask: combine the two parents into one child harness that keeps the parts of each "
            "that look most useful. Return the full child genotype."
        )
        return self._run(
            prompt,
            parents=[a, b],
            fallback=lambda: subtree_crossover(a, b, self.rng),
            context={"operator": "llm_crossover", **(context or {})},
        )

    def _run(
        self,
        prompt: str,
        *,
        parents: list[Genotype],
        fallback: Any,
        context: dict[str, Any],
    ) -> LLMOutcome:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        errors: list[list[str]] = []
        cost = 0.0
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            # BudgetExceeded propagates: never fall back silently when out of budget.
            res = self.client.complete(
                messages,
                system=SYSTEM,
                max_tokens=self.max_tokens,
                context={**context, "attempt": attempt},
            )
            cost += float(getattr(res, "cost_usd", 0.0) or 0.0)
            text = getattr(res, "text", "") or ""
            child = parse_genotype(text)
            if child is None:
                errs = ["no JSON genotype object found in the reply"]
            else:
                errs = validate(child)
                if not errs and any(child == p for p in parents):
                    errs = ["the genotype is identical to a parent; make a real change"]
            if not errs:
                return LLMOutcome(copy.deepcopy(child), "llm", attempts, errors, cost)
            errors.append(errs)
            messages = messages + [
                {"role": "assistant", "content": text or "(empty reply)"},
                {
                    "role": "user",
                    "content": "That genotype is invalid:\n"
                    + "\n".join(f"- {e}" for e in errs[:20])
                    + "\nFix these problems and return the full corrected genotype as one JSON object "
                    "in a ```json code block.",
                },
            ]
        if not self.fallback:
            raise ValueError(f"LLM operator produced no valid genotype in {attempts} attempts: {errors[-1]}")
        return LLMOutcome(fallback(), "fallback", attempts, errors, cost)
