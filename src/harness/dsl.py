"""Harness DSL: genotype format, parameter schema, validation, serialization.

A genotype is a plain JSON/YAML-serializable dict:

    name: react_python                 # optional label
    params:                            # global parameters (all optional)
      temperature: 0.0
      max_tokens: 1024
      answer_format: "End your response with a line 'Final answer: <answer>'."
      system: ""
      max_calls: 16                    # hard cap on model calls per problem
    body:                              # one block (the root of the tree)
      type: seq
      steps:
        - {type: run_python, max_turns: 4}
        - {type: verify, method: format}

Every block is a dict with a `type` key plus that type's parameters (see
`BLOCK_SCHEMAS`). Container blocks hold children: `seq.steps` (list),
`retry.body` and `sample_n.body` (one block). Missing parameters take the
schema default (`with_defaults`).

Prompt templates are plain text with `{placeholder}` fields from
`PLACEHOLDERS`; write `{{` and `}}` for literal braces. Unknown placeholders
are validation errors.

The schema is declarative (`ParamSpec`) so operators can mutate parameters
within their range and `validate` can reject invalid offspring.

A valid genotype must contain at least one answer block (`ANSWER_BLOCKS`:
cot, run_python or reflect). Without one the harness never calls the model
and never produces an answer (e.g. a lone `verify: format` or `seq: [vote]`):
zero cost and zero accuracy, a degenerate point that NSGA-II would keep on
the cost end of the front.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

Genotype = dict[str, Any]
Block = dict[str, Any]

# --- templates ----------------------------------------------------------------

PLACEHOLDERS = {
    "question": "the problem text",
    "answer_format": "the global answer-format instruction",
    "draft": "the current candidate answer (last model output that set it)",
    "feedback": "the last verifier / critique / sandbox error text",
    "result": "the last sandbox result (stdout and error), as shown to the model",
}

_TEMPLATE_RE = re.compile(r"\{\{|\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\}")


def template_fields(template: str) -> list[str]:
    """Placeholder names used in `template` (escaped braces excluded)."""
    return [m.group(1) for m in _TEMPLATE_RE.finditer(template) if m.group(1)]


def render(template: str, values: dict[str, str]) -> str:
    """Fill `{name}` placeholders; `{{`/`}}` become literal braces."""

    def sub(m: re.Match[str]) -> str:
        if m.group(0) == "{{":
            return "{"
        if m.group(0) == "}}":
            return "}"
        return str(values.get(m.group(1), ""))

    return _TEMPLATE_RE.sub(sub, template)


# --- parameter schema -----------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """Declarative description of one parameter.

    kind: "int" | "float" | "bool" | "choice" | "text" | "block" | "blocks".
    `low`/`high` bound numbers (inclusive); `choices` lists allowed values.
    `optional` params may be null (None), meaning "inherit" (e.g. a block's
    temperature falls back to the enclosing sample_n or the global value).
    `min_items` applies to "blocks".
    """

    kind: str
    default: Any = None
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()
    optional: bool = False
    min_items: int = 0
    doc: str = ""

    @property
    def is_child(self) -> bool:
        return self.kind in ("block", "blocks")


ANSWER_MARKER = "Final answer"

DEFAULT_ANSWER_FORMAT = (
    "End your response with a line of the form 'Final answer: <answer>'."
)

GLOBAL_SCHEMA: dict[str, ParamSpec] = {
    "temperature": ParamSpec("float", 0.0, 0.0, 1.5, doc="sampling temperature"),
    "max_tokens": ParamSpec("int", 1024, 64, 4096, doc="max tokens per model call"),
    "answer_format": ParamSpec(
        "text", DEFAULT_ANSWER_FORMAT, doc="answer-format instruction; must mention 'Final answer'"
    ),
    "system": ParamSpec("text", "", doc="system prompt (empty: none)"),
    "max_calls": ParamSpec("int", 16, 1, 64, doc="hard cap on model calls per problem"),
}

_TEMP = ParamSpec("float", None, 0.0, 1.5, optional=True, doc="override temperature")
_MAXTOK = ParamSpec("int", None, 64, 4096, optional=True, doc="override max_tokens")
_NEWCONV = ParamSpec("bool", False, doc="start a new conversation instead of continuing")

PROMPT_COT = (
    "Solve the following problem. Think step by step.\n\n"
    "Problem: {question}\n\n{answer_format}"
)
PROMPT_RUN_PYTHON = (
    "Solve the following problem by writing Python code.\n"
    "Put the code in a single ```python code block and print the result. "
    "You will see the output and can then fix the code or give the final answer.\n\n"
    "Problem: {question}\n\n{answer_format}"
)
PROMPT_OBSERVATION = (
    "Output of your code:\n{result}\n\n"
    "If the output answers the problem, reply with the final answer. "
    "{answer_format} Otherwise fix the code and send a new ```python code block."
)
PROMPT_VERIFY_MODEL = (
    "Problem: {question}\n\nProposed solution:\n{draft}\n\n"
    "Check the solution carefully, step by step. "
    "End with 'VERDICT: CORRECT' or 'VERDICT: INCORRECT'."
)
PROMPT_VERIFY_CODE = (
    "Problem: {question}\n\nProposed solution:\n{draft}\n\n"
    "Write Python code that independently checks whether the final answer is correct. "
    "Put it in a single ```python code block. It must print True if the answer is "
    "correct and False otherwise, as the last line of output."
)
PROMPT_CRITIQUE = (
    "Problem: {question}\n\nProposed solution:\n{draft}\n\n"
    "Review the solution and point out any mistakes. "
    "If it is fully correct, end with 'VERDICT: CORRECT'."
)
PROMPT_REVISE = (
    "Problem: {question}\n\nPrevious solution:\n{draft}\n\n"
    "Feedback:\n{feedback}\n\n"
    "Write a corrected, complete solution.\n\n{answer_format}"
)
PROMPT_RETRY_NOTE = (
    "A previous attempt failed.\nPrevious answer:\n{draft}\n\n"
    "Feedback:\n{feedback}\n\nAvoid the same mistake."
)

BLOCK_SCHEMAS: dict[str, dict[str, ParamSpec]] = {
    "seq": {
        "steps": ParamSpec("blocks", min_items=1, doc="blocks run in order"),
    },
    "cot": {
        "prompt": ParamSpec("text", PROMPT_COT, doc="user message template"),
        "new_conversation": _NEWCONV,
        "temperature": _TEMP,
        "max_tokens": _MAXTOK,
    },
    "run_python": {
        "prompt": ParamSpec("text", PROMPT_RUN_PYTHON, doc="first user message template"),
        "observation": ParamSpec("text", PROMPT_OBSERVATION, doc="message after each code run"),
        "max_turns": ParamSpec("int", 3, 1, 8, doc="model calls in the code loop (1 = PoT)"),
        "final_from_stdout": ParamSpec(
            "bool", False, doc="if the model gives no final answer, use the last stdout line"
        ),
        "timeout_s": ParamSpec("float", 10.0, 1.0, 30.0),
        "memory_mb": ParamSpec("int", 512, 128, 1024),
        "new_conversation": _NEWCONV,
        "temperature": _TEMP,
        "max_tokens": _MAXTOK,
    },
    "retry": {
        "body": ParamSpec("block", doc="block to (re)run"),
        "max_retries": ParamSpec("int", 2, 1, 5, doc="extra attempts while the state is not ok"),
        "note": ParamSpec(
            "text", PROMPT_RETRY_NOTE, doc="prepended to the next user message of a retry ('' = none)"
        ),
    },
    "verify": {
        "method": ParamSpec("choice", "model", choices=("format", "model", "code")),
        "prompt": ParamSpec(
            "text", None, optional=True, doc="template; null = default for the method"
        ),
        "temperature": _TEMP,
        "max_tokens": _MAXTOK,
    },
    "reflect": {
        "rounds": ParamSpec("int", 1, 1, 4, doc="critique + revise rounds"),
        "when": ParamSpec("choice", "always", choices=("always", "failed")),
        "stop_when_correct": ParamSpec("bool", True, doc="stop if the critique says CORRECT"),
        "critique_prompt": ParamSpec("text", PROMPT_CRITIQUE),
        "revise_prompt": ParamSpec("text", PROMPT_REVISE),
        "temperature": _TEMP,
        "max_tokens": _MAXTOK,
    },
    "sample_n": {
        "body": ParamSpec("block", doc="block run n times independently"),
        "n": ParamSpec("int", 3, 2, 16),
        "temperature": ParamSpec(
            "float", 0.7, 0.0, 1.5, optional=True, doc="temperature inside the body (null = inherit)"
        ),
    },
    "vote": {
        "method": ParamSpec("choice", "majority", choices=("majority", "first_ok")),
        "prefer_ok": ParamSpec("bool", True, doc="only consider ok candidates if there are any"),
    },
}

BLOCK_TYPES = tuple(BLOCK_SCHEMAS)
MODEL_BLOCKS = ("cot", "run_python", "verify", "reflect")
# Blocks that always call the model when reached and write the draft. verify
# makes no call without a draft, and vote / seq / retry / sample_n never call it.
ANSWER_BLOCKS = ("cot", "run_python", "reflect")
MAX_DEPTH = 8
MAX_BLOCKS = 40

# --- validation -----------------------------------------------------------------


class InvalidGenotype(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("invalid genotype:\n" + "\n".join(f"- {e}" for e in errors))


def validate(genotype: Any) -> list[str]:
    """Return a list of human-readable errors (empty if the genotype is valid)."""
    errors: list[str] = []
    if not isinstance(genotype, dict):
        return [f"genotype: expected a mapping, got {type(genotype).__name__}"]
    for key in genotype:
        if key not in ("name", "params", "body"):
            errors.append(f"{key}: unknown top-level key (allowed: name, params, body)")
    name = genotype.get("name")
    if name is not None and not isinstance(name, str):
        errors.append("name: expected a string")
    params = genotype.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        errors.append("params: expected a mapping")
    else:
        for key, value in params.items():
            spec = GLOBAL_SCHEMA.get(key)
            if spec is None:
                errors.append(f"params.{key}: unknown global parameter (allowed: {', '.join(GLOBAL_SCHEMA)})")
            else:
                errors += _check_value(f"params.{key}", spec, value)
        fmt = params.get("answer_format")
        if isinstance(fmt, str) and ANSWER_MARKER.lower() not in fmt.lower():
            errors.append(f"params.answer_format: must ask for a '{ANSWER_MARKER}: ...' line")
    if "body" not in genotype:
        errors.append("body: missing (the root block)")
    else:
        counter = [0]
        body_errors = _check_block("body", genotype["body"], 1, counter)
        errors += body_errors
        if counter[0] > MAX_BLOCKS:
            errors.append(f"body: too many blocks ({counter[0]} > {MAX_BLOCKS})")
        if not body_errors and not any(b["type"] in ANSWER_BLOCKS for _, b in iter_blocks(genotype)):
            errors.append(
                f"body: needs at least one answer block ({', '.join(ANSWER_BLOCKS)}); "
                "without one the harness makes no model call and gives no answer"
            )
    return errors


def check(genotype: Any) -> None:
    """Raise `InvalidGenotype` if `validate` finds errors."""
    errors = validate(genotype)
    if errors:
        raise InvalidGenotype(errors)


def _check_block(path: str, block: Any, depth: int, counter: list[int]) -> list[str]:
    if not isinstance(block, dict):
        return [f"{path}: expected a block mapping with a 'type' key, got {type(block).__name__}"]
    counter[0] += 1
    if depth > MAX_DEPTH:
        return [f"{path}: nesting deeper than {MAX_DEPTH}"]
    btype = block.get("type")
    if btype not in BLOCK_SCHEMAS:
        return [f"{path}.type: unknown block type {btype!r} (allowed: {', '.join(BLOCK_TYPES)})"]
    schema = BLOCK_SCHEMAS[btype]
    errors: list[str] = []
    for key in block:
        if key != "type" and key not in schema:
            errors.append(f"{path}.{key}: unknown parameter for {btype} (allowed: {', '.join(schema)})")
    for key, spec in schema.items():
        p = f"{path}.{key}"
        if key not in block:
            if spec.is_child:
                errors.append(f"{p}: missing (required for {btype})")
            continue
        value = block[key]
        if spec.kind == "block":
            errors += _check_block(p, value, depth + 1, counter)
        elif spec.kind == "blocks":
            if not isinstance(value, list):
                errors.append(f"{p}: expected a list of blocks")
            elif len(value) < spec.min_items:
                errors.append(f"{p}: needs at least {spec.min_items} block(s)")
            else:
                for i, child in enumerate(value):
                    errors += _check_block(f"{p}[{i}]", child, depth + 1, counter)
        else:
            errors += _check_value(p, spec, value)
    return errors


def _check_value(path: str, spec: ParamSpec, value: Any) -> list[str]:
    if value is None:
        return [] if spec.optional else [f"{path}: must not be null"]
    kind = spec.kind
    if kind == "bool":
        return [] if isinstance(value, bool) else [f"{path}: expected bool, got {value!r}"]
    if kind in ("int", "float"):
        ok_type = (
            isinstance(value, int) and not isinstance(value, bool)
            if kind == "int"
            else isinstance(value, (int, float)) and not isinstance(value, bool)
        )
        if not ok_type:
            return [f"{path}: expected {kind}, got {value!r}"]
        if (spec.low is not None and value < spec.low) or (spec.high is not None and value > spec.high):
            return [f"{path}: {value!r} out of range [{spec.low:g}, {spec.high:g}]"]
        return []
    if kind == "choice":
        if value not in spec.choices:
            return [f"{path}: {value!r} not one of {', '.join(map(str, spec.choices))}"]
        return []
    if kind == "text":
        if not isinstance(value, str):
            return [f"{path}: expected text, got {type(value).__name__}"]
        unknown = sorted(set(template_fields(value)) - set(PLACEHOLDERS))
        if unknown:
            return [
                f"{path}: unknown placeholder(s) {', '.join('{' + u + '}' for u in unknown)} "
                f"(allowed: {', '.join('{' + p + '}' for p in PLACEHOLDERS)}; use {{{{ }}}} for literal braces)"
            ]
        return []
    raise AssertionError(f"unhandled kind {kind}")


# --- defaults and traversal ---------------------------------------------------


def with_defaults(genotype: Genotype) -> Genotype:
    """Deep copy with every missing global and block parameter filled in."""
    g = copy.deepcopy(genotype)
    params = g.get("params") or {}
    g["params"] = {k: params.get(k, spec.default) for k, spec in GLOBAL_SCHEMA.items()}
    g.setdefault("name", "")
    g["body"] = _block_defaults(g["body"])
    return g


def _block_defaults(block: Block) -> Block:
    out: Block = {"type": block["type"]}
    for key, spec in BLOCK_SCHEMAS[block["type"]].items():
        if spec.kind == "block":
            out[key] = _block_defaults(block[key])
        elif spec.kind == "blocks":
            out[key] = [_block_defaults(b) for b in block[key]]
        else:
            out[key] = block.get(key, spec.default)
    return out


def iter_blocks(genotype: Genotype) -> Iterator[tuple[str, Block]]:
    """Yield (path, block) for every block, depth-first, root first.

    Paths look like `body`, `body.steps[1]`, `body.steps[1].body`.
    """

    def walk(path: str, block: Block) -> Iterator[tuple[str, Block]]:
        yield path, block
        for key, spec in BLOCK_SCHEMAS.get(block.get("type"), {}).items():
            if spec.kind == "block" and isinstance(block.get(key), dict):
                yield from walk(f"{path}.{key}", block[key])
            elif spec.kind == "blocks" and isinstance(block.get(key), list):
                for i, child in enumerate(block[key]):
                    yield from walk(f"{path}.{key}[{i}]", child)

    yield from walk("body", genotype["body"])


# --- serialization --------------------------------------------------------------


def to_json(genotype: Genotype, **kwargs: Any) -> str:
    return json.dumps(genotype, ensure_ascii=False, **kwargs)


def from_json(text: str) -> Genotype:
    return json.loads(text)


def to_yaml(genotype: Genotype) -> str:
    return yaml.safe_dump(genotype, sort_keys=False, allow_unicode=True, width=100)


def from_yaml(text: str) -> Genotype:
    return yaml.safe_load(text)


def load_genotype(path: str | Path) -> Genotype:
    """Load a genotype from a .json, .yaml or .yml file and validate it."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    g = from_json(text) if path.suffix == ".json" else from_yaml(text)
    check(g)
    return g
