import json

import pytest

from harness.dsl import (
    BLOCK_SCHEMAS,
    GLOBAL_SCHEMA,
    InvalidGenotype,
    check,
    from_json,
    from_yaml,
    iter_blocks,
    load_genotype,
    render,
    template_fields,
    to_json,
    to_yaml,
    validate,
    with_defaults,
)

REACT = {
    "name": "react",
    "params": {"temperature": 0.0, "max_tokens": 512},
    "body": {
        "type": "retry",
        "max_retries": 1,
        "body": {
            "type": "seq",
            "steps": [
                {"type": "run_python", "max_turns": 4},
                {"type": "verify", "method": "format"},
            ],
        },
    },
}


def test_valid_minimal_and_nested():
    assert validate({"body": {"type": "cot"}}) == []
    assert validate(REACT) == []


def test_every_block_type_with_defaults_is_valid():
    child = {"type": "cot"}
    for btype, schema in BLOCK_SCHEMAS.items():
        block = {"type": btype}
        for key, spec in schema.items():
            if spec.kind == "block":
                block[key] = child
            elif spec.kind == "blocks":
                block[key] = [child]
        if btype not in ("cot", "run_python", "reflect"):  # needs an answer block somewhere
            block = {"type": "seq", "steps": [{"type": "cot"}, block]}
        assert validate({"body": block}) == [], btype
        full = with_defaults({"body": block})
        assert validate(full) == [], btype


@pytest.mark.parametrize(
    "genotype, fragment",
    [
        ([], "expected a mapping"),
        ({"params": {}}, "body: missing"),
        ({"body": {"type": "nope"}}, "unknown block type 'nope'"),
        ({"body": {"type": "cot", "foo": 1}}, "body.foo: unknown parameter for cot"),
        ({"body": {"type": "run_python", "max_turns": 12}}, "body.max_turns: 12 out of range [1, 8]"),
        ({"body": {"type": "run_python", "max_turns": 2.5}}, "expected int"),
        ({"body": {"type": "run_python", "max_turns": True}}, "expected int"),
        ({"body": {"type": "verify", "method": "oracle"}}, "not one of format, model, code"),
        ({"body": {"type": "cot", "prompt": "Q: {questoin}"}}, "unknown placeholder(s) {questoin}"),
        ({"body": {"type": "cot", "prompt": 3}}, "expected text"),
        ({"body": {"type": "cot", "new_conversation": None}}, "must not be null"),
        ({"body": {"type": "retry"}}, "body.body: missing"),
        ({"body": {"type": "seq", "steps": []}}, "at least 1"),
        ({"body": {"type": "seq", "steps": [{"type": "cot"}, "cot"]}}, "body.steps[1]: expected a block"),
        ({"params": {"temp": 1}, "body": {"type": "cot"}}, "params.temp: unknown global parameter"),
        ({"params": {"max_tokens": 10}, "body": {"type": "cot"}}, "params.max_tokens: 10 out of range"),
        ({"params": {"answer_format": "Answer:"}, "body": {"type": "cot"}}, "must ask for a 'Final answer"),
        ({"extra": 1, "body": {"type": "cot"}}, "extra: unknown top-level key"),
    ],
)
def test_validation_errors(genotype, fragment):
    errors = validate(genotype)
    assert any(fragment in e for e in errors), errors


def test_nested_error_path_and_check_raises():
    bad = json.loads(json.dumps(REACT))
    bad["body"]["body"]["steps"][0]["max_turns"] = 0
    errors = validate(bad)
    assert errors == ["body.body.steps[0].max_turns: 0 out of range [1, 8]"]
    with pytest.raises(InvalidGenotype) as exc:
        check(bad)
    assert exc.value.errors == errors


def test_depth_and_size_limits():
    block = {"type": "cot"}
    for _ in range(10):
        block = {"type": "retry", "body": block}
    assert any("nesting deeper" in e for e in validate({"body": block}))
    wide = {"type": "seq", "steps": [{"type": "cot"}] * 45}
    assert any("too many blocks" in e for e in validate({"body": wide}))


def test_optional_params_accept_null():
    assert validate({"body": {"type": "cot", "temperature": None}}) == []
    assert validate({"body": {"type": "seq", "steps": [{"type": "cot"}, {"type": "verify", "prompt": None}]}}) == []


def test_templates():
    assert template_fields("{question} {{literal}} {draft}") == ["question", "draft"]
    assert render("Q: {question} {{x}} {missing}", {"question": "2+2"}) == "Q: 2+2 {x} "
    assert validate({"body": {"type": "cot", "prompt": "print(f'{{x}}') {question}"}}) == []


def test_with_defaults_fills_everything_and_does_not_mutate():
    g = {"body": {"type": "seq", "steps": [{"type": "cot"}]}}
    full = with_defaults(g)
    assert set(full["params"]) == set(GLOBAL_SCHEMA)
    assert set(full["body"]["steps"][0]) == {"type", *BLOCK_SCHEMAS["cot"]}
    assert g == {"body": {"type": "seq", "steps": [{"type": "cot"}]}}


def test_iter_blocks_paths():
    paths = [(p, b["type"]) for p, b in iter_blocks(REACT)]
    assert paths == [
        ("body", "retry"),
        ("body.body", "seq"),
        ("body.body.steps[0]", "run_python"),
        ("body.body.steps[1]", "verify"),
    ]


def test_json_yaml_round_trip(tmp_path):
    assert from_json(to_json(REACT)) == REACT
    assert from_yaml(to_yaml(REACT)) == REACT
    full = with_defaults(REACT)
    assert from_yaml(to_yaml(full)) == full
    (tmp_path / "g.yaml").write_text(to_yaml(REACT))
    (tmp_path / "g.json").write_text(to_json(REACT))
    assert load_genotype(tmp_path / "g.yaml") == REACT
    assert load_genotype(tmp_path / "g.json") == REACT
    (tmp_path / "bad.yaml").write_text("body: {type: cot, rounds: 2}\n")
    with pytest.raises(InvalidGenotype):
        load_genotype(tmp_path / "bad.yaml")


def test_schema_is_complete_for_mutation():
    for schema in [GLOBAL_SCHEMA, *BLOCK_SCHEMAS.values()]:
        for name, spec in schema.items():
            if spec.kind in ("int", "float"):
                assert spec.low is not None and spec.high is not None, name
            if spec.kind == "choice":
                assert spec.default in spec.choices, name


@pytest.mark.parametrize(
    "body",
    [
        {"type": "verify", "method": "format"},  # g4-37 of the pilot: no call, no answer
        {"type": "verify", "method": "model"},  # no draft -> verify makes no call
        {"type": "seq", "steps": [{"type": "vote"}]},  # g5-48 of the pilot
        {"type": "sample_n", "body": {"type": "verify", "method": "code"}},
        {"type": "retry", "body": {"type": "seq", "steps": [{"type": "verify"}, {"type": "vote"}]}},
    ],
)
def test_genotype_without_answer_block_is_invalid(body):
    errors = validate({"body": body})
    assert any("needs at least one answer block" in e for e in errors), errors


@pytest.mark.parametrize("leaf", ["cot", "run_python", "reflect"])
def test_any_answer_block_is_enough(leaf):
    assert validate({"body": {"type": "seq", "steps": [{"type": "vote"}, {"type": leaf}]}}) == []
