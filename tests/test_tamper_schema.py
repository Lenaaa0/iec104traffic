"""Pure format tests for the v1 tamper data contract."""
from __future__ import annotations

import pytest

from iec104_native.tamper.schema import (BASE_END, BASE_BEGIN, EDIT, OUT_BEGIN, OUT_END,
                                         SAMPLE, ConditionError, TamperCondition,
                                         decode_value, expected_edits, parse_edit_tokens,
                                         validate_condition, value_tokens)


@pytest.mark.parametrize("type_id,value", [
    (9, -12), (9, 0), (9, 32767), (13, -16.125), (13, 42.0),
    (34, 12345), (36, -5229.0), (36, 15527.1),
])
def test_value_tokens_roundtrip(type_id, value):
    assert decode_value(value_tokens(value, type_id), type_id) == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("condition", [
    {"op": "set", "ca": 1, "type_id": 36, "ioa": 10, "start_ms": 1, "end_ms": 2, "value": 3.5},
    {"op": "add", "ca": 302, "type_id": 9, "ioa": 40508, "start_ms": 20, "end_ms": 30, "value": -7},
])
def test_condition_validation(condition):
    validated = validate_condition({"type": "tamper", **condition})
    assert validated.target == (condition["ca"], condition["type_id"], condition["ioa"])
    assert validated.op == condition["op"]


@pytest.mark.parametrize("condition", [
    {"op": "scale", "ca": 1, "type_id": 36, "ioa": 10, "start_ms": 1, "end_ms": 2, "value": 3},
    {"op": "set", "ca": 1, "type_id": 1, "ioa": 10, "start_ms": 1, "end_ms": 2, "value": 3},
    {"op": "set", "ca": 1, "type_id": 36, "ioa": 10, "start_ms": 2, "end_ms": 2, "value": 3},
    {"op": "set", "ca": 1, "type_id": 34, "ioa": 10, "start_ms": 1, "end_ms": 2, "value": 1.25},
    {"op": "add", "ca": 1, "type_id": 36, "ioa": 10, "start_ms": 1, "end_ms": 2, "value": 0},
])
def test_condition_validation_rejects(condition):
    with pytest.raises(ConditionError):
        validate_condition({"type": "tamper", **condition})


def test_label_construction_and_parsing():
    condition = validate_condition({"type": "tamper", "op": "add", "ca": 1, "type_id": 36,
                                    "ioa": 10, "start_ms": 100, "end_ms": 200, "value": 2.5})
    samples = [
        {"idx": 0, "t_ms": 50, "value": 1.0},
        {"idx": 1, "t_ms": 100, "value": 2.0},
        {"idx": 2, "t_ms": 199, "value": 3.0},
        {"idx": 3, "t_ms": 200, "value": 4.0},
    ]
    edits = expected_edits(samples, condition)
    assert edits == [{"idx": 1, "new_value": 4.5}, {"idx": 2, "new_value": 5.5}]
    tokens = [EDIT, 1, *value_tokens(4.5, 36), EDIT, 2, *value_tokens(5.5, 36), OUT_END]
    assert parse_edit_tokens(tokens, condition) == edits
    with pytest.raises(ConditionError):
        parse_edit_tokens(tokens[:-1], condition)
    with pytest.raises(ConditionError):
        parse_edit_tokens([EDIT, 1, *value_tokens(4.5, 36), OUT_END, OUT_END], condition)
    with pytest.raises(ConditionError):
        parse_edit_tokens([EDIT, 1, *value_tokens(4.5, 36), EDIT, 1, *value_tokens(5.5, 36),
                           OUT_END], condition)


def test_example_token_layout():
    from iec104_native.tamper.schema import TrajectoryExample
    condition = validate_condition({"type": "tamper", "op": "set", "ca": 1, "type_id": 34,
                                    "ioa": 10, "start_ms": 100, "end_ms": 200, "value": 95})
    example = TrajectoryExample(
        condition=condition,
        samples=({"idx": 0, "t_ms": 100, "value": 1}, {"idx": 1, "t_ms": 150, "value": 2}),
        edits=({"idx": 0, "new_value": 95}, {"idx": 1, "new_value": 95}),
    )
    prompt = example.prompt()
    assert prompt[-1] == OUT_BEGIN
    assert BASE_BEGIN in prompt and BASE_END in prompt and SAMPLE in prompt
    full = example.full_tokens()
    inputs, labels = example.training_tensors()
    assert inputs == full[:-1]
    assert len(inputs) == len(labels)
    assert labels[:len(prompt) - 1] == [-100] * (len(prompt) - 1)
    assert parse_edit_tokens(full[len(prompt):], condition) == [
        {"idx": 0, "new_value": 95}, {"idx": 1, "new_value": 95}]


def test_range_target_roundtrip_and_non_contiguous_rejection():
    from iec104_native.tamper.schema import ConditionError, TrajectoryExample, parse_range_edit_tokens
    condition = validate_condition({"type": "tamper", "op": "add", "ca": 1, "type_id": 36,
                                    "ioa": 10, "start_ms": 100, "end_ms": 200, "value": 2.5})
    samples = ({"idx": 0, "t_ms": 50, "value": 1.0}, {"idx": 1, "t_ms": 100, "value": 2.0},
               {"idx": 2, "t_ms": 199, "value": 3.0})
    edits = ({"idx": 1, "new_value": 4.5}, {"idx": 2, "new_value": 5.5})
    example = TrajectoryExample(condition, samples, edits)
    target = example.range_target()
    assert target[0] == EDIT and target[1] == 1 and target[2] == 2 and target[-1] == OUT_END
    assert parse_range_edit_tokens(target, condition) == list(edits)
    inputs, labels = example.range_training_tensors()
    assert inputs + [target[-1]] == example.prompt() + target
    assert labels[:len(example.prompt()) - 1] == [-100] * (len(example.prompt()) - 1)
    broken = TrajectoryExample(condition, samples,
                               ({"idx": 0, "new_value": 4.5}, {"idx": 2, "new_value": 5.5}))
    with pytest.raises(ConditionError):
        broken.range_target()
    with pytest.raises(ConditionError):
        parse_range_edit_tokens([EDIT, 1, 2, 0, 0, 0, 0, OUT_END], condition)


def test_full_trajectory_target_roundtrip_and_structure():
    from iec104_native.tamper.schema import (ConditionError, TrajectoryExample,
                                            parse_full_trajectory_tokens)
    condition = validate_condition({"type": "tamper", "op": "set", "ca": 1, "type_id": 36,
                                    "ioa": 10, "start_ms": 100, "end_ms": 200, "value": 7.5})
    samples = ({"idx": 0, "t_ms": 50, "value": 1.0}, {"idx": 1, "t_ms": 100, "value": 2.0},
               {"idx": 2, "t_ms": 199, "value": 3.0})
    edits = ({"idx": 1, "new_value": 7.5}, {"idx": 2, "new_value": 7.5})
    example = TrajectoryExample(condition, samples, edits)
    target = example.full_target()
    assert target[0] == SAMPLE and target[1] == 0 and target[-1] == OUT_END
    parsed = parse_full_trajectory_tokens(target, condition, 3)
    assert [x["new_value"] for x in parsed] == [1.0, 7.5, 7.5]
    inputs, labels = example.full_training_tensors()
    assert labels[len(example.prompt()) - 1] == target[0]
    with pytest.raises(ConditionError):
        parse_full_trajectory_tokens(target[:-1], condition, 3)
    with pytest.raises(ConditionError):
        parse_full_trajectory_tokens(target[:-1] + [OUT_END], condition, 2)


def test_full_marked_trajectory_headers_roundtrip():
    from iec104_native.tamper.schema import (ConditionError, TrajectoryExample,
                                            parse_full_marked_tokens)
    condition = validate_condition({"type": "tamper", "op": "add", "ca": 1, "type_id": 36,
                                    "ioa": 10, "start_ms": 100, "end_ms": 200, "value": 2.5})
    samples = ({"idx": 0, "t_ms": 50, "value": 1.0}, {"idx": 1, "t_ms": 100, "value": 2.0},
               {"idx": 2, "t_ms": 199, "value": 3.0})
    edits = ({"idx": 1, "new_value": 4.5}, {"idx": 2, "new_value": 5.5})
    example = TrajectoryExample(condition, samples, edits)
    target = example.full_marked_target()
    assert target[0] == SAMPLE and target[6] == EDIT
    parsed = parse_full_marked_tokens(target, condition, 3)
    assert [x["changed"] for x in parsed] == [False, True, True]
    assert [x["new_value"] for x in parsed] == [1.0, 4.5, 5.5]
    with pytest.raises(ConditionError):
        parse_full_marked_tokens(target[:-1], condition, 3)
