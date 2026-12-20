"""Data contract and token mapping for the v1 IEC-104 tamper trajectory task.

The instruction model emits a JSON object with ``type=tamper``.  The
conditional trajectory model consumes a tokenized condition plus the target
measurement's normal samples and emits an edit list.  This module contains only
formatting, validation and serialization; it never decides which samples
should be edited or what their new values should be.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Existing field vocabulary occupies 0..265 (bytes, START, STATION, scene
# tokens).  Keep those indices stable so the new model can be initialized from
# the existing scene checkpoint without touching it.
TAMPER_START = 266
COND_BEGIN = 267
COND_END = 268
OP_SET = 269
OP_ADD = 270
BASE_BEGIN = 271
SAMPLE = 272
BASE_END = 273
OUT_BEGIN = 274
EDIT = 275
OUT_END = 276

VOCAB = 277
SPECIAL_TOKENS = (
    TAMPER_START, COND_BEGIN, COND_END, OP_SET, OP_ADD, BASE_BEGIN, SAMPLE,
    BASE_END, OUT_BEGIN, EDIT, OUT_END,
)

ANALOG_TYPES = (9, 13, 34, 36)
INT_TYPES = (9, 34)
FLOAT_TYPES = (13, 36)
FLOAT_SCALE = 1000

OPS = ("set", "add")
INT_MAX = 32767


class ConditionError(ValueError):
    pass


@dataclass(frozen=True)
class TamperCondition:
    """A single-channel tamper condition in canonical units."""

    op: str
    ca: int
    type_id: int
    ioa: int
    start_ms: int
    end_ms: int
    value: float | int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @property
    def target(self) -> tuple[int, int, int]:
        return self.ca, self.type_id, self.ioa


def _is_int(value) -> bool:
    return type(value) is int


def validate_condition(condition: Mapping | TamperCondition) -> TamperCondition:
    if isinstance(condition, TamperCondition):
        raw = condition.to_dict()
    elif isinstance(condition, Mapping):
        raw = dict(condition)
    else:
        raise ConditionError("condition must be a mapping or TamperCondition")
    if raw.pop("type", "tamper") != "tamper":
        raise ConditionError("condition type must be tamper")
    allowed = {"op", "ca", "type_id", "ioa", "start_ms", "end_ms", "value"}
    extra = set(raw) - allowed
    missing = {"op", "ca", "type_id", "ioa", "start_ms", "end_ms"} - set(raw)
    if extra or missing:
        raise ConditionError(f"bad condition fields: missing={sorted(missing)} extra={sorted(extra)}")
    if raw["op"] not in OPS:
        raise ConditionError("op must be set or add")
    if raw["type_id"] not in ANALOG_TYPES:
        raise ConditionError("type_id must be one of 9, 13, 34, 36")
    if not _is_int(raw["ca"]) or not 0 <= raw["ca"] <= 0xFFFF:
        raise ConditionError("ca must be an integer in [0, 65535]")
    if not _is_int(raw["ioa"]) or not 0 <= raw["ioa"] <= 0xFFFFFF:
        raise ConditionError("ioa must be an integer in [0, 16777215]")
    if not _is_int(raw["start_ms"]) or not _is_int(raw["end_ms"]):
        raise ConditionError("start_ms/end_ms must be integers")
    if raw["start_ms"] < 0 or raw["end_ms"] <= raw["start_ms"]:
        raise ConditionError("time window must satisfy 0 <= start_ms < end_ms")
    value = raw.get("value")
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConditionError("value must be numeric")
    if not math.isfinite(float(value)):
        raise ConditionError("value must be finite")
    if raw["op"] == "add" and float(value) == 0:
        raise ConditionError("add amount must be non-zero")
    if raw["type_id"] in INT_TYPES:
        if float(value) != int(value):
            raise ConditionError("value for type 9/34 must be an integer")
        normalized = int(value)
    else:
        normalized = round(float(value), 3)
    result = TamperCondition(op=str(raw["op"]), ca=int(raw["ca"]), type_id=int(raw["type_id"]),
                             ioa=int(raw["ioa"]), start_ms=int(raw["start_ms"]),
                             end_ms=int(raw["end_ms"]), value=normalized)
    # Reject values that cannot be represented by the v1 field codec.
    value_tokens(result.value, result.type_id)
    return result


def target_header(condition: TamperCondition) -> dict:
    return {"type": "tamper", **condition.to_dict()}


# ---------------------------------------------------------------------------
# Numeric token format
# ---------------------------------------------------------------------------

def value_width(type_id: int) -> int:
    if type_id not in ANALOG_TYPES:
        raise ConditionError("unsupported type_id")
    return 2 if type_id in INT_TYPES else 3


def _quantize(value: float, type_id: int) -> int:
    value = float(value)
    if type_id in INT_TYPES:
        return int(round(value))
    return int(round(value * FLOAT_SCALE))


def value_tokens(value: float, type_id: int) -> tuple[int, ...]:
    """Sign + magnitude bytes, matching the field model's existing numeric style.

    Int types use a two-byte magnitude.  Float types are quantized to 0.001
    and use a three-byte magnitude.  The first token is 0 (>=0) or 1 (<0).
    """
    magnitude = _quantize(value, type_id)
    if type_id in INT_TYPES:
        if not -INT_MAX <= magnitude <= INT_MAX:
            raise ConditionError(f"value outside signed 16-bit range for type {type_id}")
        limit = 0xFFFF
    else:
        limit = (1 << 24) - 1
        if abs(magnitude) > limit:
            raise ConditionError(f"value outside 0.001 fixed-point range for type {type_id}")
    sign = int(magnitude < 0)
    magnitude = abs(magnitude)
    if magnitude > limit:
        raise ConditionError("value outside field representation")
    width = value_width(type_id)
    return (sign,) + tuple((magnitude >> (8 * i)) & 0xFF for i in reversed(range(width)))


def decode_value(tokens: Sequence[int], type_id: int) -> float | int:
    width = value_width(type_id)
    if len(tokens) < width + 1 or tokens[0] not in (0, 1):
        raise ConditionError("bad value token sequence")
    magnitude = 0
    for token in tokens[1:width + 1]:
        if not 0 <= token <= 255:
            raise ConditionError("bad magnitude token")
        magnitude = (magnitude << 8) | token
    value = -magnitude if tokens[0] else magnitude
    if type_id in INT_TYPES:
        return int(value)
    return value / FLOAT_SCALE


def millis_to_tokens(ms: int) -> tuple[int, ...]:
    if not _is_int(ms) or not 0 <= ms <= 0xFFFFFFFF:
        raise ConditionError("time must fit in unsigned 32-bit milliseconds")
    return tuple((ms >> (8 * i)) & 0xFF for i in reversed(range(4)))


def tokens_to_millis(tokens: Sequence[int]) -> int:
    if len(tokens) != 4 or any(not 0 <= token <= 255 for token in tokens):
        raise ConditionError("bad millisecond token sequence")
    return int.from_bytes(bytes(tokens), "big")


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------

def condition_prefix(condition: TamperCondition) -> list[int]:
    condition = validate_condition(condition)
    tokens = [TAMPER_START, COND_BEGIN, OP_SET if condition.op == "set" else OP_ADD,
              condition.type_id]
    tokens.append((condition.ca >> 8) & 0xFF)
    tokens.append(condition.ca & 0xFF)
    tokens.extend(((condition.ioa >> 16) & 0xFF, (condition.ioa >> 8) & 0xFF, condition.ioa & 0xFF))
    tokens.extend(millis_to_tokens(condition.start_ms))
    tokens.extend(millis_to_tokens(condition.end_ms))
    tokens.extend(value_tokens(condition.value, condition.type_id))
    tokens.append(COND_END)
    return tokens


def sample_tokens(index: int, time_ms: int, value: float, condition: TamperCondition) -> list[int]:
    if not _is_int(index) or not 0 <= index <= 255:
        raise ConditionError("sample index must fit in one byte")
    if not _is_int(time_ms) or not 0 <= time_ms <= 0xFFFFFFFF:
        raise ConditionError("sample time must fit in unsigned 32-bit milliseconds")
    return [SAMPLE, index, *millis_to_tokens(time_ms), *value_tokens(value, condition.type_id)]


def edit_tokens(index: int, value: float, condition: TamperCondition) -> list[int]:
    if not _is_int(index) or not 0 <= index <= 255:
        raise ConditionError("edit index must fit in one byte")
    return [EDIT, index, *value_tokens(value, condition.type_id)]


@dataclass(frozen=True)
class TrajectoryExample:
    condition: TamperCondition
    samples: tuple[dict, ...]
    edits: tuple[dict, ...]

    def prompt(self) -> list[int]:
        tokens = condition_prefix(self.condition)
        tokens.append(BASE_BEGIN)
        for item in self.samples:
            tokens.extend(sample_tokens(item["idx"], item["t_ms"], item["value"], self.condition))
        tokens.append(BASE_END)
        tokens.append(OUT_BEGIN)
        return tokens

    def target(self) -> list[int]:
        tokens: list[int] = []
        for item in self.edits:
            tokens.extend(edit_tokens(item["idx"], item["new_value"], self.condition))
        tokens.append(OUT_END)
        return tokens

    def full_tokens(self) -> list[int]:
        return self.prompt() + self.target()

    def training_tensors(self) -> tuple[list[int], list[int]]:
        """Return (input_ids, labels) with loss masked outside the edit output.

        The prompt ends at OUT_BEGIN.  Training uses teacher forcing; labels are
        only supplied for tokens after OUT_BEGIN (including OUT_END).
        """
        prompt = self.prompt()
        full = prompt + self.target()
        inputs = full[:-1]
        labels = [-100] * len(inputs)
        for position in range(len(prompt) - 1, len(inputs)):
            labels[position] = full[position + 1]
        return inputs, labels


    def range_target(self) -> list[int]:
        """Target in the compact range-plus-values format (v3).

        Positive: [EDIT, first_idx, last_idx, values for each idx, OUT_END].
        Negative: [OUT_END].
        The selected indices must be a contiguous, increasing span of samples.
        """
        indices = [int(item["idx"]) for item in self.edits]
        if not indices:
            return [OUT_END]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ConditionError("range output requires contiguous selected indices")
        tokens = [EDIT, indices[0], indices[-1]]
        for item in self.edits:
            tokens.extend(value_tokens(item["new_value"], self.condition.type_id))
        tokens.append(OUT_END)
        return tokens

    def range_training_tensors(self) -> tuple[list[int], list[int]]:
        prompt = self.prompt()
        full = prompt + self.range_target()
        inputs = full[:-1]
        labels = [-100] * len(inputs)
        for position in range(len(prompt) - 1, len(inputs)):
            labels[position] = full[position + 1]
        return inputs, labels


    def full_new_values(self) -> list[dict]:
        """Return one new-value pair for every baseline sample.

        Samples outside the condition window keep their baseline value.  This
        is the target of the full-trajectory ChatGLM2 field format: the model
        emits an entire new target-channel trajectory rather than a sparse
        edit list.
        """
        by_index = {int(item["idx"]): item["new_value"] for item in self.edits}
        return [{"idx": int(sample["idx"]), "new_value": by_index.get(int(sample["idx"]), sample["value"])}
                for sample in self.samples]

    def full_target(self) -> list[int]:
        """Full new target-channel trajectory token sequence.

        Each group is [SAMPLE, index, sign, magnitude bytes...]; OUT_END closes
        the trajectory.  The sample count is the one presented in the prompt.
        """
        tokens: list[int] = []
        for item in self.full_new_values():
            tokens.extend([SAMPLE, item["idx"],
                           *value_tokens(item["new_value"], self.condition.type_id)])
        tokens.append(OUT_END)
        return tokens

    def full_training_tensors(self) -> tuple[list[int], list[int]]:
        prompt = self.prompt()
        full = prompt + self.full_target()
        inputs = full[:-1]
        labels = [-100] * len(inputs)
        for position in range(len(prompt) - 1, len(inputs)):
            labels[position] = full[position + 1]
        return inputs, labels


    def full_marked_target(self) -> list[int]:
        """Full target trajectory with an explicit SAMPLE/EDIT header per sample."""
        changed = {int(item["idx"]) for item in self.edits}
        tokens: list[int] = []
        for item in self.full_new_values():
            tokens.extend([EDIT if int(item["idx"]) in changed else SAMPLE, item["idx"],
                           *value_tokens(item["new_value"], self.condition.type_id)])
        tokens.append(OUT_END)
        return tokens

    def full_marked_training_tensors(self) -> tuple[list[int], list[int]]:
        prompt = self.prompt()
        full = prompt + self.full_marked_target()
        inputs = full[:-1]
        labels = [-100] * len(inputs)
        for position in range(len(prompt) - 1, len(inputs)):
            labels[position] = full[position + 1]
        return inputs, labels


def parse_edit_tokens(tokens: Sequence[int], condition: TamperCondition) -> list[dict]:
    """Decode tokens generated after OUT_BEGIN.

    Strict: the sequence must consist of complete EDIT groups terminated by
    OUT_END, with no extra tokens.  A malformed sequence is rejected rather
    than normalized or repaired.
    """
    i = 0
    edits: list[dict] = []
    seen: set[int] = set()
    width = value_width(condition.type_id) + 1
    while i < len(tokens):
        token = tokens[i]
        if token == OUT_END:
            if i != len(tokens) - 1:
                raise ConditionError("tokens after OUT_END")
            return edits
        if token != EDIT or i + 2 + width > len(tokens):
            raise ConditionError("expected EDIT group or OUT_END")
        index = tokens[i + 1]
        if not 0 <= index <= 255:
            raise ConditionError("edit index must fit in a byte")
        if index in seen:
            raise ConditionError("duplicate edit index")
        seen.add(index)
        try:
            value = decode_value(tokens[i + 2:i + 2 + width], condition.type_id)
        except ConditionError:
            raise
        edits.append({"idx": int(index), "new_value": value})
        i += 2 + width
    raise ConditionError("edit sequence is not terminated by OUT_END")


def parse_range_edit_tokens(tokens: Sequence[int], condition: TamperCondition) -> list[dict]:
    """Decode one contiguous range plus per-sample new values.

    Strict grammar: either [OUT_END] or [EDIT, start, end, value... , OUT_END]
    with exactly (end-start+1) complete values.  No repair is applied.
    """
    if len(tokens) == 1 and tokens[0] == OUT_END:
        return []
    if not tokens or tokens[0] != EDIT or len(tokens) < 5:
        raise ConditionError("expected range EDIT group or OUT_END")
    start, end = tokens[1], tokens[2]
    if not (0 <= start <= 255 and 0 <= end <= 255 and end >= start):
        raise ConditionError("invalid range bounds")
    width = value_width(condition.type_id) + 1
    count = end - start + 1
    expected_length = 3 + count * width + 1
    if len(tokens) != expected_length:
        raise ConditionError("range value count does not match bounds")
    if tokens[-1] != OUT_END:
        raise ConditionError("range sequence must end with OUT_END")
    position = 3
    edits = []
    for index in range(start, end + 1):
        value = decode_value(tokens[position:position + width], condition.type_id)
        position += width
        edits.append({"idx": index, "new_value": value})
    return edits


def parse_full_trajectory_tokens(tokens: Sequence[int], condition: TamperCondition,
                                sample_count: int) -> list[dict]:
    """Parse a complete new target-channel trajectory.

    Strict: exactly sample_count groups, in index order 0..sample_count-1, each
    [SAMPLE, index, value tokens], then OUT_END, with no trailing tokens.
    """
    width = value_width(condition.type_id) + 1
    expected = []
    position = 0
    for index in range(sample_count):
        if position + 2 + width > len(tokens):
            raise ConditionError("truncated full trajectory")
        if tokens[position] != SAMPLE or tokens[position + 1] != index:
            raise ConditionError("bad trajectory sample header")
        value = decode_value(tokens[position + 2:position + 2 + width], condition.type_id)
        expected.append({"idx": index, "new_value": value})
        position += 2 + width
    if position >= len(tokens) or tokens[position] != OUT_END or position != len(tokens) - 1:
        raise ConditionError("full trajectory must end with OUT_END")
    return expected


def parse_full_marked_tokens(tokens: Sequence[int], condition: TamperCondition,
                              sample_count: int) -> list[dict]:
    """Parse a full trajectory with SAMPLE/EDIT group headers."""
    width = value_width(condition.type_id) + 1
    parsed = []
    position = 0
    for index in range(sample_count):
        if position + 2 + width > len(tokens):
            raise ConditionError("truncated marked trajectory")
        header = tokens[position]
        if header not in (SAMPLE, EDIT) or tokens[position + 1] != index:
            raise ConditionError("bad marked-trajectory sample header")
        value = decode_value(tokens[position + 2:position + 2 + width], condition.type_id)
        parsed.append({"idx": index, "changed": header == EDIT, "new_value": value})
        position += 2 + width
    if position >= len(tokens) or tokens[position] != OUT_END or position != len(tokens) - 1:
        raise ConditionError("marked trajectory must end with OUT_END")
    return parsed


def normalize_value(value: float, type_id: int) -> float | int:
    """Return the exact value represented by the v1 value tokens."""
    return decode_value(value_tokens(value, type_id), type_id)


def expected_edits(samples: Iterable[Mapping], condition: Mapping | TamperCondition) -> list[dict]:
    """Offline labels for a sample set and condition.

    This is a dataset-label helper only.  It must not be used to fill in
    missing model output at inference.
    """
    condition = validate_condition(condition)
    result = []
    for item in samples:
        time_ms = int(item["t_ms"])
        if condition.start_ms <= time_ms < condition.end_ms:
            index = int(item["idx"])
            if condition.op == "set":
                new_value = condition.value
            else:
                new_value = normalize_value(float(item["value"]) + float(condition.value),
                                             condition.type_id)
            value_tokens(new_value, condition.type_id)  # representation check
            result.append({"idx": index, "new_value": new_value})
    return result
