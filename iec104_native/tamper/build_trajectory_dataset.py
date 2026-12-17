"""Build the paired normal/tamper target-channel trajectory dataset (v1).

Data construction reads normal source events and synthesizes supervision with
an offline labeler.  The conditional model itself never receives this labeler
at inference.  Every generated condition is validated; a failed example is
discarded, not silently repaired.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

from .normal_source import CHUNK_SIZE, ChannelChunk, chunks_for_split, summarize
from .schema import (ANALOG_TYPES, INT_TYPES, TamperCondition, expected_edits,
                     normalize_value, validate_condition)

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "datasets/tamper_iec104_v1"
NORMAL_DATA = ROOT / "iec104_native/output/sandi2/sandi2.data.gz"
MIN_CHUNK_LENGTH = 4

SPLITS = {
    "train": {"group": 0, "per_type": 1500, "positive_rate": 0.75, "seed": 20261217},
    "validation": {"group": 1, "per_type": 100, "positive_rate": 0.75, "seed": 20261218},
    "test": {"group": 2, "per_type": 150, "positive_rate": 0.75, "seed": 20261219},
}
MAX_TOKENS = 512


def _round_float(value: float) -> float:
    return round(float(value), 3)


def _sample_set_value(rng: random.Random, type_id: int) -> int | float:
    if type_id in INT_TYPES:
        if rng.random() < 0.55:
            return rng.randint(0, 16000)
        return rng.randint(-30000, 30000)
    # Mostly in the source data range; a smaller share uses larger jumps.
    if rng.random() < 0.7:
        value = rng.uniform(-6500.0, 3000.0)
    else:
        value = rng.uniform(-16000.0, 16000.0)
    decimals = rng.choice([0, 1, 1, 1, 2, 3])
    return _round_float(round(value, decimals))


def _sample_add_value(rng: random.Random, type_id: int, selected_values: Sequence[float | int]) -> int | float | None:
    sign = -1 if rng.random() > 0.6 else 1
    if type_id in INT_TYPES:
        magnitude = rng.choice([1, 5, 10, 50, 100, 500, 1000, 2000, 5000, 8000])
        magnitude = max(1, round(magnitude * rng.uniform(0.5, 1.5)))
        delta = sign * int(magnitude)
    else:
        magnitude = rng.uniform(0.5, 5000.0)
        decimals = rng.choice([0, 1, 1, 2])
        delta = sign * _round_float(round(magnitude, decimals))
    if delta == 0:
        return None
    # All selected values must remain inside the v1 representation.  Check via
    # the same validation used to build tokens.
    try:
        for value in selected_values:
            normalize_value(float(value) + float(delta), type_id)
    except Exception:
        return None
    return delta


def _times(chunk: ChannelChunk) -> list[int]:
    return sorted({int(item[0]) for item in chunk.samples})


def _sample_positive_window(chunk: ChannelChunk, rng: random.Random) -> tuple[int, int] | None:
    times = _times(chunk)
    if len(times) < 2:
        return None
    duration = int(chunk.flow_duration_ms)
    for _ in range(24):
        i = rng.randrange(len(times))
        j = rng.randrange(i, len(times))
        first, last = times[i], times[j]
        if j + 1 < len(times):
            next_time = times[j + 1]
            if last + 1 > next_time:
                continue
            end_lo, end_hi = last + 1, next_time
        else:
            if last + 1 > duration:
                continue
            end_lo = last + 1
            end_hi = min(duration, last + 1 + rng.randint(1, 500))
        if i == 0:
            start_lo = max(0, first - rng.randint(0, 500))
            start_hi = first
        else:
            start_lo = times[i - 1] + 1
            start_hi = first
            if start_lo > start_hi:
                continue
        # start in [start_lo,start_hi], end in [end_lo,end_hi]
        start = rng.randint(start_lo, start_hi)
        end = rng.randint(end_lo, end_hi)
        if not (0 <= start < end <= max(duration, end)):
            continue
        if end > duration and duration > 0:
            continue
        if any(start <= int(t) < end for t, _ in chunk.samples):
            return start, end
    return None


def _sample_negative_window(chunk: ChannelChunk, rng: random.Random) -> tuple[int, int] | None:
    times = _times(chunk)
    duration = int(chunk.flow_duration_ms)
    candidates: list[tuple[int, int]] = []
    # Entirely before the local chunk.
    first = times[0]
    if first >= 1:
        candidates.append((0, first))
    # Entirely after the local chunk.
    last = times[-1]
    if duration >= last + 2:
        candidates.append((max(last + 1, 1), duration))
    # Between two consecutive local sample times.
    for left, right in zip(times, times[1:]):
        if right - left >= 2:
            candidates.append((left + 1, right))
    if not candidates:
        return None
    lo, hi = rng.choice(candidates)
    # choose an integer sub-window [start,end) with lo <= start < end <= hi
    if hi - lo < 1:
        return None
    start = rng.randint(lo, hi - 1)
    end = rng.randint(start + 1, hi)
    if start <= 0:
        # A condition start at zero is allowed; negative only if end <= first.
        pass
    if any(start <= int(t) < end for t, _ in chunk.samples):
        return None
    return start, end


def _condition_payload(chunk: ChannelChunk, rng: random.Random, start: int, end: int,
                       op: str, value: int | float) -> dict:
    return {"type": "tamper", "op": op, "ca": int(chunk.ca), "type_id": int(chunk.type_id),
            "ioa": int(chunk.ioa), "start_ms": int(start), "end_ms": int(end), "value": value}


def _make_example(chunk: ChannelChunk, rng: random.Random, positive: bool, op: str,
                  example_id: str, split: str) -> dict | None:
    for _ in range(8):
        window = (_sample_positive_window(chunk, rng) if positive
                  else _sample_negative_window(chunk, rng))
        if window is None:
            return None
        start, end = window
        samples = [{"idx": i, "t_ms": int(t), "value": normalize_value(v, chunk.type_id)}
                   for i, (t, v) in enumerate(chunk.samples)]
        selected = [s["value"] for s in samples if start <= s["t_ms"] < end]
        if positive and not selected:
            continue
        if not positive and selected:
            continue
        if op == "set":
            value = _sample_set_value(rng, chunk.type_id)
        else:
            delta = _sample_add_value(rng, chunk.type_id, selected)
            if delta is None:
                continue
            value = delta
        if positive and op == "add" and value == 0:
            continue
        raw_condition = _condition_payload(chunk, rng, start, end, op, value)
        try:
            condition = validate_condition(raw_condition)
            edits = expected_edits(samples, condition)
        except Exception:
            continue
        if positive and not edits:
            continue
        if not positive and edits:
            continue
        # Avoid storing no-op edits in positive examples where every selected
        # value equals the target.  They are not useful attack supervision.
        if positive:
            if all(float(item["new_value"]) == float(next(s["value"] for s in samples if s["idx"] == item["idx"]))
                   for item in edits):
                continue
        return {
            "id": example_id, "split": split, "source_group": int(chunk.source_group),
            "flow_id": chunk.flow_id, "station": int(chunk.station),
            "target": {"ca": int(chunk.ca), "type_id": int(chunk.type_id), "ioa": int(chunk.ioa)},
            "condition": raw_condition,
            "baseline": samples,
            "edits": edits,
            "positive": bool(positive),
        }
    return None


def _sample_chunks(chunks: Sequence[ChannelChunk], per_type: int, positive_rate: float,
                   rng: random.Random, split: str, start_id: int = 0) -> list[dict]:
    by_type = {type_id: [c for c in chunks if c.type_id == type_id] for type_id in ANALOG_TYPES}
    for type_id, items in by_type.items():
        if not items:
            raise RuntimeError(f"no chunks for type {type_id} in split {split}")
    n_positive = int(round(per_type * positive_rate))
    n_negative = per_type - n_positive
    examples = []
    example_id = start_id
    for type_id in ANALOG_TYPES:
        items = by_type[type_id]
        # Split operations approximately evenly among positive examples.
        plans = []
        for i in range(n_positive):
            plans.append((True, "set" if i % 2 == 0 else "add"))
        for i in range(n_negative):
            plans.append((False, "set" if i % 2 == 0 else "add"))
        rng.shuffle(plans)
        for positive, op in plans:
            for _ in range(200):
                chunk = rng.choice(items)
                example = _make_example(chunk, rng, positive, op, f"tamper_{split}_{example_id:06d}", split)
                if example is not None:
                    examples.append(example)
                    example_id += 1
                    break
            else:
                raise RuntimeError(f"could not sample example for split={split} type={type_id} positive={positive}")
    rng.shuffle(examples)
    return examples


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(examples: Sequence[dict]) -> dict:
    by_type = Counter(e["target"]["type_id"] for e in examples)
    by_op = Counter(e["condition"]["op"] for e in examples)
    positives = sum(1 for e in examples if e["positive"])
    lengths = [len(e["baseline"]) for e in examples]
    token_lengths = [int(e.pop("_token_length")) for e in examples]
    windows = [e["condition"]["end_ms"] - e["condition"]["start_ms"] for e in examples]
    edit_counts = [len(e["edits"]) for e in examples]
    return {
        "examples": len(examples), "positive": positives, "negative": len(examples) - positives,
        "by_type": dict(sorted(by_type.items())), "by_op": dict(sorted(by_op.items())),
        "sample_count": {"min": min(lengths) if lengths else 0,
                         "median": sorted(lengths)[len(lengths)//2] if lengths else 0,
                         "max": max(lengths) if lengths else 0},
        "token_length": {"min": min(token_lengths) if token_lengths else 0,
                         "median": sorted(token_lengths)[len(token_lengths)//2] if token_lengths else 0,
                         "max": max(token_lengths) if token_lengths else 0},
        "window_ms": {"min": min(windows) if windows else 0,
                      "median": sorted(windows)[len(windows)//2] if windows else 0,
                      "max": max(windows) if windows else 0},
        "edit_count": {"min": min(edit_counts) if edit_counts else 0,
                       "median": sorted(edit_counts)[len(edit_counts)//2] if edit_counts else 0,
                       "max": max(edit_counts) if edit_counts else 0},
    }


def _write_jsonl(path: Path, rows: Iterable[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build(out_root: Path = DATA_ROOT, runtime_summary: bool = True) -> dict:
    out_root = Path(out_root)
    traj_dir = out_root / "trajectory"
    token_dir = traj_dir / "tokenized"
    cond_dir = out_root / "conditions"
    traj_dir.mkdir(parents=True, exist_ok=True)
    token_dir.mkdir(parents=True, exist_ok=True)
    cond_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": "tamper_iec104_v1",
        "created": "2026-12-17",
        "source_normal": str(NORMAL_DATA),
        "source_normal_sha256": _hash_file(NORMAL_DATA),
        "chunk_size": CHUNK_SIZE,
        "min_chunk_length": MIN_CHUNK_LENGTH,
        "splits": SPLITS,
        "splits_note": "normal group 0/1/2 are train/validation/test; no flow crosses splits",
        "time_origin": "first IEC-104 I frame in the flow",
        "splits_stats": {},
    }
    all_conditions = {}
    for split, spec in SPLITS.items():
        chunks = [c for c in chunks_for_split(spec["group"]) if len(c.samples) >= MIN_CHUNK_LENGTH
                  and (c.samples[-1][0] - c.samples[0][0]) > 0]
        if runtime_summary:
            print(f"[{split}] chunks={len(chunks)} all={summarize(chunks_for_split(spec['group']))['chunks']}",
                  flush=True)
        examples = _sample_chunks(chunks, spec["per_type"], spec["positive_rate"],
                                  random.Random(spec["seed"]), split)
        # Attach tokens and write both readable and training forms.
        semantic_rows = []
        token_rows = []
        condition_rows = []
        seen_conditions = set()
        for example in examples:
            condition = validate_condition(example["condition"])
            samples = example["baseline"]
            edits = example["edits"]
            from .schema import TrajectoryExample
            traj = TrajectoryExample(condition=condition, samples=tuple(samples), edits=tuple(edits))
            inputs, labels = traj.training_tensors()
            if len(inputs) > MAX_TOKENS:
                raise RuntimeError(f"token length {len(inputs)} exceeds {MAX_TOKENS}")
            token_meta = {"input_ids": inputs, "labels": labels, "prompt_len": len(traj.prompt())}
            semantic_rows.append({**example, "_token_length": len(inputs)})
            token_rows.append({"id": example["id"], **token_meta})
            key = json.dumps(example["condition"], sort_keys=True, ensure_ascii=False)
            if key not in seen_conditions:
                seen_conditions.add(key)
                condition_rows.append(example["condition"])
        _write_jsonl(traj_dir / f"{split}.jsonl", semantic_rows)
        _write_jsonl(token_dir / f"{split}.jsonl", token_rows)
        _write_jsonl(cond_dir / f"{split}.jsonl", condition_rows)
        stats = _stats(semantic_rows)
        stats["chunks_available"] = len(chunks)
        all_conditions[split] = condition_rows
        manifest["splits_stats"][split] = stats
        if runtime_summary:
            print(f"[{split}] examples={stats['examples']} pos={stats['positive']} max_tokens={stats['token_length']['max']}",
                  flush=True)
    manifest["condition_counts"] = {k: len(v) for k, v in all_conditions.items()}
    (traj_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    manifest = build(args.out_root)
    print(json.dumps(manifest["splits_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
