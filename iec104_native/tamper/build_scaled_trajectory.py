"""Build extra training pairs for the condition-trajectory model.

Uses only the normal training group (group 0), generates 4x more examples with
a 50/50 positive/negative balance, and emits the range+values token format.
The official test/validation splits are untouched.  The extra conditions are
not added to the instruction model training corpus; the condition parser is
already tested on held-out condition values.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from .build_trajectory_dataset import _sample_chunks
from .normal_source import chunks_for_split
from .schema import TrajectoryExample, validate_condition

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "datasets/tamper_iec104_v1"
OUT = OFFICIAL / "trajectory_range_scale"


def _tokenized_range(rows):
    out = []
    for row in rows:
        condition = validate_condition(row["condition"])
        example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
        inputs, labels = example.range_training_tensors()
        out.append({"id": row["id"], "input_ids": inputs, "labels": labels,
                    "prompt_len": len(example.prompt())})
    return out


def build(out: Path = OUT) -> dict:
    out = Path(out)
    (out / "tokenized").mkdir(parents=True, exist_ok=True)
    chunks = [c for c in chunks_for_split(0)
              if len(c.samples) >= 4 and (c.samples[-1][0] - c.samples[0][0]) > 0]
    extra = _sample_chunks(chunks, per_type=4000, positive_rate=0.5,
                           rng=random.Random(20261225), split="extra")
    print({"extra": len(extra)}, flush=True)
    official_rows = [json.loads(line) for line in
                     (OFFICIAL / "trajectory" / "train.jsonl").read_text().splitlines() if line.strip()]
    all_rows = official_rows + extra
    # Write combined readable rows and the range token tensors.
    with (out / "train.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tokens = _tokenized_range(all_rows)
    with (out / "tokenized" / "train.jsonl").open("w", encoding="utf-8") as stream:
        for row in tokens:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    # Validation and test copies stay official (no extra data).
    for split in ("validation", "test"):
        (out / f"{split}.jsonl").write_text(
            (OFFICIAL / "trajectory" / f"{split}.jsonl").read_text(), encoding="utf-8")
        (out / "tokenized" / f"{split}.jsonl").write_text(
            (OFFICIAL / "trajectory_range" / "tokenized" / f"{split}.jsonl").read_text(),
            encoding="utf-8")
    manifest = {
        "version": "tamper_range_scale_v1", "extra_examples": len(extra),
        "official_train_examples": len(official_rows), "positive_rate_extra": 0.5,
        "per_type_extra": 4000, "seed": 20261225,
        "note": "training group 0 only; validation/test are official held-out groups 1/2",
        "train_sha256": hashlib.sha256((out / "tokenized" / "train.jsonl").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
