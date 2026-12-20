"""Build full-target-trajectory labels for the pure ChatGLM2 field model.

The model is asked to emit every sample of the target channel after applying
the condition.  It therefore has one aligned value prediction per presented
sample; there is no free-form start/end index list.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import TrajectoryExample, validate_condition, value_width

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "datasets/tamper_iec104_v1/trajectory_full"
SPLITS = ("train", "validation", "test")


def label_weights(example: TrajectoryExample, changed_weight: float) -> list[float]:
    """Per-label importance: emphasize value tokens of changed samples.

    The prompt positions have no labels; the returned list is aligned to the
    training label tensor.  This is training-only loss weighting.
    """
    prompt_len = len(example.prompt())
    changed = {int(item["idx"]) for item in example.edits}
    weights = [0.0] * (prompt_len - 1)
    width = value_width(example.condition.type_id) + 1
    for sample in example.samples:
        idx = int(sample["idx"])
        weights.extend([1.0, 1.0])
        weights.extend([changed_weight if idx in changed else 1.0] * width)
    weights.append(1.0)  # OUT_END
    return weights


def build(out: Path = OUT, changed_weight: float = 10.0) -> dict:
    out = Path(out)
    (out / "tokenized").mkdir(parents=True, exist_ok=True)
    manifest = {"version": "tamper_full_trajectory_v1", "splits": {}}
    for split in SPLITS:
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        token_rows = []
        for row in rows:
            condition = validate_condition(row["condition"])
            example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
            inputs, labels = example.full_training_tensors()
            weights = label_weights(example, changed_weight)
            if len(weights) != len(labels):
                raise ValueError("label weight length mismatch")
            token_rows.append({"id": row["id"], "input_ids": inputs, "labels": labels,
                               "label_weights": weights, "prompt_len": len(example.prompt())})
        (out / f"{split}.jsonl").write_text((SRC / f"{split}.jsonl").read_text())
        with (out / "tokenized" / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in token_rows:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(rows),
                                     "token_max": max(len(x["input_ids"]) for x in token_rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.out), ensure_ascii=False, indent=2))
