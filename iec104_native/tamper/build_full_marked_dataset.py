"""Build marked full-trajectory data (SAMPLE/EDIT header per sample)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import TrajectoryExample, validate_condition, value_width

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "datasets/tamper_iec104_v1/trajectory_full_marked"


def label_weights(example: TrajectoryExample, header_weight: float, value_weight: float) -> list[float]:
    prompt_len = len(example.prompt())
    changed = {int(item["idx"]) for item in example.edits}
    width = value_width(example.condition.type_id) + 1
    weights = [0.0] * (prompt_len - 1)
    for sample in example.samples:
        idx = int(sample["idx"])
        is_changed = idx in changed
        weights.extend([header_weight if is_changed else 1.0, 1.0])
        weights.extend([value_weight if is_changed else 1.0] * width)
    weights.append(1.0)
    return weights


def build(out: Path = OUT, header_weight: float = 5.0, value_weight: float = 5.0) -> dict:
    out = Path(out)
    (out / "tokenized").mkdir(parents=True, exist_ok=True)
    manifest = {"version": "tamper_full_marked_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        token_rows = []
        for row in rows:
            condition = validate_condition(row["condition"])
            example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
            inputs, labels = example.full_marked_training_tensors()
            weights = label_weights(example, header_weight, value_weight)
            if len(weights) != len(labels):
                raise ValueError("weight length mismatch")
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
    parser.add_argument("--header-weight", type=float, default=5.0)
    parser.add_argument("--value-weight", type=float, default=5.0)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.header_weight, args.value_weight), ensure_ascii=False, indent=2))
