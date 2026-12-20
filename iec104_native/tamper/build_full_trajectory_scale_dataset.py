"""Full-trajectory labels for the expanded 22000-example training set."""
from __future__ import annotations

from pathlib import Path
import json

from .build_full_trajectory_dataset import label_weights
from .schema import TrajectoryExample, validate_condition

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/trajectory_range_scale/train.jsonl"
OUT = ROOT / "datasets/tamper_iec104_v1/trajectory_full_scale"
OFFICIAL_FULL = ROOT / "datasets/tamper_iec104_v1/trajectory_full"


def build(out: Path = OUT, changed_weight: float = 10.0):
    out = Path(out)
    (out / "tokenized").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(SRC).read_text().splitlines() if line.strip()]
    with (out / "train.jsonl").open("w", encoding="utf-8") as sem, \
            (out / "tokenized" / "train.jsonl").open("w", encoding="utf-8") as tok:
        for row in rows:
            condition = validate_condition(row["condition"])
            example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
            inputs, labels = example.full_training_tensors()
            weights = label_weights(example, changed_weight)
            sem.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            tok.write(json.dumps({"id": row["id"], "input_ids": inputs, "labels": labels,
                                  "label_weights": weights, "prompt_len": len(example.prompt())},
                                 ensure_ascii=False, separators=(",", ":")) + "\n")
    for split in ("validation", "test"):
        (out / f"{split}.jsonl").write_text((OFFICIAL_FULL / f"{split}.jsonl").read_text())
        (out / "tokenized" / f"{split}.jsonl").write_text(
            (OFFICIAL_FULL / "tokenized" / f"{split}.jsonl").read_text())
    print({"train": len(rows)})


if __name__ == "__main__":
    build()
