"""Convert the v1 trajectory dataset to the v3 range+values output format.

The semantic conditions and baselines do not change.  Only the output token
sequence changes: one contiguous [start,end] edit span followed by the new
value of every sample in that span, rather than one index per sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import TrajectoryExample, validate_condition

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "datasets/tamper_iec104_v1/trajectory_range"
SPLITS = ("train", "validation", "test")


def build(out: Path = OUT) -> dict:
    out = Path(out)
    (out / "tokenized").mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in SPLITS:
        rows = []
        for line in (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        token_rows = []
        for row in rows:
            condition = validate_condition(row["condition"])
            example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
            inputs, labels = example.range_training_tensors()
            token_rows.append({"id": row["id"], "input_ids": inputs, "labels": labels,
                               "prompt_len": len(example.prompt())})
        # Semantic copy keeps evaluation scripts usable with this directory.
        (out / f"{split}.jsonl").write_text(
            (DATA / f"{split}.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        with (out / "tokenized" / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in token_rows:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        stats[split] = {"examples": len(rows), "token_max": max(len(x["input_ids"]) for x in token_rows)}
    manifest = {
        "version": "tamper_range_v1", "source": str(DATA), "splits": stats,
        "output_format": "range",
        "format": "OUT_END | EDIT start end value(start..end) OUT_END",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.out), ensure_ascii=False, indent=2))
