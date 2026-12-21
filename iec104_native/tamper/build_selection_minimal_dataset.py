"""Minimal ChatGLM2 time-window selection: only condition + the queried sample.

No trajectory is shown; the model compares t with start/end and emits 0/1.
This is still ChatGLM2 generation, not a head/pointer/rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/selection_minimal_12"


def prompt_text(condition, sample):
    return ("CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")) + "\n"
            f"SAMPLE idx={sample['idx']} t_ms={int(sample['t_ms'])} "
            f"t_minus_start={int(sample['t_ms'])-condition['start_ms']} "
            f"end_minus_t={condition['end_ms']-int(sample['t_ms'])}\nRESPONSE")


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "selection_minimal_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        items = []
        for row in rows:
            for sample in row["baseline"]:
                label = 1 if row["condition"]["start_ms"] <= sample["t_ms"] < row["condition"]["end_ms"] else 0
                items.append({"id": f"{row['id']}__q{sample['idx']}", "instruction": prompt_text(row["condition"], sample),
                              "output": str(label), "label": label, "query": int(sample["idx"])})
        if split == "train":
            positives = [x for x in items if x["label"] == 1]
            negatives = [x for x in items if x["label"] == 0]
            # balance to exactly 50/50 (all positives + random negatives)
            import random
            rng = random.Random(20261254)
            negatives = rng.sample(negatives, min(len(negatives), len(positives)))
            items = positives + negatives
            rng.shuffle(items)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(items)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
