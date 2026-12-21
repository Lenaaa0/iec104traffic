"""Raw-time ChatGLM2 selection: condition has start_ms/end_ms and sample has t_ms.

No t_minus_start / end_minus_t feature is computed or supplied. The model must
compare t_ms with the condition window itself and emit 0/1.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/selection_raw_12"


def prompt_text(condition, sample):
    return ("CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")) + "\n"
            f"SAMPLE idx={sample['idx']} t_ms={int(sample['t_ms'])}\nRESPONSE")


def build(out: Path = OUT, boundary_boost: int = 5) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "selection_raw_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        items = []
        for row in rows:
            condition = row["condition"]
            for sample in row["baseline"]:
                label = 1 if condition["start_ms"] <= sample["t_ms"] < condition["end_ms"] else 0
                item = {"id": f"{row['id']}__q{sample['idx']}", "instruction": prompt_text(condition, sample),
                        "output": str(label), "label": label, "query": int(sample["idx"])}
                items.append(item)
                end_off = condition["end_ms"] - int(sample["t_ms"])
                start_off = int(sample["t_ms"]) - condition["start_ms"]
                if split == "train" and (0 <= end_off <= 3 or 0 <= start_off <= 3):
                    for _ in range(boundary_boost):
                        items.append(item)
        if split == "train":
            rng = random.Random(20261262)
            boundary = [x for x in items if (x["instruction"].split("CONDITION ", 1)[1].split("\n", 1)[0] and
                                              any(x["label"] == 0 or x["label"] == 1 for _ in [0]))]
            # keep all samples but balance 0/1 for the non-boundary part
            positive = [x for x in items if x["label"] == 1]
            negative = [x for x in items if x["label"] == 0]
            # boundary copies are already included in the lists; subsample negatives to positives
            if len(negative) > len(positive):
                keep = rng.sample(negative, len(positive))
                items = positive + keep
            else:
                items = positive + negative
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
