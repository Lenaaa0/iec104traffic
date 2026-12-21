"""Pure-ChatGLM2 per-sample time-window selection as 0/1 generation.

Each row asks the same ChatGLM2 to answer whether one sample lies in the
condition window.  No timing head, pointer, classifier, or rule is involved:
the model itself emits the 0/1 token, which the pipeline only parses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/selection_binary_12"


def prompt_text(condition, samples, query):
    lines = ["CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")),
             "TRAJECTORY", "idx,t_ms,t_minus_start,end_minus_t,value"]
    for s in samples:
        t = int(s["t_ms"])
        lines.append(f"{s['idx']},{t},{t-condition['start_ms']},{condition['end_ms']-t},"
                     + json.dumps(s["value"], ensure_ascii=False))
    lines.append(f"QUERY {query}")
    lines.append("RESPONSE")
    return "\n".join(lines)


def build(out: Path = OUT, positives_only_boost: int = 2) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "selection_binary_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        count = 0
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                condition = row["condition"]
                for i, sample in enumerate(row["baseline"]):
                    label = 1 if condition["start_ms"] <= sample["t_ms"] < condition["end_ms"] else 0
                    reps = positives_only_boost if (split == "train" and label == 1) else 1
                    for _ in range(reps):
                        item = {"id": f"{row['id']}__q{i}", "instruction": prompt_text(condition, row["baseline"], i),
                                "output": str(label), "label": label, "query": i}
                        stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                        count += 1
        manifest["splits"][split] = {"examples": count}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--boost", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.boost), ensure_ascii=False, indent=2))
