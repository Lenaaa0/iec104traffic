"""Combine all-channel target/time selection + set + add into one shared training file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/tamper_iec104_v1/field_multitask_all_v1"
SRC = ROOT / "datasets/tamper_iec104_v1"


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=OUT); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selection = load(SRC / "all_channel_selection_balanced_v1/train.jsonl")
    set_rows = [r for r in load(SRC / "value_minimal_12/train.jsonl") if r.get("op") == "set"]
    add_rows = load(SRC / "value_add_scale/train.jsonl")
    # upsample selection to keep target/time task visible in a value-heavy mix
    selection2 = selection * 3
    rows = []
    for r in selection2:
        rows.append({"id": r["id"], "task": "select_all", "instruction": r["instruction"], "output": r["output"]})
    for r in set_rows:
        rows.append({"id": r["id"], "task": "set", "instruction": r["instruction"], "output": r["output"]})
    for r in add_rows:
        rows.append({"id": r["id"], "task": "add", "instruction": r["instruction"], "output": r["output"]})
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"selection_rows": len(selection), "selection_upsampled": len(selection2),
                      "set": len(set_rows), "add": len(add_rows), "total": len(rows)}))


if __name__ == "__main__":
    main()
