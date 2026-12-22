"""Two-stage all-Channel pipeline data in one shared adapter.

Stage A: sample ca/type/ioa vs condition target -> 1/0 (target channel).
Stage B: target-channel sample raw t_ms vs window -> 1/0 (time).
Stage C: set/add value.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/tamper_iec104_v1/field_multitask_twostage_v1"
SRC = ROOT / "datasets/tamper_iec104_v1"


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=OUT); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = load(SRC / "all_channel_selection_v1/train.jsonl")
    target_rows = []
    for r in all_rows:
        c = r["condition"]
        label = int((r["sample_ca"], r["sample_type"], r["sample_ioa"]) ==
                    (c["ca"], c["type_id"], c["ioa"]))
        target_rows.append({"id": r["id"], "task": "target", "instruction": r["instruction"],
                            "output": str(label), "label": label})
    time_rows = []
    for r in load(SRC / "selection_raw_12/train.jsonl"):
        time_rows.append({"id": r["id"], "task": "time", "instruction": r["instruction"], "output": r["output"]})
    set_rows = [r for r in load(SRC / "value_minimal_12/train.jsonl") if r.get("op") == "set"]
    add_rows = load(SRC / "value_add_scale/train.jsonl")
    rows = []
    for r in target_rows:
        rows.append({"id": r["id"], "task": "target", "instruction": r["instruction"], "output": r["output"]})
    for r in time_rows:
        rows.append({"id": r["id"], "task": "time", "instruction": r["instruction"], "output": r["output"]})
    for r in set_rows:
        rows.append({"id": r["id"], "task": "set", "instruction": r["instruction"], "output": r["output"]})
    for r in add_rows:
        rows.append({"id": r["id"], "task": "add", "instruction": r["instruction"], "output": r["output"]})
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"target_rows": len(target_rows), "target_pos": sum(1 for r in target_rows if r["label"]),
                      "time_rows": len(time_rows), "set": len(set_rows), "add": len(add_rows), "total": len(rows)}))


if __name__ == "__main__":
    main()
