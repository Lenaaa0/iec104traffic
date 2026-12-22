"""Time-heavy task-token shared data: v3.

Target-stage data reduced to 100 conditions; time-stage upsampled 8x so the one
shared adapter concentrates on time while still doing target select + set/add.
"""
from __future__ import annotations

import argparse, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/tamper_iec104_v1/field_multitask_twostage_v3"
SRC = ROOT / "datasets/tamper_iec104_v1"


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--target-conditions", type=int, default=100)
    ap.add_argument("--time-repeat", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    target_all = load(SRC / "all_channel_selection_v1/train.jsonl")
    grouped = defaultdict(list)
    order = []
    for r in target_all:
        cid = r["id"].rsplit("__c", 1)[0]
        if cid not in grouped: order.append(cid)
        grouped[cid].append(r)
    target_rows = []
    for cid in order[:a.target_conditions]:
        target_rows.extend(grouped[cid])
    time_rows = load(SRC / "selection_raw_12/train.jsonl")
    set_rows = [r for r in load(SRC / "value_minimal_12/train.jsonl") if r.get("op") == "set"]
    add_rows = load(SRC / "value_add_scale/train.jsonl")
    rows = []
    for r in target_rows:
        c = r["condition"]
        label = int((r["sample_ca"], r["sample_type"], r["sample_ioa"]) == (c["ca"], c["type_id"], c["ioa"]))
        rows.append({"id": r["id"], "task": "target", "instruction": "TASK target\n" + r["instruction"], "output": str(label)})
    for r in time_rows:
        for _ in range(a.time_repeat):
            rows.append({"id": r["id"], "task": "time", "instruction": "TASK time\n" + r["instruction"], "output": r["output"]})
    for r in set_rows:
        rows.append({"id": r["id"], "task": "set", "instruction": "TASK set\n" + r["instruction"], "output": r["output"]})
    for r in add_rows:
        rows.append({"id": r["id"], "task": "add", "instruction": "TASK add\n" + r["instruction"], "output": r["output"]})
    with (a.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"target_rows": len(target_rows), "time_rows": len(time_rows) * a.time_repeat,
                      "set": len(set_rows), "add": len(add_rows), "total": len(rows)}))


if __name__ == "__main__":
    main()
