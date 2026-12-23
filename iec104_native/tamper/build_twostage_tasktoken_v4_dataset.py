"""v4 task-token shared data.

Diagnosis on v3: set 10/10, add 8/10 condition exact; time 5 false positives,
0 misses.  v4:
- target stage: same 100 conditions as v3
- time stage: base 8x plus extra 4x on boundary negatives (<=100ms outside)
- set stage: 2x; add stage: 4x
"""
from __future__ import annotations

import argparse, json, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1"
OUT = SRC / "field_multitask_twostage_v4"


def parse_time_row(instruction):
    condition = json.loads(instruction.splitlines()[0][len("CONDITION "):])
    m = re.search(r"SAMPLE idx=(\d+) t_ms=(\d+)", instruction)
    return condition, int(m.group(2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=OUT); args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # target: same 100 conditions as v3
    grouped = defaultdict(list); order = []
    for line in (SRC / "all_channel_selection_v1/train.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line); cid = r["id"].rsplit("__c", 1)[0]
        if cid not in grouped: order.append(cid)
        grouped[cid].append(r)
    target_rows = []
    for cid in order[:100]:
        for r in grouped[cid]:
            c = r["condition"]
            label = int((r["sample_ca"], r["sample_type"], r["sample_ioa"]) == (c["ca"], c["type_id"], c["ioa"]))
            rows = {"id": r["id"], "task": "target", "instruction": "TASK target\n" + r["instruction"], "output": str(label)}
            target_rows.append(rows)
    # time
    time_base = [json.loads(l) for l in (SRC / "selection_raw_12/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard = []
    for r in time_base:
        if r["label"] != 0: continue
        c, t = parse_time_row(r["instruction"])
        if c["start_ms"] - 100 <= t < c["start_ms"] or c["end_ms"] <= t < c["end_ms"] + 100:
            hard.append(r)
    rows = []
    rows += target_rows
    for r in time_base:
        for _ in range(8):
            rows.append({"id": r["id"], "task": "time", "instruction": "TASK time\n" + r["instruction"], "output": r["output"]})
    for r in hard:
        for _ in range(4):
            rows.append({"id": r["id"], "task": "time", "instruction": "TASK time\n" + r["instruction"], "output": r["output"]})
    set_rows = [r for r in (json.loads(l) for l in (SRC / "value_minimal_12/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) if r.get("op") == "set"]
    add_rows = [json.loads(l) for l in (SRC / "value_add_scale/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in set_rows:
        for _ in range(2):
            rows.append({"id": r["id"], "task": "set", "instruction": "TASK set\n" + r["instruction"], "output": r["output"]})
    for r in add_rows:
        for _ in range(4):
            rows.append({"id": r["id"], "task": "add", "instruction": "TASK add\n" + r["instruction"], "output": r["output"]})
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"target": len(target_rows), "time_base": len(time_base) * 8,
                      "time_hard_extra": len(hard) * 4, "set": len(set_rows) * 2,
                      "add": len(add_rows) * 4, "total": len(rows)}))


if __name__ == "__main__":
    main()
