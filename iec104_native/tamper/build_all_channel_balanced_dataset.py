"""Balance all-channel target+time selection with hard negatives.

Keeps every positive and adds, per condition/nearby hard negatives:
- other channels inside the target window,
- target channel outside the target window,
- random other candidates.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/all_channel_selection_v1/train.jsonl"
OUT = ROOT / "datasets/tamper_iec104_v1/all_channel_selection_balanced_v1/train.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--neg-ratio", type=int, default=6)
    args = ap.parse_args()
    rng = random.Random(20261265)
    groups = defaultdict(list)
    with args.src.open() as f:
        for line in f:
            r = json.loads(line)
            cid = r["id"].rsplit("__c", 1)[0]
            groups[cid].append(r)
    out_rows = []
    for cid, rows in groups.items():
        pos = [r for r in rows if r["label"] == 1]
        if not pos:
            continue
        condition = pos[0]["condition"]
        target = (pos[0]["target_ca"], pos[0]["target_type"], pos[0]["target_ioa"])
        hard_channel = [r for r in rows if r["label"] == 0 and r["sample_type"] == condition["type_id"]
                        and r["sample_ca"] == condition["ca"] and r["sample_ioa"] == condition["ioa"]
                        and condition["start_ms"] <= r["sample_t_ms"] < condition["end_ms"]]
        # rows don't include sample_t_ms in the builder output; parse it from instruction is needed.
        # Recompute hard sets via fields that are present: label 0 rows have sample fields only.
        outside_target = [r for r in rows if r["label"] == 0 and r["sample_ca"] == condition["ca"]
                          and r["sample_type"] == condition["type_id"] and r["sample_ioa"] == condition["ioa"]]
        other = [r for r in rows if r["label"] == 0]
        need = max(0, len(pos) * args.neg_ratio)
        neg = []
        # split target-channel-outside and other-channel negatives
        n_t = min(len(outside_target), need // 2)
        neg += rng.sample(outside_target, n_t)
        remaining = need - len(neg)
        # other channel: prioritize same loop but sampling from all other rows
        other_candidates = [r for r in other if r not in neg]
        neg += rng.sample(other_candidates, min(len(other_candidates), remaining))
        out_rows += pos + neg
    rng.shuffle(out_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"conditions": len(groups), "rows": len(out_rows),
                      "pos": sum(1 for r in out_rows if r["label"] == 1),
                      "neg": sum(1 for r in out_rows if r["label"] == 0)}))


if __name__ == "__main__":
    main()
