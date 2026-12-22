"""Build all-channel target+time selection data.

Candidates are ALL analog occurrences of a normal capture (no target-channel
prefilter). The model receives a condition and one candidate sample with
ca/type/ioa/t_ms, and must output 1 only for the condition's target point and
time window.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COND_SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/all_channel_selection_v1"
NORMAL_TRAIN = [
    ROOT / "reports/quality_audit_2026-12-12/captures/normal-26121.pcap",
    ROOT / "reports/quality_audit_2026-12-12/captures/normal-26122.pcap",
    ROOT / "reports/quality_audit_2026-12-12/captures/normal-26123.pcap",
    ROOT / "reports/quality_audit_2026-12-12/captures/normal-26124.pcap",
    ROOT / "reports/quality_audit_2026-12-12/captures/normal-26125.pcap",
]
NORMAL_VAL = ROOT / "reports/tamper_v1_2026-12-17/live_demo_20261221/normal.pcap"
NORMAL_TEST = ROOT / "reports/tamper_v1_2026-12-17/live_demo_shared_20261222/normal.pcap"


def prompt_text(condition, sample):
    return ("CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")) + "\n"
            f"SAMPLE idx={sample['idx']} ca={sample['ca']} type={sample['type_id']} "
            f"ioa={sample['ioa']} t_ms={sample['t_ms']} value={json.dumps(sample['value'], ensure_ascii=False)}\n"
            "RESPONSE")


def flatten(flow):
    items = []
    for (ca, type_id, ioa), occs in flow.occurrences.items():
        for o in occs:
            items.append({"ca": ca, "type_id": type_id, "ioa": ioa, "t_ms": o.t_ms,
                          "value": o.value, "packet_index": o.packet_index})
    items.sort(key=lambda x: (x["t_ms"], x["packet_index"]))
    for i, item in enumerate(items):
        item["idx"] = i
    return items


def build(out=OUT, n_train=300, n_val=50, n_test=100):
    from iec104_native.tamper.pcap_channel import load_capture
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261264)
    captures = {"train": [load_capture(p) for p in NORMAL_TRAIN],
                "validation": [load_capture(NORMAL_VAL)],
                "test": [load_capture(NORMAL_TEST)]}
    for split, counts in (("train", n_train), ("validation", n_val), ("test", n_test)):
        cond_rows = [json.loads(l) for l in (COND_SRC / f"{split}.jsonl").read_text().splitlines() if l.strip()]
        cond_rows = [r for r in cond_rows if r["condition"]["ca"] == 302]
        rng.shuffle(cond_rows)
        # targets present in at least one capture of this split
        available = set()
        for flow_obj, _, _ in captures[split]:
            available |= {(c, t, i) for (c, t, i) in flow_obj.occurrences}
        cond_rows = [r for r in cond_rows if (r["condition"]["ca"], r["condition"]["type_id"],
                                               r["condition"]["ioa"]) in available]
        selected = cond_rows[:counts]
        items = []
        for ci, row in enumerate(selected):
            condition = row["condition"]
            flow, _, _ = captures[split][ci % len(captures[split])]
            candidates = flatten(flow)
            # all candidates, no target-channel prefilter
            for sample in candidates:
                label = int(sample["ca"] == condition["ca"] and sample["type_id"] == condition["type_id"]
                            and sample["ioa"] == condition["ioa"]
                            and condition["start_ms"] <= sample["t_ms"] < condition["end_ms"])
                items.append({"id": f"{row['id']}__c{sample['idx']}", "instruction": prompt_text(condition, sample),
                              "output": str(label), "label": label, "condition": condition,
                              "sample_ca": sample["ca"], "sample_type": sample["type_id"],
                              "sample_ioa": sample["ioa"], "sample_idx": sample["idx"],
                              "sample_t_ms": sample["t_ms"], "sample_value": sample["value"],
                              "target_ca": condition["ca"], "target_type": condition["type_id"],
                              "target_ioa": condition["ioa"]})
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        (out / f"{split}.json").write_text(json.dumps({"conditions": len(selected), "examples": len(items)},
                                                       ensure_ascii=False, indent=2) + "\n")
        print(split, "conditions", len(selected), "examples", len(items), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-train", type=int, default=300)
    parser.add_argument("--n-val", type=int, default=50)
    parser.add_argument("--n-test", type=int, default=100)
    a = parser.parse_args()
    build(a.out, a.n_train, a.n_val, a.n_test)
