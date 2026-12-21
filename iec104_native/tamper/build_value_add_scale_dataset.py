"""Add-only training data from the scaled trajectory corpus (more arithmetic examples)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/trajectory_range_scale/train.jsonl"
OUT = ROOT / "datasets/tamper_iec104_v1/value_add_scale"


def prompt_text(condition, base_value):
    return ("OP add\n"
            f"BASE {json.dumps(base_value, ensure_ascii=False)}\n"
            f"DELTA {json.dumps(condition['value'], ensure_ascii=False)}\n"
            f"TYPE {condition['type_id']}\nRESPONSE")


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    count = 0
    with (out / "train.jsonl").open("w", encoding="utf-8") as stream:
        for line in SRC.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            condition = row["condition"]
            if condition["op"] != "add":
                continue
            for i, sample in enumerate(row["baseline"]):
                if not (condition["start_ms"] <= sample["t_ms"] < condition["end_ms"]):
                    continue
                if condition["type_id"] in (9, 34):
                    target = int(sample["value"] + condition["value"])
                else:
                    target = round(float(sample["value"] + condition["value"]), 3)
                item = {"id": f"{row['id']}__a{i}", "instruction": prompt_text(condition, sample["value"]),
                        "output": json.dumps(target, ensure_ascii=False), "target": target,
                        "base": sample["value"], "delta": condition["value"], "type_id": condition["type_id"]}
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
    print(json.dumps({"split": "train", "examples": count}))
    return {"train": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
