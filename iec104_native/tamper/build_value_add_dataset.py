"""Add-only ChatGLM2 arithmetic field dataset with a clean DELTA prompt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/value_add_12"


def prompt_text(condition, base_value):
    return ("OP add\n"
            f"BASE {json.dumps(base_value, ensure_ascii=False)}\n"
            f"DELTA {json.dumps(condition['value'], ensure_ascii=False)}\n"
            f"TYPE {condition['type_id']}\nRESPONSE")


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "value_add_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        items = []
        for row in rows:
            condition = row["condition"]
            if condition["op"] != "add":
                continue
            for i, sample in enumerate(row["baseline"]):
                if not (condition["start_ms"] <= sample["t_ms"] < condition["end_ms"]):
                    continue
                target = row["expected_values"][i]
                items.append({"id": f"{row['id']}__a{i}", "instruction": prompt_text(condition, sample["value"]),
                              "output": json.dumps(target, ensure_ascii=False), "target": target,
                              "base": sample["value"], "delta": condition["value"], "type_id": condition["type_id"]})
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(items)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
