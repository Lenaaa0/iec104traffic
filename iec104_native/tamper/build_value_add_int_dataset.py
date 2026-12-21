"""Add examples in fixed-point integers (scaled by 1000 for float types).

ChatGLM2 still performs the addition; scaling/formatting is representation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/value_add_12"
OUT = ROOT / "datasets/tamper_iec104_v1/value_add_int_12"


def scale_for(type_id: int) -> int:
    return 1000 if type_id in (13, 36) else 1


def prompt(delta, type_id, base_int, scale):
    return ("OP add\n"
            f"BASE_INT {base_int}\n"
            f"DELTA_INT {round(float(delta)*scale)}\n"
            f"SCALE {scale}\nTYPE {type_id}\nRESPONSE")


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "value_add_int_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        items = []
        for line in (SRC / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            type_id = row["type_id"]
            delta = row["delta"]
            scale = scale_for(type_id)
            base_int = round(float(row["base"]) * scale)
            target_int = round(float(row["target"]) * scale)
            items.append({"id": row["id"], "instruction": prompt(delta, type_id, base_int, scale),
                          "output": str(target_int), "target_int": target_int, "scale": scale,
                          "base_int": base_int, "type_id": row["type_id"]})
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(items)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
