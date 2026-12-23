"""Value-focused fine-tune from v5: all set/add + 10% target/time retention."""
from __future__ import annotations

import argparse, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/field_multitask_twostage_v5/train.jsonl"
OUT = ROOT / "datasets/tamper_iec104_v1/field_multitask_value_finetune_v6"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--retain", type=float, default=0.10)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261271)
    rows = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r["task"] in ("set", "add"):
            rows.append(r)
        elif r["task"] in ("target", "time") and rng.random() < a.retain:
            rows.append(r)
    rng.shuffle(rows)
    with (a.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    from collections import Counter
    print(json.dumps({"total": len(rows), "tasks": dict(Counter(r["task"] for r in rows))}))


if __name__ == "__main__":
    main()
