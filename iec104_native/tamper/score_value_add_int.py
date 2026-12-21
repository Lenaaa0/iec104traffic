"""Evaluate ChatGLM2 integer-scaled addition."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/value_add_int_12/test.jsonl"


def parse_int(raw: str):
    match = re.search(r"[-+]?\d+", raw.strip().replace(",", ""))
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/value_add_int_v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    rows = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit: rows = rows[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    details = []
    for i, row in enumerate(rows, 1):
        raw = backend.generate(row["instruction"])
        value = parse_int(raw)
        exact = value is not None and value == int(row["target_int"])
        details.append({"id": row["id"], "target_int": row["target_int"], "raw": raw, "value": value, "exact": exact})
        if i % 100 == 0:
            print(f"{i}/{len(rows)} exact={sum(d['exact'] for d in details)/len(details):.4f}", flush=True)
    result = {"n": len(details), "exact": sum(d["exact"] for d in details) / len(details)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as f:
            for d in details: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
