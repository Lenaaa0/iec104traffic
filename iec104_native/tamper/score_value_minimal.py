"""Score pure ChatGLM2 per-sample value generation (set/add)."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/value_minimal_12/test.jsonl"


def parse_number(raw: str):
    text = raw.strip()
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/value_minimal_v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    rows = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    details = []
    for i, row in enumerate(rows, 1):
        raw = backend.generate(row["instruction"])
        value = parse_number(raw)
        exact = value is not None and math.isclose(value, float(row["target"]), rel_tol=0.0, abs_tol=1e-6)
        details.append({"id": row["id"], "op": row["op"], "target": row["target"], "raw": raw,
                        "value": value, "exact": exact})
        if i % 100 == 0:
            print(f"{i}/{len(rows)} exact={sum(d['exact'] for d in details)/len(details):.4f}", flush=True)
    def agg(items):
        return {"n": len(items), "exact": sum(d["exact"] for d in items) / len(items)} if items else {}
    result = {"overall": agg(details), "set": agg([d for d in details if d["op"] == "set"]),
              "add": agg([d for d in details if d["op"] == "add"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for d in details: stream.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
