"""Score value generation with oracle selected indices."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/parameter_field_selected_12/test.jsonl"
OUT = ROOT / "iec104_native/output/tamper_v1/parameter_field_selected_v1"
REPORT = ROOT / "reports/tamper_v1_2026-12-17"


def value_equal(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def parse_values(raw, count):
    try:
        data = json.loads(raw.strip())
    except (ValueError, TypeError) as exc:
        return None, f"invalid JSON: {raw[:120]!r}"
    if not isinstance(data, list) or len(data) != count:
        return None, f"expected list of {count} values"
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
           for x in data):
        return None, "non-numeric value"
    return data, None


def summary(items):
    n = len(items)
    keys = ("format_valid", "exact", "value_exact", "positive_exact")
    return {"n": n, **{k: sum(x[k] for x in items) / n if n else 0.0 for k in keys}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=OUT)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--field-lora", action="store_true")
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if args.limit:
        cases = cases[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(args.model_path), str(args.adapter), pre_seq_len=128,
                              field_lora=args.field_lora, num_beams=args.num_beams,
                              device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    rows = []
    then = time.monotonic()
    for i, case in enumerate(cases, 1):
        raw = backend.generate(case["instruction"]).strip()
        parsed, error = parse_values(raw, len(case["expected_values"]))
        expected = case["expected_values"]
        exact = parsed is not None and len(parsed) == len(expected) and all(
            value_equal(a, b) for a, b in zip(parsed, expected))
        rows.append({"id": case["id"], "raw": raw, "parsed": parsed, "error": error,
                     "expected": expected, "positive": bool(expected),
                     "format_valid": parsed is not None,
                     "exact": exact, "value_exact": 1.0 if exact else 0.0,
                     "positive_exact": exact})
        if i % 25 == 0 or i == len(cases):
            print(f"{i}/{len(cases)} exact={sum(bool(r['exact']) for r in rows)/i:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    pos = [r for r in rows if r["positive"] is not None]
    result = {
        "adapter": str(args.adapter), "cases": str(args.cases), "n": len(rows),
        "overall": summary(rows),
        "positive": summary([r for r in rows if r["positive"]]),
        "negative": summary([r for r in rows if r["positive"] is False]),
        "elapsed_s": time.monotonic() - then,
    }
    out = args.out or REPORT / "parameter_field_selected_test_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
