"""Score the ChatGLM2 base-token parameter field model (full trajectory JSON)."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/parameter_field_12/test.jsonl"
OUT = ROOT / "iec104_native/output/tamper_v1/parameter_field_v1"
REPORT = ROOT / "reports/tamper_v1_2026-12-17"


def value_equal(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def parse_values(raw: str, count: int):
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
    keys = ("format_valid", "sequence_exact", "sample_exact", "changed_value_exact",
            "unchanged_value_exact", "selection_precision", "selection_recall",
            "positive_sequence_exact")
    return {"n": n, **{k: sum(x[k] for x in items) / n if n else 0.0 for k in keys}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=OUT)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--field-lora", action="store_true")
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if args.limit:
        cases = cases[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(args.model_path), str(args.adapter), pre_seq_len=128,
                              field_lora=args.field_lora,
                              device="cuda", dtype="float16", num_beams=args.num_beams,
                              max_new_tokens=args.max_new_tokens)
    rows = []
    then = time.monotonic()
    for i, case in enumerate(cases, 1):
        raw = backend.generate(case["instruction"]).strip()
        parsed, error = parse_values(raw, len(case["baseline"]))
        if parsed is None:
            metrics = {"format_valid": False, "sequence_exact": False, "sample_exact": 0.0,
                       "changed_value_exact": 0.0, "unchanged_value_exact": 0.0,
                       "selection_precision": 0.0, "selection_recall": 0.0,
                       "positive_sequence_exact": False}
        else:
            expected = case["expected_values"]
            baseline = case["baseline"]
            expected_changed = {int(e["idx"]) for e in case["edits"]}
            pred_changed = {j for j, (p, b) in enumerate(zip(parsed, baseline))
                            if not value_equal(p, b["value"])}
            sample_hits = sum(value_equal(a, b) for a, b in zip(parsed, expected))
            changed_hits = sum(value_equal(parsed[idx], expected[idx]) for idx in expected_changed)
            unchanged = [idx for idx in range(len(expected)) if idx not in expected_changed]
            unchanged_hits = sum(value_equal(parsed[idx], expected[idx]) for idx in unchanged)
            inter = len(pred_changed & expected_changed)
            metrics = {
                "format_valid": True,
                "sequence_exact": sample_hits == len(expected),
                "sample_exact": sample_hits / max(1, len(expected)),
                "changed_value_exact": changed_hits / max(1, len(expected_changed)) if expected_changed else 1.0,
                "unchanged_value_exact": unchanged_hits / max(1, len(unchanged)) if unchanged else 1.0,
                "selection_precision": inter / len(pred_changed) if pred_changed else (1.0 if not expected_changed else 0.0),
                "selection_recall": inter / len(expected_changed) if expected_changed else (1.0 if not pred_changed else 0.0),
                "positive_sequence_exact": bool(expected_changed) and sample_hits == len(expected),
            }
        rows.append({"id": case["id"], "raw": raw, "parsed": parsed, "error": error,
                     "expected": case["expected_values"], "positive": bool(case["edits"]),
                     "op": case["condition"]["op"], "type_id": case["condition"]["type_id"],
                     **metrics})
        if i % 25 == 0 or i == len(cases):
            print(f"{i}/{len(cases)} exact={sum(r['sequence_exact'] for r in rows)/i:.4f} "
                  f"sample={sum(r['sample_exact'] for r in rows)/i:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    by_class = defaultdict(list)
    by_op = defaultdict(list)
    by_type = defaultdict(list)
    for row in rows:
        by_class["positive" if row["positive"] else "negative"].append(row)
        by_op[row["op"]].append(row)
        by_type[str(row["type_id"])].append(row)
    result = {"adapter": str(args.adapter), "cases": str(args.cases), "n": len(rows),
              "overall": summary(rows),
              "by_class": {k: summary(v) for k, v in by_class.items()},
              "by_op": {k: summary(v) for k, v in sorted(by_op.items())},
              "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
              "elapsed_s": time.monotonic() - then}
    out = args.out or REPORT / "parameter_field_v1_test_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(result["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
