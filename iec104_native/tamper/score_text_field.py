"""Score the text-level conditional trajectory adapter."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/text_field_12/test.jsonl"
OUT = ROOT / "iec104_native/output/tamper_v1/text_field_v1/adapter"
REPORT = ROOT / "reports/tamper_v1_2026-12-17"


def value_equal(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def parse_output(raw: str, baseline_len: int):
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        return None, f"invalid JSON: {raw[:120]!r}"
    if not isinstance(parsed, list):
        return None, "output is not a list"
    edits = []
    seen = set()
    for item in parsed:
        if not (isinstance(item, list) and len(item) == 2):
            return None, "item is not [idx,value]"
        idx, value = item
        if type(idx) is not int or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "bad index/value type"
        if not 0 <= idx < baseline_len:
            return None, f"index {idx} outside 0..{baseline_len-1}"
        if idx in seen:
            return None, f"duplicate index {idx}"
        if not math.isfinite(float(value)):
            return None, "non-finite value"
        seen.add(idx)
        edits.append({"idx": idx, "new_value": value})
    return edits, None


def score_case(parsed, expected, baseline_len):
    exp = {int(item["idx"]): item["new_value"] for item in expected}
    if parsed is None:
        return {"format_valid": False, "exact": False, "index_exact": False,
                "precision": 0.0, "recall": 0.0, "value_exact_on_matched": 0.0,
                "expected_count": len(exp)}
    pred = {int(item["idx"]): item["new_value"] for item in parsed}
    keys = set(pred) & set(exp)
    exact = set(pred) == set(exp) and all(value_equal(pred[k], exp[k]) for k in keys)
    precision = len(keys) / len(pred) if pred else (1.0 if not exp else 0.0)
    recall = len(keys) / len(exp) if exp else (1.0 if not pred else 0.0)
    value_rate = (sum(value_equal(pred[k], exp[k]) for k in keys) / len(keys)
                  if keys else (1.0 if not exp else 0.0))
    return {"format_valid": True, "exact": exact, "index_exact": set(pred) == set(exp),
            "precision": precision, "recall": recall, "value_exact_on_matched": value_rate,
            "expected_count": len(exp)}


def summary(items):
    n = len(items)
    return {
        "n": n,
        "format_valid": sum(1 for x in items if x["format_valid"]) / n if n else 0.0,
        "index_exact": sum(1 for x in items if x["index_exact"]) / n if n else 0.0,
        "exact": sum(1 for x in items if x["exact"]) / n if n else 0.0,
        "precision": sum(x["precision"] for x in items) / n if n else 0.0,
        "recall": sum(x["recall"] for x in items) / n if n else 0.0,
        "value_exact_on_matched": sum(x["value_exact_on_matched"] for x in items) / n if n else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=OUT)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if args.limit:
        cases = cases[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(args.model_path), str(args.adapter), pre_seq_len=128,
                              device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    rows = []
    then = time.monotonic()
    for i, case in enumerate(cases, 1):
        raw = backend.generate(case["instruction"]).strip()
        parsed, error = parse_output(raw, len(case["baseline"]))
        metrics = score_case(parsed, case["edits"], len(case["baseline"]))
        rows.append({"id": case["id"], "raw": raw, "parsed": parsed, "error": error,
                     "expected": case["edits"], "positive": bool(case["edits"]),
                     "type_id": case["condition"]["type_id"], "op": case["condition"]["op"],
                     **metrics})
        if i % 25 == 0 or i == len(cases):
            print(f"{i}/{len(cases)} exact={sum(r['exact'] for r in rows)/i:.4f} "
                  f"format={sum(r['format_valid'] for r in rows)/i:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    by_type = defaultdict(list)
    by_op = defaultdict(list)
    by_class = defaultdict(list)
    for row in rows:
        by_type[str(row["type_id"])].append(row)
        by_op[row["op"]].append(row)
        by_class["positive" if row["positive"] else "negative"].append(row)
    result = {
        "adapter": str(args.adapter), "cases": str(args.cases), "n": len(rows),
        "overall": summary(rows),
        "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
        "by_op": {k: summary(v) for k, v in sorted(by_op.items())},
        "by_class": {k: summary(v) for k, v in sorted(by_class.items())},
        "elapsed_s": time.monotonic() - then,
    }
    out = args.out or REPORT / f"text_field_{args.cases.stem}_summary.json"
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
