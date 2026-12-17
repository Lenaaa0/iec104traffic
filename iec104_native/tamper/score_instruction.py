"""Score a unified instruction adapter on the new prompt corpus.

Only JSON.parse (and numeric-semantic comparison) is applied; no regex, field
inference, or fallback is used to repair a model output.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/instruction"
OUT = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
REPORT_ROOT = ROOT / "reports/tamper_v1_2026-12-17"
TAMPER_FIELDS = ("op", "ca", "type_id", "ioa", "start_ms", "end_ms", "value")


def numeric_norm(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return round(float(value), 6) if isinstance(value, float) else value
    if isinstance(value, dict):
        return {key: numeric_norm(val) for key, val in value.items()}
    if isinstance(value, list):
        return [numeric_norm(val) for val in value]
    return value


def semantic_equal(left, right) -> bool:
    return numeric_norm(left) == numeric_norm(right)


def load_cases(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def score_case(raw: str, expected):
    raw = raw.strip()
    parsed = None
    valid = False
    try:
        parsed = json.loads(raw)
        valid = True
    except (ValueError, TypeError):
        valid = False
    exact = valid and semantic_equal(parsed, expected)
    return parsed, valid, exact


def tamper_fields(parsed, expected):
    result = {}
    if not isinstance(parsed, dict) or parsed.get("type") != "tamper":
        return {field: False for field in TAMPER_FIELDS}
    for field in TAMPER_FIELDS:
        if field not in parsed:
            result[field] = False
        else:
            result[field] = semantic_equal(parsed[field], expected[field])
    return result


def summarize(rows, expected_kind: str | None = None):
    total = len(rows)
    parsed_count = sum(1 for row in rows if row["parsed"])
    valid = sum(1 for row in rows if row["valid"])
    exact = sum(1 for row in rows if row["exact"])
    null_expected = [row for row in rows if row["expected"] is None]
    non_null_expected = [row for row in rows if row["expected"] is not None]
    return {
        "n": total,
        "json_valid": valid, "json_valid_rate": valid / total if total else 0.0,
        "exact": exact, "exact_rate": exact / total if total else 0.0,
        "null_predicted_expected_null": sum(1 for row in null_expected if row["valid"] and row["parsed"] is None),
        "null_expected": len(null_expected),
        "non_null_expected_exact": sum(1 for row in non_null_expected if row["exact"]),
        "non_null_expected": len(non_null_expected),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA / "test.jsonl")
    parser.add_argument("--adapter", type=Path, default=OUT)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(args.model_path), str(args.adapter), pre_seq_len=128,
                              device="cuda", dtype="float16", max_new_tokens=72)
    rows = []
    then = time.monotonic()
    for index, case in enumerate(cases, 1):
        raw = backend.generate(case["instruction"]).strip()
        expected = case.get("expected")
        parsed, valid, exact = score_case(raw, expected)
        row = {
            "kind": case.get("kind", "unknown"), "text": case.get("text"),
            "raw": raw, "parsed": parsed if valid else None, "valid": valid,
            "exact": exact, "expected": expected,
            "condition_id": case.get("condition_id"),
            "template": case.get("kind"),
        }
        if expected and isinstance(expected, dict) and expected.get("type") == "tamper":
            row["fields"] = tamper_fields(parsed, expected)
        rows.append(row)
        if index % 25 == 0 or index == len(cases):
            print(f"{index}/{len(cases)} exact={sum(x['exact'] for x in rows)/index:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[row["kind"]].append(row)
    expected_kinds = {
        "tamper": summarize([row for row in rows if row["kind"] == "tamper"]),
        "normal_flood": summarize([row for row in rows if row["kind"] == "normal_flood"]),
    }
    tamper_rows = [row for row in rows if row["kind"] == "tamper"]
    field_correct = Counter()
    field_total = Counter()
    for row in tamper_rows:
        for field, ok in row.get("fields", {}).items():
            field_total[field] += 1
            field_correct[field] += int(ok)
    summary = {
        "adapter": str(args.adapter), "cases": str(args.cases), "n": len(rows),
        "overall": summarize(rows), "by_kind": expected_kinds,
        "by_kind_breakdown": {kind: summarize(items) for kind, items in by_kind.items()},
        "tamper_field_accuracy": {field: (field_correct[field] / field_total[field]
                                          if field_total[field] else 0.0)
                                   for field in TAMPER_FIELDS},
        "elapsed_s": time.monotonic() - then,
    }
    out_path = args.out or REPORT_ROOT / f"instruction_{args.cases.stem}_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
