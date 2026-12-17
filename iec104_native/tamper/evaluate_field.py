"""Evaluate the conditional trajectory model without repairing its output."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import time
from pathlib import Path

import torch

from .field_model import (MODEL_PATH, generate_format_constrained, generate_range_format_constrained,
                          generate_raw, load_model)
from .schema import (ConditionError, parse_edit_tokens, parse_range_edit_tokens,
                     validate_condition, value_width)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "iec104_native/output/tamper_v1/trajectory_model"
REPORT_ROOT = ROOT / "reports/tamper_v1_2026-12-17"


def load_split(data_dir: Path, split: str):
    tokenized = {}
    with (data_dir / "tokenized" / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                tokenized[row["id"]] = row
    rows = []
    with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                row["_tokens"] = tokenized[row["id"]]
                rows.append(row)
    return rows


def _value_equal(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def score_prediction(prediction, expected, baseline_len: int):
    expected_map = {int(item["idx"]): item["new_value"] for item in expected}
    if isinstance(prediction, str):
        return {"format_valid": False, "index_exact": False, "exact": False,
                "precision": 0.0, "recall": 0.0, "value_exact": 0.0,
                "error": prediction, "predicted": [], "matched": 0}
    if any(not 0 <= int(item["idx"]) < baseline_len for item in prediction):
        return {"format_valid": False, "index_exact": False, "exact": False,
                "precision": 0.0, "recall": 0.0, "value_exact": 0.0,
                "error": "index out of range", "predicted": prediction, "matched": 0}
    pred_map = {int(item["idx"]): item["new_value"] for item in prediction}
    if len(pred_map) != len(prediction):
        return {"format_valid": False, "index_exact": False, "exact": False,
                "precision": 0.0, "recall": 0.0, "value_exact": 0.0,
                "error": "duplicate index", "predicted": prediction, "matched": 0}
    pred_keys = set(pred_map)
    exp_keys = set(expected_map)
    matched = pred_keys & exp_keys
    value_match = sum(1 for idx in matched if _value_equal(pred_map[idx], expected_map[idx]))
    exact = (pred_keys == exp_keys and
             all(_value_equal(pred_map[idx], expected_map[idx]) for idx in exp_keys))
    precision = len(matched) / len(pred_keys) if pred_keys else (1.0 if not exp_keys else 0.0)
    recall = len(matched) / len(exp_keys) if exp_keys else (1.0 if not pred_keys else 0.0)
    return {
        "format_valid": True, "index_exact": pred_keys == exp_keys, "exact": exact,
        "precision": precision, "recall": recall,
        "value_exact": (value_match / len(matched)) if matched else (1.0 if not exp_keys else 0.0),
        "error": None, "predicted": prediction, "matched": len(matched),
        "predicted_count": len(pred_keys), "expected_count": len(exp_keys),
    }


def _rate(rows, key):
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def _summarize(rows):
    by_type = defaultdict(list)
    by_op = defaultdict(list)
    by_class = defaultdict(list)
    for row in rows:
        by_type[str(row["type_id"])].append(row)
        by_op[row["op"]].append(row)
        by_class["positive" if row["expected_count"] > 0 else "negative"].append(row)
    def summary(items):
        return {
            "n": len(items),
            "format_valid": _rate(items, "format_valid"),
            "index_exact": _rate(items, "index_exact"),
            "exact": _rate(items, "exact"),
            "precision": sum(r["precision"] for r in items) / len(items) if items else 0.0,
            "recall": sum(r["recall"] for r in items) / len(items) if items else 0.0,
            "value_exact_on_matched": (sum(r["value_exact"] for r in items) / len(items)
                                       if items else 0.0),
        }
    return {
        "overall": summary(rows), "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
        "by_op": {k: summary(v) for k, v in sorted(by_op.items())},
        "by_class": {k: summary(v) for k, v in sorted(by_class.items())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=OUT / "tamper_field_v1.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mode", choices=("raw", "format"), default="raw")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    rows = load_split(args.data_dir, args.split)
    if args.limit:
        rows = rows[:args.limit]
    model, checkpoint = load_model(args.model, args.model_path)
    results = []
    then = time.monotonic()
    for position, row in enumerate(rows, 1):
        condition = validate_condition(row["condition"])
        token_row = row["_tokens"]
        prompt = token_row["input_ids"][:token_row["prompt_len"]]
        if args.mode == "raw":
            generated = generate_raw(model, prompt, args.max_new_tokens)
        elif checkpoint.get("output_format") == "range":
            generated = generate_range_format_constrained(
                model, prompt, value_width(condition.type_id), len(row["baseline"]),
                args.max_new_tokens)
        else:
            generated = generate_format_constrained(model, prompt, value_width(condition.type_id),
                                                   args.max_new_tokens)
        expected = row["edits"]
        expected_map = {int(item["idx"]): item["new_value"] for item in expected}
        try:
            if checkpoint.get("output_format") == "range":
                prediction = parse_range_edit_tokens(generated, condition)
            else:
                prediction = parse_edit_tokens(generated, condition)
            error = None
        except (ConditionError, ValueError) as exc:
            prediction = None
            error = str(exc)
        score = score_prediction(error if error else prediction, expected, len(row["baseline"]))
        result = {
            "id": row["id"], "type_id": condition.type_id, "op": condition.op,
            "expected_count": len(expected), "expected": expected,
            "predicted": prediction, "format_valid": score["format_valid"],
            "index_exact": score["index_exact"], "exact": score["exact"],
            "precision": score["precision"], "recall": score["recall"],
            "value_exact": score["value_exact"], "error": score["error"],
            "generated_tokens": generated,
        }
        results.append(result)
        if position % 25 == 0 or position == len(rows):
            print(f"{position}/{len(rows)} exact={sum(r['exact'] for r in results)/position:.4f} "
                  f"format={sum(r['format_valid'] for r in results)/position:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    summary = _summarize([{**r, "expected_count": r["expected_count"]} for r in results])
    out_path = args.out or REPORT_ROOT / f"field_{args.mode}_{args.split}_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"checkpoint": checkpoint, "mode": args.mode, "split": args.split,
                                    "n": len(results), "summary": summary,
                                    "elapsed_s": time.monotonic() - then}, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for result in results:
                stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"checkpoint": checkpoint, "summary": summary["overall"],
                      "by_type": summary["by_type"], "by_op": summary["by_op"],
                      "by_class": summary["by_class"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
