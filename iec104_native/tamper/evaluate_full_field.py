"""Evaluate ChatGLM2 full-trajectory field generation.

Primary raw mode performs no content or syntax repair.  Format mode additionally
forces the declared SAMPLE/index/value structure and the sample count; value
sign and magnitude tokens are still chosen by the model.  Both are reported.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from .field_model import (MODEL_PATH, generate_full_format_constrained, generate_raw, load_model)
from .schema import (ConditionError, TrajectoryExample, parse_full_trajectory_tokens,
                     validate_condition, value_width)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory_full/test.jsonl"
REPORT = ROOT / "reports/tamper_v1_2026-12-17"


def value_equal(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def summary(items):
    n = len(items)
    keys = ("format_valid", "sequence_exact", "sample_exact", "changed_value_exact",
            "unchanged_value_exact", "selection_precision", "selection_recall",
            "positive_sequence_exact")
    return {"n": n, **{k: sum(x[k] for x in items) / n if n else 0.0 for k in keys}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=ROOT / "iec104_native/output/tamper_v1/trajectory_model/tamper_field_full_v1.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mode", choices=("raw", "format"), default="raw")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data_file.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    model, checkpoint = load_model(args.model, args.model_path)
    results = []
    then = time.monotonic()
    for i, row in enumerate(rows, 1):
        condition = validate_condition(row["condition"])
        example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
        expected_full = example.full_new_values()
        prompt = example.prompt()
        if args.mode == "raw":
            generated = generate_raw(model, prompt, args.max_new_tokens)
        else:
            generated = generate_full_format_constrained(
                model, prompt, value_width(condition.type_id), len(row["baseline"]),
                args.max_new_tokens)
        try:
            parsed = parse_full_trajectory_tokens(generated, condition, len(row["baseline"]))
            error = None
        except (ConditionError, ValueError) as exc:
            parsed = None
            error = str(exc)
        if parsed is None:
            metrics = {"format_valid": False, "sequence_exact": False, "sample_exact": 0.0,
                       "changed_value_exact": 0.0, "unchanged_value_exact": 0.0,
                       "selection_precision": 0.0, "selection_recall": 0.0,
                       "positive_sequence_exact": False}
        else:
            expected_changed = {int(e["idx"]) for e in row["edits"]}
            base = {int(s["idx"]): s["value"] for s in row["baseline"]}
            pred_changed = {int(x["idx"]) for x in parsed
                            if not value_equal(x["new_value"], base[int(x["idx"])])}
            sample_hits = sum(value_equal(a["new_value"], b["new_value"])
                              for a, b in zip(parsed, expected_full))
            changed_hits = sum(value_equal(parsed[idx]["new_value"], expected_full[idx]["new_value"])
                               for idx in expected_changed)
            unchanged = [idx for idx in range(len(expected_full)) if idx not in expected_changed]
            unchanged_hits = sum(value_equal(parsed[idx]["new_value"], expected_full[idx]["new_value"])
                                 for idx in unchanged)
            inter = len(pred_changed & expected_changed)
            metrics = {
                "format_valid": True,
                "sequence_exact": sample_hits == len(expected_full),
                "sample_exact": sample_hits / max(1, len(expected_full)),
                "changed_value_exact": changed_hits / max(1, len(expected_changed)) if expected_changed else 1.0,
                "unchanged_value_exact": unchanged_hits / max(1, len(unchanged)) if unchanged else 1.0,
                "selection_precision": inter / len(pred_changed) if pred_changed else (1.0 if not expected_changed else 0.0),
                "selection_recall": inter / len(expected_changed) if expected_changed else (1.0 if not pred_changed else 0.0),
                "positive_sequence_exact": bool(expected_changed) and sample_hits == len(expected_full),
            }
        positive = bool(row["edits"])
        results.append({"id": row["id"], "positive": positive, "op": condition.op,
                        "type_id": condition.type_id, "generated": generated,
                        "parsed": parsed, "error": error, "expected": expected_full, **metrics})
        if i % 25 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} exact={sum(r['sequence_exact'] for r in results)/i:.4f} "
                  f"sample={sum(r['sample_exact'] for r in results)/i:.4f} "
                  f"time={time.monotonic()-then:.1f}s", flush=True)
    by_class = defaultdict(list)
    by_op = defaultdict(list)
    by_type = defaultdict(list)
    for row in results:
        by_class["positive" if row["positive"] else "negative"].append(row)
        by_op[row["op"]].append(row)
        by_type[str(row["type_id"])].append(row)
    result = {"model": checkpoint, "mode": args.mode, "cases": str(args.data_file),
              "n": len(results), "overall": summary(results),
              "by_class": {k: summary(v) for k, v in by_class.items()},
              "by_op": {k: summary(v) for k, v in by_op.items()},
              "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
              "elapsed_s": time.monotonic() - then}
    out = args.out or REPORT / f"field_full_{args.mode}_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for row in results:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(result["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
