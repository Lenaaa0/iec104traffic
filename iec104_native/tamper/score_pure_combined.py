"""Evaluate pure ChatGLM2 selection + value generation end-to-end on test chunks."""
from __future__ import annotations

import argparse
import gc
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from .build_selection_minimal_dataset import prompt_text as selection_prompt
from .build_value_minimal_dataset import prompt_text as value_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .score_selection_binary import parse_label
from .score_value_minimal import parse_number

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "datasets/tamper_iec104_v1/parameter_field_12/test.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--selector-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/selection_boundary_v1")
    parser.add_argument("--value-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/value_minimal_v1")
    parser.add_argument("--add-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/value_add_scale_v2")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    selector = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.selector_adapter),
                               pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=8)
    selected_by_case = []
    for case in cases:
        selection = []
        for i, sample in enumerate(case["baseline"]):
            raw = selector.generate(selection_prompt(case["condition"], {"idx": i, "t_ms": int(sample["t_ms"])}))
            selection.append(parse_label(raw))
        selected_by_case.append([i for i, label in enumerate(selection) if label == 1])
    del selector; gc.collect(); torch.cuda.empty_cache()
    rows = []
    predicted_by_id = {}
    for op, adapter in (("set", args.value_adapter), ("add", args.add_adapter)):
        selected_cases = [(case, selected) for case, selected in zip(cases, selected_by_case)
                          if case["condition"]["op"] == op]
        if not selected_cases:
            continue
        values_backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(adapter),
                                         pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=16)
        for case, selected in selected_cases:
            base = [s["value"] for s in case["baseline"]]
            predicted = list(base)
            for i in selected:
                prompt = (add_prompt(case["condition"], base[i]) if op == "add"
                          else value_prompt(case["condition"], base[i], i))
                raw = values_backend.generate(prompt)
                value = parse_number(raw)
                if value is None:
                    raise ValueError(f"no value for {case['id']} idx {i}: {raw!r}")
                predicted[i] = value
            predicted_by_id[case["id"]] = predicted
        del values_backend; gc.collect(); torch.cuda.empty_cache()
    for case, selected in zip(cases, selected_by_case):
        base = [s["value"] for s in case["baseline"]]
        predicted = predicted_by_id[case["id"]]
        expected = case["expected_values"]
        exact = len(predicted) == len(expected) and all(
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6) for a, b in zip(predicted, expected))
        selected_exact = sorted(selected) == sorted(case["edits"] and [int(e["idx"]) for e in case["edits"]] or [])
        rows.append({"id": case["id"], "op": case["condition"]["op"], "type_id": str(case["condition"]["type_id"]),
                     "selected": selected, "expected_selected": sorted(int(e["idx"]) for e in case["edits"]),
                     "selection_exact": set(selected) == {int(e["idx"]) for e in case["edits"]},
                     "exact": exact, "predicted": predicted, "expected": expected})
        if len(rows) % 10 == 0:
            print(f"{len(rows)}/{len(cases)} exact={sum(r['exact'] for r in rows)/len(rows):.4f}", flush=True)
    def agg(items):
        return {"n": len(items), "exact": sum(r["exact"] for r in items) / len(items),
                "selection_exact": sum(r["selection_exact"] for r in items) / len(items)} if items else {}
    result = {"overall": agg(rows), "set": agg([r for r in rows if r["op"] == "set"]),
              "add": agg([r for r in rows if r["op"] == "add"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for row in rows: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
