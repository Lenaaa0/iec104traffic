"""Evaluate learned timing head + ChatGLM2 value field on real test cases."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from .build_parameter_field_selected_dataset import prompt_text
from .run_tamper_head_value import load_head, parse_values
from .train_time_pointer import make_model

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "datasets/tamper_iec104_v1/parameter_field_selected_12/test.jsonl")
    parser.add_argument("--head", type=Path, default=ROOT / "iec104_native/output/tamper_v1/time_pointer_v1.pt")
    parser.add_argument("--value-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/parameter_field_selected_v1")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    cases = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    models, threshold = load_head(args.head)
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.value_adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=128)
    rows = []
    for case in cases:
        samples = [{"idx": int(s["idx"]), "t_ms": int(s["t_ms"]), "value": s["value"]} for s in case["baseline"]]
        xs = [[s["t_ms"] / 1000.0, case["condition"]["start_ms"] / 1000.0,
               case["condition"]["end_ms"] / 1000.0, i / max(1, len(samples) - 1)]
              for i, s in enumerate(samples)]
        x = torch.tensor(xs, dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            logits = torch.zeros(len(x), device="cuda")
            for model in models:
                logits += model(x).squeeze(-1)
            probs = torch.sigmoid(logits / len(models))
        selected = [i for i, p in enumerate(probs.tolist()) if p >= threshold]
        raw = backend.generate(prompt_text(case["condition"], selected, samples)).strip() if selected else "[]"
        try:
            values = json.loads(raw)
        except Exception:
            values = None
        parsed = None
        format_valid = isinstance(values, list) and len(values) == len(selected) and all(
            isinstance(v, (int, float)) and math.isfinite(float(v)) for v in values)
        syntax_len_exact = False
        if isinstance(values, list) and len(values) >= len(selected):
            syntax_len_exact = True
        # value correctness at the true changed positions under model's own selection
        expected_ids = set(case["selected_indices"])
        generated = {i: v for i, v in zip(selected, values or [])}
        if len(values or []) < len(selected):
            generated = {}
        correct_selected = [i for i in selected if i in expected_ids and i in generated and
                            math.isclose(float(generated[i]), float(case["expected_values"][case["selected_indices"].index(i)]), abs_tol=1e-6)]
        exact_values = (len(selected) == len(case["selected_indices"]) and set(selected) == expected_ids and
                        all(i in generated and math.isclose(float(generated[i]), float(case["expected_values"][case["selected_indices"].index(i)]), abs_tol=1e-6) for i in selected))
        # full trajectory exact
        base = {int(s["idx"]): s["value"] for s in case["baseline"]}
        expected_full = {int(s["idx"]): s["value"] for s in case["baseline"]}
        for e in case["edits"]: expected_full[int(e["idx"])] = e["new_value"]
        predicted_full = dict(base)
        for i, v in zip(selected, values or []): predicted_full[i] = v
        full_exact = (len(predicted_full) == len(expected_full) and all(
            math.isclose(float(predicted_full[i]), float(expected_full[i]), abs_tol=1e-6) for i in expected_full))
        rows.append({"id": case["id"], "op": case["condition"]["op"], "type_id": str(case["condition"]["type_id"]),
                     "expected_selected": case["selected_indices"], "head_selected": selected,
                     "head_exact": selected == case["selected_indices"], "raw": raw, "format_valid": format_valid,
                     "syntax_len_exact": syntax_len_exact, "positive": bool(case["selected_indices"]),
                     "selected_value_exact": exact_values, "full_trajectory_exact": full_exact})
        if len(rows) % 25 == 0:
            print(f"{len(rows)}/{len(cases)} head={sum(r['head_exact'] for r in rows)/len(rows):.4f} "
                  f"full={sum(r['full_trajectory_exact'] for r in rows)/len(rows):.4f}", flush=True)
    def agg(items):
        n = len(items)
        return {"n": n, "head_exact": sum(r["head_exact"] for r in items) / n,
                "format_valid": sum(r["format_valid"] for r in items) / n,
                "selected_value_exact": sum(r["selected_value_exact"] for r in items) / n,
                "full_trajectory_exact": sum(r["full_trajectory_exact"] for r in items) / n} if n else {}
    result = {"overall": agg(rows), "positive": agg([r for r in rows if r["positive"]]),
              "negative": agg([r for r in rows if not r["positive"]]),
              "set": agg([r for r in rows if r["op"] == "set"]),
              "add": agg([r for r in rows if r["op"] == "add"]),
              "set_positive": agg([r for r in rows if r["op"] == "set" and r["positive"]])}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
