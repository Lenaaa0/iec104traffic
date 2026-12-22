"""Score all-channel target+time selection, optionally with value generation."""
from __future__ import annotations

import argparse, json, math
from collections import defaultdict
from pathlib import Path

from .build_value_minimal_dataset import prompt_text as set_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .score_selection_binary import parse_label
from .score_value_minimal import parse_number

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/all_channel_selection_v1/test.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DATA)
    ap.add_argument("--adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/field_multitask_all_v1")
    ap.add_argument("--limit-conditions", type=int, default=20)
    ap.add_argument("--with-values", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    groups = defaultdict(list)
    with args.cases.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line); cid = r["id"].rsplit("__c", 1)[0]; groups[cid].append(r)
    cids = list(groups)[:args.limit_conditions]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=16)
    cond_rows = []
    for ci, cid in enumerate(cids, 1):
        items = groups[cid]
        selected = []
        for r in items:
            raw = backend.generate(r["instruction"])
            if parse_label(raw) == 1:
                selected.append(r)
        true = [r for r in items if r["label"] == 1]
        selected_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in selected}
        true_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in true}
        cond_rows.append({"condition": cid, "true": len(true), "selected": len(selected),
                          "selection_exact": selected_ids == true_ids,
                          "tp": len(selected_ids & true_ids), "fp": len(selected_ids - true_ids),
                          "fn": len(true_ids - selected_ids), "rows": items, "selected_rows": selected})
        if ci % 5 == 0:
            print(f"{ci}/{len(cids)} exact={sum(c['selection_exact'] for c in cond_rows)/len(cond_rows):.4f}", flush=True)
    tp = sum(c["tp"] for c in cond_rows); fp = sum(c["fp"] for c in cond_rows); fn = sum(c["fn"] for c in cond_rows)
    result = {"conditions": len(cond_rows), "selection_exact": sum(c["selection_exact"] for c in cond_rows) / len(cond_rows),
              "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
              "true_selected": tp, "false_positive": fp, "missed": fn}
    if args.with_values:
        exact = 0
        for c in cond_rows:
            predicted = {}
            for r in c["selected_rows"]:
                cond = r["condition"]
                prompt = (add_prompt(cond, r["sample_value"]) if cond["op"] == "add"
                          else set_prompt(cond, r["sample_value"], r["sample_idx"]))
                raw = backend.generate(prompt)
                value = parse_number(raw)
                if value is None:
                    continue
                predicted[r["sample_idx"]] = value
            ok = True
            for r in c["rows"]:
                if r["label"] == 1:
                    expected = (r["sample_value"] + r["condition"]["value"]
                                if r["condition"]["op"] == "add" else r["condition"]["value"])
                    if not math.isclose(float(predicted.get(r["sample_idx"], float("nan"))), float(expected), abs_tol=1e-6):
                        ok = False; break
            c["value_exact"] = ok
            exact += ok
        result["value_exact"] = exact / len(cond_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
