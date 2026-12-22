"""Best all-ChatGLM2: target select (v2 TASK target) + raw-time select + values."""
from __future__ import annotations

import argparse, json, math
from collections import defaultdict
from pathlib import Path

from .build_all_channel_selection_dataset import prompt_text as target_prompt
from .build_selection_raw_dataset import prompt_text as time_prompt
from .build_value_minimal_dataset import prompt_text as set_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .score_selection_binary import parse_label
from .score_value_minimal import parse_number

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/all_channel_selection_v1/test.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DATA)
    ap.add_argument("--target-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/field_multitask_twostage_v2")
    ap.add_argument("--time-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/field_multitask_v1")
    ap.add_argument("--limit-conditions", type=int, default=20)
    ap.add_argument("--with-values", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    groups = defaultdict(list)
    for line in args.cases.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line); groups[r["id"].rsplit("__c", 1)[0]].append(r)
    cids = list(groups)[:args.limit_conditions]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    target_backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.target_adapter),
                                     pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=16)
    results = []
    time_backend = None
    for ci, cid in enumerate(cids, 1):
        items = groups[cid]; cond = items[0]["condition"]
        target_prompts = ["TASK target\n" + target_prompt(cond, {
            "idx": r["sample_idx"], "ca": r["sample_ca"], "type_id": r["sample_type"],
            "ioa": r["sample_ioa"], "t_ms": r["sample_t_ms"], "value": r["sample_value"]}) for r in items]
        target_raws = target_backend.generate_batch(target_prompts, batch_size=args.batch_size)
        target_rows = [r for r, raw in zip(items, target_raws) if parse_label(raw) == 1]
        target_all = [r for r in items if (r["sample_ca"], r["sample_type"], r["sample_ioa"]) ==
                      (cond["ca"], cond["type_id"], cond["ioa"])]
        local_by_global = {r["sample_idx"]: i for i, r in enumerate(target_all)}
        if time_backend is None:
            time_backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.time_adapter),
                                           pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=16)
        selected = []
        time_prompts, time_meta = [], []
        for r in target_rows:
            local_idx = local_by_global.get(r["sample_idx"])
            if local_idx is None: continue
            time_prompts.append(time_prompt(cond, {"idx": local_idx, "t_ms": r["sample_t_ms"]}))
            time_meta.append((r, local_idx))
        time_raws = time_backend.generate_batch(time_prompts, batch_size=args.batch_size)
        for (r, local_idx), raw in zip(time_meta, time_raws):
            if parse_label(raw) == 1:
                selected.append({**r, "local_idx": local_idx})
        true = [r for r in items if r["label"] == 1]
        sel_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in selected}
        true_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in true}
        value_ok = None
        if args.with_values:
            pred = {}
            value_prompts = [(add_prompt(cond, r["sample_value"]) if cond["op"] == "add"
                              else set_prompt(cond, r["sample_value"], r["local_idx"])) for r in selected]
            value_raws = time_backend.generate_batch(value_prompts, batch_size=args.batch_size)
            for r, raw in zip(selected, value_raws):
                val = parse_number(raw)
                if val is not None: pred[r["sample_idx"]] = val
            value_ok = True
            for r in true:
                expected = (r["sample_value"] + cond["value"] if cond["op"] == "add" else cond["value"])
                if not math.isclose(float(pred.get(r["sample_idx"], float("nan"))), float(expected), abs_tol=1e-6):
                    value_ok = False; break
        results.append({"condition": cid, "selection_exact": sel_ids == true_ids,
                        "target_selected": len(target_rows), "selected": len(selected), "true": len(true),
                        "tp": len(sel_ids & true_ids), "fp": len(sel_ids - true_ids), "fn": len(true_ids - sel_ids),
                        "value_ok": value_ok})
        if ci % 5 == 0:
            print(f"{ci}/{len(cids)} exact={sum(r['selection_exact'] for r in results)/len(results):.4f}", flush=True)
    tp = sum(r["tp"] for r in results); fp = sum(r["fp"] for r in results); fn = sum(r["fn"] for r in results)
    result = {"conditions": len(results), "selection_exact": sum(r["selection_exact"] for r in results) / len(results),
              "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
              "true_selected": tp, "false_positive": fp, "missed": fn}
    if args.with_values:
        result["value_exact"] = sum(bool(r["value_ok"]) for r in results) / len(results)
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
