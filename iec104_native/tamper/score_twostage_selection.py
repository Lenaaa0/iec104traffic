"""Score two-stage all-channel target select + time select + value generation."""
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
    ap.add_argument("--adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/field_multitask_twostage_v1")
    ap.add_argument("--limit-conditions", type=int, default=20)
    ap.add_argument("--with-values", action="store_true")
    ap.add_argument("--task-tokens", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    groups = defaultdict(list)
    for line in args.cases.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line); groups[r["id"].rsplit("__c", 1)[0]].append(r)
    cids = list(groups)[:args.limit_conditions]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=16)
    results = []
    for ci, cid in enumerate(cids, 1):
        items = groups[cid]; cond = items[0]["condition"]
        target_prompts = []
        for r in items:
            target_input = target_prompt(cond, {"idx": r["sample_idx"], "ca": r["sample_ca"],
                                                "type_id": r["sample_type"], "ioa": r["sample_ioa"],
                                                "t_ms": r["sample_t_ms"], "value": r["sample_value"]})
            if args.task_tokens: target_input = "TASK target\n" + target_input
            target_prompts.append(target_input)
        target_raws = backend.generate_batch(target_prompts, batch_size=args.batch_size)
        target_rows = [r for r, raw in zip(items, target_raws) if parse_label(raw) == 1]
        target_all = [r for r in items if (r["sample_ca"], r["sample_type"], r["sample_ioa"]) ==
                      (cond["ca"], cond["type_id"], cond["ioa"])]
        local_by_global = {r["sample_idx"]: i for i, r in enumerate(target_all)}
        selected = []
        time_prompts = []
        time_meta = []
        for r in target_rows:
            local_idx = local_by_global.get(r["sample_idx"])
            if local_idx is None: continue
            time_input = time_prompt(cond, {"idx": local_idx, "t_ms": r["sample_t_ms"]})
            if args.task_tokens: time_input = "TASK time\n" + time_input
            time_prompts.append(time_input); time_meta.append((r, local_idx))
        time_raws = backend.generate_batch(time_prompts, batch_size=args.batch_size)
        for (r, local_idx), raw in zip(time_meta, time_raws):
            if parse_label(raw) == 1:
                selected.append({**r, "local_idx": local_idx})
        target_all = [r for r in items if (r["sample_ca"], r["sample_type"], r["sample_ioa"]) ==
                      (cond["ca"], cond["type_id"], cond["ioa"])]
        target_sel_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in target_rows}
        target_all_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in target_all}
        true = [r for r in items if r["label"] == 1]
        sel_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in selected}
        true_ids = {(r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) for r in true}
        value_true_count = len(true)
        value_true_correct = None
        value_failures = []
        value_ok = None
        if args.with_values:
            value_true_correct = 0
            value_prompts, value_meta = [], []
            for r in true:
                local_idx = local_by_global.get(r["sample_idx"])
                if local_idx is None:
                    value_failures.append({"condition": cid, "idx": r["sample_idx"], "t_ms": r["sample_t_ms"],
                                           "reason": "no_target_local_index", "op": cond["op"]})
                    continue
                prompt = (add_prompt(cond, r["sample_value"]) if cond["op"] == "add"
                          else set_prompt(cond, r["sample_value"], local_idx))
                if args.task_tokens:
                    prompt = ("TASK add\n" if cond["op"] == "add" else "TASK set\n") + prompt
                value_prompts.append(prompt)
                value_meta.append(r)
            value_raws = backend.generate_batch(value_prompts, batch_size=args.batch_size)
            for r, raw in zip(value_meta, value_raws):
                expected = (r["sample_value"] + cond["value"] if cond["op"] == "add" else cond["value"])
                val = parse_number(raw)
                ok = val is not None and math.isclose(float(val), float(expected), abs_tol=1e-6)
                if ok:
                    value_true_correct += 1
                else:
                    value_failures.append({"condition": cid, "idx": r["sample_idx"], "t_ms": r["sample_t_ms"],
                                           "op": cond["op"], "base": r["sample_value"], "delta": cond["value"],
                                           "expected": expected, "predicted": val, "raw": raw.strip()})
            value_ok = (value_true_correct == value_true_count)
        target_exact = target_sel_ids == target_all_ids
        pipeline_exact = (sel_ids == true_ids) and (value_ok is not False)
        strict_exact = target_exact and pipeline_exact
        results.append({"condition": cid, "op": cond["op"], "candidate_count": len(items),
                        "empty_window": len(true) == 0, "selection_exact": sel_ids == true_ids,
                        "target_exact": target_exact, "pipeline_exact": pipeline_exact,
                        "strict_exact": strict_exact,
                        "target_true": len(target_all), "target_pred": len(target_rows),
                        "target_tp": len(target_sel_ids & target_all_ids),
                        "target_fp": len(target_sel_ids - target_all_ids),
                        "target_fn": len(target_all_ids - target_sel_ids),
                        "target_selected": len(target_rows), "selected": len(selected), "true": len(true),
                        "tp": len(sel_ids & true_ids), "fp": len(sel_ids - true_ids), "fn": len(true_ids - sel_ids),
                        "value_ok": value_ok, "value_true_count": value_true_count,
                        "value_true_correct": value_true_correct, "value_failures": value_failures,
                        "false_positive_samples": [
                            {"ca": r["sample_ca"], "type": r["sample_type"], "ioa": r["sample_ioa"],
                             "idx": r["sample_idx"], "t_ms": r["sample_t_ms"]}
                            for r in selected if (r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) not in true_ids],
                        "target_false_samples": [
                            {"ca": r["sample_ca"], "type": r["sample_type"], "ioa": r["sample_ioa"],
                             "idx": r["sample_idx"], "t_ms": r["sample_t_ms"]}
                            for r in target_rows if (r["sample_ca"], r["sample_type"], r["sample_ioa"], r["sample_idx"]) not in target_all_ids]})
        if ci % 5 == 0:
            print(f"{ci}/{len(cids)} exact={sum(r['selection_exact'] for r in results)/len(results):.4f}", flush=True)
    tp = sum(r["tp"] for r in results); fp = sum(r["fp"] for r in results); fn = sum(r["fn"] for r in results)
    ttp = sum(r["target_tp"] for r in results); tfp = sum(r["target_fp"] for r in results); tfn = sum(r["target_fn"] for r in results)
    result = {"conditions": len(results), "selection_exact": sum(r["selection_exact"] for r in results) / len(results),
              "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
              "true_selected": tp, "false_positive": fp, "missed": fn,
              "target_precision": ttp / (ttp + tfp) if ttp + tfp else 0.0,
              "target_recall": ttp / (ttp + tfn) if ttp + tfn else 0.0}
    if args.with_values:
        result["value_exact"] = sum(bool(r["value_ok"]) for r in results) / len(results)
    if args.details:
        result["details"] = results
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
