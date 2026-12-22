"""Best all-ChatGLM2 pipeline: target model + raw time model + value model.

No program target-channel prefilter. Program parses all analog samples.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, math, re
from pathlib import Path
import torch

from .build_all_channel_selection_dataset import prompt_text as target_prompt
from .build_selection_raw_dataset import prompt_text as time_prompt
from .build_value_minimal_dataset import prompt_text as set_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .pcap_channel import load_capture, write_patched_capture
from .run_tamper import read_condition_from_instruction
from .run_tamper_all import all_occurrences, validation_generic
from .schema import normalize_value, validate_condition
from .score_selection_binary import parse_label
from .score_value_minimal import parse_number

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_TARGET = ROOT / "iec104_native/output/tamper_v1/field_multitask_twostage_v2"
DEFAULT_TIME = ROOT / "iec104_native/output/tamper_v1/field_multitask_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=Path, required=True)
    ap.add_argument("--instruction"); ap.add_argument("--condition-json", type=Path)
    ap.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    ap.add_argument("--target-adapter", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--time-adapter", type=Path, default=DEFAULT_TIME)
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    if bool(args.instruction) == bool(args.condition_json): ap.error("pass one condition source")
    normal_hash = hashlib.sha256(args.normal.read_bytes()).hexdigest()
    instruction_raw = None
    if args.condition_json:
        raw = json.loads(args.condition_json.read_text(encoding="utf-8"))
    else:
        raw, instruction_raw = read_condition_from_instruction(args.instruction, args.instruction_adapter, args.model_path)
    condition = validate_condition(raw)
    flow, packets, first_i = load_capture(args.normal)
    all_occ = all_occurrences(flow)
    samples = [{"idx": i, "ca": o.ca, "type_id": o.type_id, "ioa": o.ioa, "t_ms": o.t_ms, "value": o.value}
               for i, o in enumerate(all_occ)]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    target_backend = ChatGLM2Backend(str(args.model_path), str(args.target_adapter), pre_seq_len=128,
                                     device="cuda", dtype="float16", max_new_tokens=16)
    target_all = [s for s in samples if (s["ca"], s["type_id"], s["ioa"]) ==
                  (condition.ca, condition.type_id, condition.ioa)]
    local_by_global = {s["idx"]: i for i, s in enumerate(target_all)}
    target_rows = []
    for s in samples:
        raw_label = target_backend.generate("TASK target\n" + target_prompt(raw, s)).strip()
        if parse_label(raw_label) == 1:
            target_rows.append(s)
    del target_backend; gc.collect(); torch.cuda.empty_cache()
    time_backend = ChatGLM2Backend(str(args.model_path), str(args.time_adapter), pre_seq_len=128,
                                   device="cuda", dtype="float16", max_new_tokens=16)
    selected = []
    for s in target_rows:
        local_idx = local_by_global.get(s["idx"])
        if local_idx is None:
            continue
        raw_label = time_backend.generate(time_prompt(raw, {"idx": local_idx, "t_ms": s["t_ms"]})).strip()
        if parse_label(raw_label) == 1:
            selected.append({**s, "local_idx": local_idx})
    edits = []
    for s in selected:
        prompt = (add_prompt(raw, s["value"]) if condition.op == "add" else set_prompt(raw, s["value"], s["local_idx"]))
        value = parse_number(time_backend.generate(prompt).strip())
        if value is None: raise ValueError(f"no value for {s['idx']}")
        edits.append({"idx": s["idx"], "value": normalize_value(value, condition.type_id)})
    del time_backend; gc.collect(); torch.cuda.empty_cache()
    write_patched_capture(flow, packets, all_occ, edits, args.out)
    validation = validation_generic(args.normal, args.out, all_occ, edits)
    if hashlib.sha256(args.normal.read_bytes()).hexdigest() != normal_hash: raise ValueError("normal changed")
    report = {"instruction": args.instruction, "instruction_raw": instruction_raw, "condition": raw,
              "normal": str(args.normal.resolve()), "tampered": str(args.out.resolve()),
              "normal_sha256": normal_hash, "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
              "target_adapter": str(args.target_adapter), "time_adapter": str(args.time_adapter),
              "candidate_count": len(all_occ), "target_selected": len(target_rows), "selected": len(selected),
              "target_samples": [{"idx": s["idx"], "ca": s["ca"], "type": s["type_id"], "ioa": s["ioa"],
                                  "t_ms": s["t_ms"]} for s in target_rows],
              "edits": edits, "validation": validation}
    rp = args.report or args.out.with_suffix(".report.json"); rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"candidate_count": len(all_occ), "target_selected": len(target_rows),
                      "selected": len(selected), "condition": raw, "validation": validation,
                      "report": str(rp)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
