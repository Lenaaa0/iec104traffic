"""Pure ChatGLM2 end-to-end using ONE shared select/set/add adapter.

Selection uses raw condition start/end + sample t_ms (no program-computed
t_minus_start/end_minus_t).  Values use the shared adapter as well.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, math, re
from pathlib import Path
import torch
from .build_selection_raw_dataset import prompt_text as selection_prompt
from .build_value_minimal_dataset import prompt_text as set_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .pcap_channel import chunks, load_capture, target_samples, write_patched_capture
from .run_tamper import _validate_output, read_condition_from_instruction
from .schema import normalize_value, validate_condition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_SHARED = ROOT / "iec104_native/output/tamper_v1/field_multitask_v1"


def parse_label(raw):
    text = raw.strip()
    if text in ("0", "1"): return int(text)
    digits = [c for c in text if c in "01"]
    return int(digits[0]) if len(digits) == 1 else None


def parse_number(raw):
    m = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", raw.strip())
    if not m: return None
    try: v = float(m.group(0))
    except ValueError: return None
    return v if math.isfinite(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=Path, required=True)
    ap.add_argument("--instruction"); ap.add_argument("--condition-json", type=Path)
    ap.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    ap.add_argument("--shared-adapter", type=Path, default=DEFAULT_SHARED)
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    if bool(args.instruction) == bool(args.condition_json): ap.error("pass one condition source")
    normal_hash = hashlib.sha256(args.normal.read_bytes()).hexdigest()
    instruction_raw = None
    if args.condition_json:
        raw_condition = json.loads(args.condition_json.read_text(encoding="utf-8"))
    else:
        raw_condition, instruction_raw = read_condition_from_instruction(
            args.instruction, args.instruction_adapter, args.model_path)
    condition = validate_condition(raw_condition)
    flow, packets, first_i = load_capture(args.normal)
    occurrences = target_samples(flow, condition.ca, condition.type_id, condition.ioa)
    chunk_list = chunks(occurrences, 12)
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    model = ChatGLM2Backend(str(args.model_path), str(args.shared_adapter), pre_seq_len=128,
                            device="cuda", dtype="float16", max_new_tokens=16)
    edits, reports = [], []
    for ci, occ_chunk in enumerate(chunk_list):
        local = [{"idx": i, "t_ms": int(o.t_ms),
                  "value": normalize_value(float(o.value), condition.type_id)} for i, o in enumerate(occ_chunk)]
        selected = []
        for sample in local:
            raw = model.generate(selection_prompt(raw_condition, sample)).strip()
            if parse_label(raw) == 1: selected.append(sample["idx"])
        values, value_raw = [], []
        for idx in selected:
            prompt = (add_prompt(raw_condition, local[idx]["value"]) if condition.op == "add"
                      else set_prompt(raw_condition, local[idx]["value"], idx))
            raw = model.generate(prompt).strip()
            value = parse_number(raw)
            if value is None: raise ValueError(f"no value for chunk {ci} idx {idx}: {raw!r}")
            values.append(normalize_value(value, condition.type_id)); value_raw.append(raw)
        mapped = [{"idx": ci * 12 + i, "value": v} for i, v in zip(selected, values)]
        edits.extend(mapped)
        reports.append({"chunk_index": ci, "selected": selected, "values": values,
                        "value_raw": value_raw, "edits": mapped})
    del model; gc.collect(); torch.cuda.empty_cache()
    write_patched_capture(flow, packets, occurrences, edits, args.out)
    validation = _validate_output(args.normal, args.out, condition, occurrences, edits)
    report = {"instruction": args.instruction, "instruction_raw": instruction_raw, "condition": raw_condition,
              "normal": str(args.normal.resolve()), "tampered": str(args.out.resolve()),
              "normal_sha256": normal_hash, "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
              "shared_adapter": str(args.shared_adapter), "chunk_outputs": reports, "edits": edits,
              "validation": validation}
    rp = args.report or args.out.with_suffix(".report.json"); rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"condition": raw_condition, "selected_count": len(edits), "validation": validation,
                      "report": str(rp)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
