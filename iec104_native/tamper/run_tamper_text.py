"""End-to-end text-field tamper pipeline (v1 alternative).

instruction adapter -> condition JSON -> 12-sample target trajectory chunks
-> text field adapter -> edit list -> patched PCAP.  The field adapter's JSON
is used directly; malformed or out-of-range outputs are rejected.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from .build_text_field_chunks import context_text
from .pcap_channel import chunks, load_capture, target_samples, write_patched_capture
from .run_tamper import _validate_output, read_condition_from_instruction
from .schema import normalize_value, validate_condition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_FIELD = ROOT / "iec104_native/output/tamper_v1/text_field_v1/adapter"


def parse_edit_list(raw: str, n: int):
    try:
        data = json.loads(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"field model did not emit JSON: {raw!r}") from exc
    if not isinstance(data, list):
        raise ValueError("field output is not a list")
    edits = []
    seen = set()
    for item in data:
        if not (isinstance(item, list) and len(item) == 2):
            raise ValueError("field item is not [index,value]")
        index, value = item
        if type(index) is not int or not 0 <= index < n:
            raise ValueError(f"field index outside 0..{n-1}: {index}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("field value is not a finite number")
        if index in seen:
            raise ValueError(f"duplicate field index {index}")
        seen.add(index)
        edits.append({"idx": index, "new_value": value})
    return edits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--condition-json", type=Path)
    parser.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--text-field-adapter", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    if bool(args.instruction) == bool(args.condition_json):
        parser.error("pass exactly one of --instruction or --condition-json")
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
    backend = ChatGLM2Backend(str(args.model_path), str(args.text_field_adapter), pre_seq_len=128,
                              device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    all_edits = []
    chunk_reports = []
    for ci, occurrence_chunk in enumerate(chunk_list):
        local_samples = [{"idx": i, "t_ms": int(occ.t_ms),
                          "value": normalize_value(float(occ.value), condition.type_id)}
                         for i, occ in enumerate(occurrence_chunk)]
        prompt = context_text(raw_condition, local_samples)
        raw = backend.generate(prompt).strip()
        parsed = parse_edit_list(raw, len(occurrence_chunk))
        mapped = [{"idx": ci * 12 + item["idx"], "value": item["new_value"]} for item in parsed]
        all_edits.extend(mapped)
        chunk_reports.append({"chunk_index": ci, "chunk_size": len(occurrence_chunk),
                              "raw": raw, "predicted": mapped})
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    if any(item["idx"] >= len(occurrences) for item in all_edits):
        raise ValueError("field model produced a global index outside the target channel")
    write_patched_capture(flow, packets, occurrences, all_edits, args.out)
    validation = _validate_output(args.normal, args.out, condition, occurrences, all_edits)
    if hashlib.sha256(args.normal.read_bytes()).hexdigest() != normal_hash:
        raise ValueError("normal capture changed in place")
    report = {
        "instruction": args.instruction, "instruction_model_raw": instruction_raw,
        "condition": raw_condition, "normal": str(args.normal.resolve()),
        "tampered": str(args.out.resolve()), "normal_sha256": normal_hash,
        "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "first_i_epoch": str(first_i), "target_occurrences": len(occurrences),
        "chunk_count": len(chunk_list), "field_adapter": str(args.text_field_adapter),
        "edits": all_edits, "chunk_outputs": chunk_reports, "validation": validation,
    }
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"normal": str(args.normal), "tampered": str(args.out),
                      "condition": raw_condition, "edits": all_edits[:20],
                      "edit_count": len(all_edits), "validation": validation,
                      "report": str(report_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
