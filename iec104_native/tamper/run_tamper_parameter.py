"""End-to-end parameter field pipeline.

Instruction ChatGLM2 -> condition parameters; field ChatGLM2 consumes those
parameters plus each 12-sample normal target-channel chunk and generates the
complete new values.  The resulting values are encoded into a new PCAP.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from .build_parameter_field_dataset import prompt_text
from .pcap_channel import chunks, load_capture, target_samples, write_patched_capture
from .run_tamper import _validate_output, read_condition_from_instruction
from .schema import normalize_value, validate_condition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_FIELD = ROOT / "iec104_native/output/tamper_v1/parameter_field_v2"


def parse_values(raw: str, count: int) -> list:
    try:
        data = json.loads(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"field model did not emit JSON: {raw!r}") from exc
    if not isinstance(data, list) or len(data) != count:
        raise ValueError(f"field output is not a list of {count} values")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
           for x in data):
        raise ValueError("field output contains a non-number")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--condition-json", type=Path)
    parser.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--field-adapter", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--field-lora", action="store_true")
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
    backend = ChatGLM2Backend(str(args.model_path), str(args.field_adapter), pre_seq_len=128,
                              field_lora=args.field_lora,
                              device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    edits = []
    chunk_reports = []
    for ci, occurrence_chunk in enumerate(chunk_list):
        local_samples = [{"idx": i, "t_ms": int(occ.t_ms),
                          "value": normalize_value(float(occ.value), condition.type_id)}
                         for i, occ in enumerate(occurrence_chunk)]
        raw = backend.generate(prompt_text(raw_condition, local_samples)).strip()
        values = parse_values(raw, len(occurrence_chunk))
        mapped = [{"idx": ci * 12 + i, "value": value}
                  for i, value in enumerate(values)]
        edits.extend(mapped)
        chunk_reports.append({"chunk_index": ci, "chunk_size": len(occurrence_chunk),
                              "samples": local_samples, "raw": raw, "values": values,
                              "edits": mapped})
    del backend
    gc.collect(); torch.cuda.empty_cache()
    if any(item["idx"] >= len(occurrences) for item in edits):
        raise ValueError("field output index outside target channel")
    write_patched_capture(flow, packets, occurrences, edits, args.out)
    validation = _validate_output(args.normal, args.out, condition, occurrences, edits)
    if hashlib.sha256(args.normal.read_bytes()).hexdigest() != normal_hash:
        raise ValueError("normal capture changed in place")
    report = {
        "instruction": args.instruction, "instruction_raw": instruction_raw,
        "condition": raw_condition, "normal": str(args.normal.resolve()),
        "tampered": str(args.out.resolve()), "normal_sha256": normal_hash,
        "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "first_i_epoch": str(first_i), "target_occurrences": len(occurrences),
        "field_adapter": str(args.field_adapter), "chunk_outputs": chunk_reports,
        "edits": edits, "validation": validation,
    }
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"condition": raw_condition, "chunks": len(chunk_list),
                      "edit_count": len(edits), "changed_count":
                      sum(1 for e in edits if not math.isclose(float(e["value"]), float(normalize_value(
                          float(occurrences[e["idx"]].value), condition.type_id)), abs_tol=1e-6)),
                      "validation": validation, "report": str(report_path)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
