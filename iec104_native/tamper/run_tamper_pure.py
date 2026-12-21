"""Fully pure-ChatGLM2 two-stage field pipeline (no timing head/pointer).

1. instruction ChatGLM2 -> condition
2. a ChatGLM2 selector answers 0/1 per sample
3. a ChatGLM2 value model emits the new value for each selected sample
4. pcap_channel applies model-selected edits and rebuilds checksums
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
from pathlib import Path

import torch

from .build_selection_minimal_dataset import prompt_text as selection_prompt
from .build_value_minimal_dataset import prompt_text as value_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .pcap_channel import chunks, load_capture, target_samples, write_patched_capture
from .run_tamper import _validate_output, read_condition_from_instruction
from .schema import normalize_value, validate_condition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_SELECTOR = ROOT / "iec104_native/output/tamper_v1/selection_boundary_v1"
DEFAULT_VALUE = ROOT / "iec104_native/output/tamper_v1/value_minimal_v1"


def parse_label(raw: str):
    text = raw.strip()
    if text in ("0", "1"):
        return int(text)
    digits = [c for c in text if c in "01"]
    return int(digits[0]) if len(digits) == 1 else None


def parse_number(raw: str):
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", raw.strip())
    if not match:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--condition-json", type=Path)
    parser.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--selector-adapter", type=Path, default=DEFAULT_SELECTOR)
    parser.add_argument("--value-adapter", type=Path, default=DEFAULT_VALUE)
    parser.add_argument("--add-adapter", type=Path, default=ROOT / "iec104_native/output/tamper_v1/value_add_scale_v2")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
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
    selector = ChatGLM2Backend(str(args.model_path), str(args.selector_adapter), pre_seq_len=128,
                               device="cuda", dtype="float16", max_new_tokens=8)
    chunk_selection = []
    for ci, occurrence_chunk in enumerate(chunk_list):
        local = [{"idx": i, "t_ms": int(occ.t_ms), "value": normalize_value(float(occ.value), condition.type_id)}
                 for i, occ in enumerate(occurrence_chunk)]
        labels, raws = [], []
        for sample in local:
            raw = selector.generate(selection_prompt(raw_condition, sample)).strip()
            labels.append(parse_label(raw))
            raws.append(raw)
        chunk_selection.append({"chunk_index": ci, "labels": labels, "raw": raws,
                                "selected": [i for i, label in enumerate(labels) if label == 1]})
    del selector
    gc.collect(); torch.cuda.empty_cache()
    value_adapter = args.add_adapter if condition.op == "add" else args.value_adapter
    value_backend = ChatGLM2Backend(str(args.model_path), str(value_adapter), pre_seq_len=128,
                                    device="cuda", dtype="float16", max_new_tokens=16)
    edits, chunk_reports = [], []
    for ci, (occurrence_chunk, selection) in enumerate(zip(chunk_list, chunk_selection)):
        local = [{"idx": i, "t_ms": int(occ.t_ms), "value": normalize_value(float(occ.value), condition.type_id)}
                 for i, occ in enumerate(occurrence_chunk)]
        values, raws = [], []
        for idx in selection["selected"]:
            prompt = (add_prompt(raw_condition, local[idx]["value"]) if condition.op == "add"
                      else value_prompt(raw_condition, local[idx]["value"], idx))
            raw = value_backend.generate(prompt).strip()
            value = parse_number(raw)
            if value is None:
                raise ValueError(f"value model emitted no number for chunk {ci} idx {idx}: {raw!r}")
            values.append(normalize_value(value, condition.type_id))
            raws.append(raw)
        mapped = [{"idx": ci * 12 + idx, "value": value} for idx, value in zip(selection["selected"], values)]
        edits.extend(mapped)
        chunk_reports.append({"chunk_index": ci, "chunk_size": len(occurrence_chunk),
                              "selected": selection["selected"], "selection_raw": selection["raw"],
                              "values": values, "value_raw": raws, "edits": mapped})
    del value_backend
    gc.collect(); torch.cuda.empty_cache()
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
        "selector_adapter": str(args.selector_adapter), "value_adapter": str(value_adapter),
        "chunk_outputs": chunk_reports, "edits": edits, "validation": validation,
    }
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"condition": raw_condition, "chunks": len(chunk_list),
                      "selected_count": len(edits), "validation": validation,
                      "report": str(report_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
