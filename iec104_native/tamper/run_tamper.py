"""End-to-end v1 pipeline: instruction -> condition -> model edits -> PCAP.

The instruction adapter emits a JSON condition.  The conditional field model
receives that condition plus the target channel's normal trajectory and emits
an edit list.  The deterministic layers only format tokens, apply the model's
edit list, serialize bytes and validate.  There is no rule-based recovery of
invalid model output.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from scapy.all import IP, TCP, rdpcap

from iec104_generation.flow_validator import verify_ip_checksum, verify_tcp_checksum
from .field_model import (MODEL_PATH, generate_format_constrained, generate_range_format_constrained,
                          generate_raw, load_model)
from .instruction_corpus import prompt as instruction_prompt
from .field_model import ROOT
from .pcap_channel import chunks, load_capture, target_samples, write_patched_capture
from .schema import (ConditionError, TrajectoryExample, parse_edit_tokens, parse_range_edit_tokens,
                     validate_condition, value_width)

ROOT = ROOT
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_FIELD = ROOT / "iec104_native/output/tamper_v1/trajectory_model/tamper_field_v1.pt"


def read_condition_from_instruction(instruction: str, adapter: Path, model_path: Path) -> tuple[dict, str]:
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(model_path), str(adapter), pre_seq_len=128, device="cuda",
                              dtype="float16", max_new_tokens=72)
    raw = backend.generate(instruction_prompt(instruction)).strip()
    backend.unload()
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    try:
        condition = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"instruction model did not emit JSON: {raw!r}") from exc
    if not isinstance(condition, dict) or condition.get("type") != "tamper":
        raise ValueError(f"instruction model did not emit a tamper condition: {raw!r}")
    return condition, raw


def _chunk_prompt(condition, occurrence_chunk):
    samples = tuple({"idx": index, "t_ms": int(occurrence.t_ms),
                     "value": _normalized(occurrence.value, condition.type_id)}
                    for index, occurrence in enumerate(occurrence_chunk))
    return TrajectoryExample(condition, samples, ()).prompt()


def _normalized(value, type_id):
    from .schema import normalize_value
    return normalize_value(float(value), type_id)


def _model_condition_edits(model, condition, normal_occurrences, mode: str, max_new_tokens: int,
                           output_format: str = "edit_list"):
    chunks_list = chunks(normal_occurrences, 24)
    all_edits = []
    chunk_reports = []
    for chunk_index, occurrence_chunk in enumerate(chunks_list):
        prompt = _chunk_prompt(condition, occurrence_chunk)
        if mode == "raw":
            generated = generate_raw(model, prompt, max_new_tokens)
        elif output_format == "range":
            generated = generate_range_format_constrained(
                model, prompt, value_width(condition.type_id), len(occurrence_chunk),
                max_new_tokens)
        else:
            generated = generate_format_constrained(model, prompt, value_width(condition.type_id),
                                                   max_new_tokens)
        try:
            if output_format == "range":
                local = parse_range_edit_tokens(generated, condition)
            else:
                local = parse_edit_tokens(generated, condition)
            error = None
        except (ConditionError, ValueError) as exc:
            local = None
            error = str(exc)
        if error:
            raise ValueError(f"invalid model output in chunk {chunk_index}: {error}")
        if any(int(edit["idx"]) >= len(occurrence_chunk) for edit in local):
            raise ValueError(f"model edit index outside chunk {chunk_index}")
        base = chunk_index * 24
        mapped = []
        for edit in local:
            mapped.append({"idx": base + int(edit["idx"]), "value": edit["new_value"]})
        all_edits.extend(mapped)
        chunk_reports.append({"chunk_index": chunk_index, "chunk_start": base,
                              "chunk_size": len(occurrence_chunk),
                              "generated_tokens": generated, "edits": local})
    return all_edits, chunk_reports


def _validate_output(normal_path: Path, tampered_path: Path, condition, normal_occurrences, expected_edits):
    normal_packets = rdpcap(str(normal_path))
    tampered_packets = rdpcap(str(tampered_path))
    if len(normal_packets) != len(tampered_packets):
        raise ValueError("packet count changed")
    if any(a.time != b.time for a, b in zip(normal_packets, tampered_packets)):
        raise ValueError("packet timestamps changed")
    checksum_errors = 0
    for packet in tampered_packets:
        if IP not in packet or TCP not in packet:
            continue
        if not verify_ip_checksum(bytes(packet[IP]))[0] or not verify_tcp_checksum(
                bytes(packet), packet[IP].src, packet[IP].dst)[0]:
            checksum_errors += 1
    if checksum_errors:
        raise ValueError(f"{checksum_errors} packet checksum(s) invalid after patch")
    tampered_flow, tampered_packets_2, _ = load_capture(tampered_path)
    tampered_occurrences = target_samples(tampered_flow, condition.ca, condition.type_id, condition.ioa)
    if len(tampered_occurrences) != len(normal_occurrences):
        raise ValueError("target occurrence count changed")
    for edit in expected_edits:
        index = int(edit["idx"])
        actual = tampered_occurrences[index].value
        expected = float(edit["value"])
        if condition.type_id in (9, 34):
            if int(round(actual)) != int(round(expected)):
                raise ValueError(f"target value mismatch at occurrence {index}")
        elif not math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-3):
            raise ValueError(f"target value mismatch at occurrence {index}: {actual} != {expected}")
    return {"packet_count": len(tampered_packets), "checksum_errors": checksum_errors,
            "target_occurrences": len(tampered_occurrences), "applied_edits": len(expected_edits)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--condition-json", type=Path)
    parser.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--field-checkpoint", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--mode", choices=("raw", "format"), default="raw")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    if bool(args.instruction) == bool(args.condition_json):
        parser.error("pass exactly one of --instruction or --condition-json")
    normal_hash = hashlib.sha256(args.normal.read_bytes()).hexdigest()
    instruction_raw = None
    if args.condition_json:
        condition_raw = json.loads(args.condition_json.read_text(encoding="utf-8"))
    else:
        condition_raw, instruction_raw = read_condition_from_instruction(
            args.instruction, args.instruction_adapter, args.model_path)
    condition = validate_condition(condition_raw)
    flow, packets, first_i = load_capture(args.normal)
    occurrences = target_samples(flow, condition.ca, condition.type_id, condition.ioa)
    model, checkpoint = load_model(args.field_checkpoint, args.model_path)
    edits, chunk_reports = _model_condition_edits(
        model, condition, occurrences, args.mode, args.max_new_tokens,
        checkpoint.get("output_format", "edit_list"))
    # Validate indexes globally before touching the PCAP.
    if any(int(edit["idx"]) >= len(occurrences) for edit in edits):
        raise ValueError("model produced a global edit index outside the target channel")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_patched_capture(flow, packets, occurrences, edits, args.out)
    validation = _validate_output(args.normal, args.out, condition, occurrences, edits)
    if hashlib.sha256(args.normal.read_bytes()).hexdigest() != normal_hash:
        raise ValueError("normal capture was modified in place")
    report = {
        "instruction": args.instruction,
        "instruction_model_raw": instruction_raw,
        "condition": condition_raw,
        "validated_condition": condition.to_dict(),
        "normal": str(args.normal.resolve()),
        "tampered": str(args.out.resolve()),
        "normal_sha256": normal_hash,
        "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "first_i_epoch": str(first_i),
        "target_occurrences": len(occurrences),
        "chunk_count": len(chunks(occurrences, 24)),
        "mode": args.mode,
        "output_format": checkpoint.get("output_format", "edit_list"),
        "field_checkpoint": checkpoint,
        "edits": edits,
        "chunk_outputs": chunk_reports,
        "validation": validation,
    }
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"normal": str(args.normal), "tampered": str(args.out),
                      "condition": condition_raw, "edits": edits,
                      "validation": validation, "report": str(report_path)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
