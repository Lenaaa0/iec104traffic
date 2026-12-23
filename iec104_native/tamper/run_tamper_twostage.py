"""End-to-end all-channel ChatGLM2 field pipeline.

The program does NOT select the target channel and does NOT prefilter the time
window.  It parses all good analog occurrences across all channels, sends each
to the shared ChatGLM2 model (select target+time), then uses the same model for
set/add values.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, math, re
from pathlib import Path
import torch

from .build_all_channel_selection_dataset import prompt_text as target_prompt
from .build_value_minimal_dataset import prompt_text as set_prompt
from .build_value_add_dataset import prompt_text as add_prompt
from .build_selection_raw_dataset import prompt_text as time_prompt
from .pcap_channel import load_capture, write_patched_capture
from .run_tamper import read_condition_from_instruction
from .schema import normalize_value, validate_condition
from .score_selection_binary import parse_label
from .score_value_minimal import parse_number

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTRUCTION = ROOT / "iec104_native/output/tamper_v1/instruction_unified_v4"
DEFAULT_FIELD = ROOT / "iec104_native/output/tamper_v1/field_multitask_twostage_v4"


def all_occurrences(flow):
    items = [o for occs in flow.occurrences.values() for o in occs]
    items.sort(key=lambda o: (o.t_ms, o.packet_index, o.payload_offset))
    return items


def validation_generic(normal, out, all_occ, edits):
    from scapy.all import rdpcap, IP, TCP
    from iec104_native.tamper.pcap_channel import load_capture, target_samples
    from iec104_native.tamper.run_tamper import _validate_output
    normal_packets = rdpcap(str(normal)); tampered_packets = rdpcap(str(out))
    if len(normal_packets) != len(tampered_packets): raise ValueError("packet count changed")
    if any(a.time != b.time for a, b in zip(normal_packets, tampered_packets)): raise ValueError("timestamps changed")
    from scapy.layers.inet import IP as IP2, TCP as TCP2
    from iec104_generation.flow_validator import verify_ip_checksum, verify_tcp_checksum
    bad = 0
    for packet in tampered_packets:
        if IP2 not in packet or TCP2 not in packet: continue
        if not verify_ip_checksum(bytes(packet[IP2]))[0] or not verify_tcp_checksum(
                bytes(packet), packet[IP2].src, packet[IP2].dst)[0]:
            bad += 1
    tflow, _, _ = load_capture(out)
    checked = 0
    for e in edits:
        o = all_occ[int(e["idx"])]
        cand = [x for x in tflow.channel(o.ca, o.type_id, o.ioa)
                if x.packet_index == o.packet_index and x.payload_offset == o.payload_offset]
        if len(cand) != 1: raise ValueError(f"cannot locate edited occurrence {e['idx']}")
        if o.type_id in (9, 34):
            if int(round(float(cand[0].value))) != int(round(float(e["value"]))):
                raise ValueError(f"value mismatch at {e['idx']}")
        elif not math.isclose(float(cand[0].value), float(e["value"]), abs_tol=1e-3):
            raise ValueError(f"value mismatch at {e['idx']}")
        checked += 1
    return {"packet_count": len(tampered_packets), "checksum_errors": bad, "applied_edits": checked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=Path, required=True)
    ap.add_argument("--instruction"); ap.add_argument("--condition-json", type=Path)
    ap.add_argument("--instruction-adapter", type=Path, default=DEFAULT_INSTRUCTION)
    ap.add_argument("--field-adapter", type=Path, default=DEFAULT_FIELD)
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--report", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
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
    model = ChatGLM2Backend(str(args.model_path), str(args.field_adapter), pre_seq_len=128,
                            device="cuda", dtype="float16", max_new_tokens=16)
    target_samples_list, selected, reports = [], [], []
    target_prompts = ["TASK target\n" + target_prompt(raw, s) for s in samples]
    target_raws = model.generate_batch(target_prompts, batch_size=args.batch_size)
    target_samples_list = [s for s, raw_label in zip(samples, target_raws) if parse_label(raw_label) == 1]
    target_all = [s for s in samples if (s["ca"], s["type_id"], s["ioa"]) ==
                  (condition.ca, condition.type_id, condition.ioa)]
    local_by_global = {s["idx"]: i for i, s in enumerate(target_all)}
    time_prompts, time_meta = [], []
    for s in target_samples_list:
        local_idx = local_by_global.get(s["idx"])
        if local_idx is None: continue
        time_prompts.append("TASK time\n" + time_prompt(raw, {"idx": local_idx, "t_ms": s["t_ms"]}))
        time_meta.append((s, local_idx))
    time_raws = model.generate_batch(time_prompts, batch_size=args.batch_size)
    for (s, local_idx), raw_label in zip(time_meta, time_raws):
        if parse_label(raw_label) == 1:
            selected.append({**s, "local_idx": local_idx})
    value_edits = []
    value_prompts = []
    for s in selected:
        prompt = (add_prompt(raw, s["value"]) if condition.op == "add"
                  else set_prompt(raw, s["value"], s["local_idx"]))
        prompt = ("TASK add\n" if condition.op == "add" else "TASK set\n") + prompt
        value_prompts.append(prompt)
    value_raws = model.generate_batch(value_prompts, batch_size=args.batch_size)
    for s, raw_value in zip(selected, value_raws):
        value = parse_number(raw_value)
        if value is None: raise ValueError(f"no value for sample {s['idx']}: {raw_value!r}")
        value_edits.append({"idx": s["idx"], "value": normalize_value(value, condition.type_id)})
    del model; gc.collect(); torch.cuda.empty_cache()
    write_patched_capture(flow, packets, all_occ, value_edits, args.out)
    validation = validation_generic(args.normal, args.out, all_occ, value_edits)
    if hashlib.sha256(args.normal.read_bytes()).hexdigest() != normal_hash: raise ValueError("normal changed")
    report = {"instruction": args.instruction, "instruction_raw": instruction_raw, "condition": raw,
              "normal": str(args.normal.resolve()), "tampered": str(args.out.resolve()),
              "normal_sha256": normal_hash, "tampered_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
              "field_adapter": str(args.field_adapter), "candidate_count": len(all_occ), "target_selected": len(target_samples_list),
              "selected": [{"idx": s["idx"], "ca": s["ca"], "type": s["type_id"], "ioa": s["ioa"],
                            "t_ms": s["t_ms"], "value": s["value"]} for s in selected],
              "edits": value_edits, "validation": validation}
    rp = args.report or args.out.with_suffix(".report.json"); rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"candidate_count": len(all_occ), "target_selected": len(target_samples_list), "selected": len(selected),
                      "condition": raw, "validation": validation, "report": str(rp)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
