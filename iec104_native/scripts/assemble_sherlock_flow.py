#!/usr/bin/env python
# coding=utf-8
"""把模型生成记录组流成双向 IEC-104 会话 PCAP。

协议职责：
- Header/原始记录提供候选 APCI；
- preserve 保留模型原始 APCI；
- repair 由 :class:`ProtocolState` 唯一生成最终 N(S)/N(R)；
- 确定性编码器计算 LL；
- TCP Builder 维护 Seq/Ack；
- STARTDT/STOPDT 插入和修复均写入审计记录。

模型生成的非法记录不会静默丢弃：原始记录、失败原因和 repair 动作均写入报告。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import (
    encode_i_frame,
    encode_s_frame,
    encode_u_frame,
    parse_apdu,
)
from iec104_generation.constants import UFrameFunction
from iec104_generation.protocol_state import ProtocolState, ProtocolStateError
from iec104_generation.schema import Direction
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="模型生成记录 -> 双向会话 PCAP")
    p.add_argument("--samples", required=True)
    p.add_argument(
        "--out",
        default=str(ROOT / "iec104_native/output/sherlock_gen/sherlock_flow.pcap"),
    )
    p.add_argument("--report", default=None)
    p.add_argument(
        "--sequence-mode", choices=("preserve", "repair"), default="preserve"
    )
    p.add_argument("--base-timestamp", type=float, default=1700000000.0)
    p.add_argument("--client-isn", type=int, default=1000)
    p.add_argument("--server-isn", type=int, default=5000)
    p.add_argument("--supervisory-interval", type=float, default=0.0)
    p.add_argument("--suppress-duplicate-supervisory", action="store_true")
    p.add_argument("--allow-empty-iframe", action="store_true")
    p.add_argument("--output-both", action="store_true")
    return p.parse_args()


def session_key(h: Dict[str, Any]) -> Tuple[str, str, int, int]:
    src, dst = str(h["src"]), str(h["dst"])
    sport, dport = int(h["sport"]), int(h["dport"])
    if (src, sport) <= (dst, dport):
        return (src, dst, sport, dport)
    return (dst, src, dport, sport)


def _rewrite_apci_sequence(apdu: bytes, n_s: int, n_r: int) -> bytes:
    if len(apdu) < 6 or apdu[0] != 0x68:
        return apdu
    try:
        parsed = parse_apdu(apdu)
        if parsed.apdu_type.name == "I":
            if not parsed.asdu_bytes:
                from iec104_generation.apdu_encoder import _pack_control
                from iec104_generation.constants import ApduType

                return bytes([0x68, 4]) + _pack_control(
                    ApduType.I, n_s=n_s, n_r=n_r
                )
            return encode_i_frame(n_s=n_s, n_r=n_r, asdu_bytes=parsed.asdu_bytes)
        if parsed.apdu_type.name == "S":
            return encode_s_frame(n_r=n_r)
        if parsed.apdu_type.name == "U":
            if parsed.u_function is None:
                return b""
            ctrl = int.from_bytes(apdu[2:6], "little")
            return encode_u_frame(
                function=parsed.u_function, test=bool(ctrl & (1 << 15))
            )
    except Exception:
        return b""
    return b""


def _validate_frame_apdu(
    apdu: bytes, allow_empty_iframe: bool = False
) -> Tuple[bool, str]:
    if len(apdu) < 6:
        return False, "apdu_too_short"
    if apdu[0] != 0x68:
        return False, "bad_start_byte"
    try:
        parsed = parse_apdu(apdu)
    except Exception as exc:
        return False, f"parse_error:{exc}"
    if parsed.warnings:
        return False, f"warnings:{parsed.warnings}"
    if parsed.total_length != len(apdu):
        return False, f"length_mismatch:{parsed.total_length}!={len(apdu)}"
    if apdu[1] != 4 + len(parsed.asdu_bytes):
        return False, f"bad_ll:{apdu[1]}!=4+{len(parsed.asdu_bytes)}"
    if parsed.apdu_type.name == "I":
        if not parsed.asdu_bytes and not allow_empty_iframe:
            return False, "iframe_without_asdu"
    else:
        if parsed.asdu_bytes:
            return False, f"{parsed.apdu_type.name.lower()}_frame_with_asdu"
        if len(apdu) != 6:
            return False, f"{parsed.apdu_type.name.lower()}_frame_length_not_6"
    return True, "ok"


def _u_function(apdu: bytes) -> Optional[int]:
    try:
        parsed = parse_apdu(apdu)
    except Exception:
        return None
    return parsed.u_function if parsed.apdu_type.name == "U" else None


def _record_repair(
    repairs: List[Dict[str, Any]],
    packet_id: str,
    field: str,
    original_value: Any,
    repaired_value: Any,
    reason: str,
) -> None:
    repairs.append(
        {
            "packet_id": packet_id,
            "field": field,
            "original_value": original_value,
            "repaired_value": repaired_value,
            "reason": reason,
        }
    )


def main() -> int:
    args = get_args()
    if args.output_both:
        import subprocess

        preserve_out = args.out.replace(".pcap", "_preserve.pcap")
        repair_out = args.out.replace(".pcap", "_repair.pcap")
        base = [sys.executable, str(Path(__file__).resolve()), "--samples", args.samples]
        subprocess.run(
            base + [
                "--out", preserve_out,
                "--report", preserve_out.replace(".pcap", ".report.json"),
                "--sequence-mode", "preserve",
                "--base-timestamp", str(args.base_timestamp),
            ],
            check=True,
        )
        subprocess.run(
            base + [
                "--out", repair_out,
                "--report", repair_out.replace(".pcap", ".report.json"),
                "--sequence-mode", "repair",
                "--base-timestamp", str(args.base_timestamp),
            ],
            check=True,
        )
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = json.loads(Path(args.samples).read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        header = sample.get("header")
        apdu_hex = sample.get("apdu_hex")
        packet_id = str(sample.get("packet_id", f"sample_{sample_index}"))
        if not header or not apdu_hex:
            rejected_records.append(
                {
                    "packet_id": packet_id,
                    "reason": "missing_header_or_apdu",
                    "raw_record": sample,
                }
            )
            continue
        try:
            apdu = bytes.fromhex(apdu_hex)
            parsed = parse_apdu(apdu)
        except Exception as exc:
            rejected_records.append(
                {
                    "packet_id": packet_id,
                    "reason": f"apdu_parse_error:{exc}",
                    "raw_record": sample,
                }
            )
            continue
        if parsed.warnings:
            rejected_records.append(
                {
                    "packet_id": packet_id,
                    "reason": f"apdu_warnings:{parsed.warnings}",
                    "raw_record": sample,
                }
            )
            continue
        records.append(
            {
                "packet_id": packet_id,
                "header": header,
                "apdu": apdu,
                "type": parsed.apdu_type.name,
                "n_s": parsed.n_s,
                "n_r": parsed.n_r,
                "u_function": parsed.u_function,
                "raw_record": sample,
            }
        )

    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[session_key(record["header"])].append(record)

    from scapy.all import wrpcap

    packets = []
    rejected_frames: List[Dict[str, Any]] = []
    repairs: List[Dict[str, Any]] = []
    report = {
        "total_samples": len(samples),
        "usable_records": len(records),
        "rejected_records": len(rejected_records),
        "sequence_mode": args.sequence_mode,
        "sessions": [],
    }

    for session_index, (key, session_records) in enumerate(groups.items()):
        by_dir: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
        for record in session_records:
            by_dir[(str(record["header"]["src"]), int(record["header"]["sport"]))].append(
                record
            )

        dir_ok = True
        dir_stats = []
        for direction_key, items in by_dir.items():
            seqs = [
                record["n_s"]
                for record in items
                if record["type"] == "I" and record["n_s"] is not None
            ]
            strictly_increasing = all(
                (seqs[i + 1] - seqs[i]) % 32768 == 1 for i in range(len(seqs) - 1)
            ) if len(seqs) > 1 else True
            rrs = [record["n_r"] for record in items if record["n_r"] is not None]
            nr_monotonic = all(
                (rrs[i + 1] - rrs[i]) % 32768 in (0, 1)
                for i in range(len(rrs) - 1)
            )
            if not (strictly_increasing and nr_monotonic):
                dir_ok = False
            dir_stats.append(
                {
                    "direction": f"{direction_key[0]}:{direction_key[1]}",
                    "packets": len(items),
                    "i_frames": len(seqs),
                    "ns_strictly_increasing": strictly_increasing,
                    "nr_monotonic_modulo": nr_monotonic,
                    "ns_sample": seqs[:8],
                }
            )

        session_report: Dict[str, Any] = {
            "session": list(key),
            "packets": len(session_records),
            "accepted_frames": 0,
            "startdt_inserted": False,
            "startdt_source": "not_inserted",
            "startdt_existing_act": 0,
            "startdt_existing_con": 0,
            "valid_sequence": dir_ok,
            "directions": dir_stats,
            "repairs": [],
        }
        report["sessions"].append(session_report)

        client_ip, server_ip, client_port, server_port = key
        client = TcpEndpoint(ip=client_ip, port=client_port)
        server = TcpEndpoint(ip=server_ip, port=server_port)
        flow = TcpFlowBuilder(
            client=client,
            server=server,
            client_isn=args.client_isn + session_index * 10000,
            server_isn=args.server_isn + session_index * 10000,
            base_timestamp=args.base_timestamp + session_index * 10.0,
        )
        flow.handshake()
        client_key = (client_ip, client_port)
        state = ProtocolState()

        existing_startdt_act = 0
        existing_startdt_con = 0
        for record in session_records:
            function = record["u_function"]
            if function == int(UFrameFunction.STARTDT_ACT):
                existing_startdt_act += 1
            elif function == int(UFrameFunction.STARTDT_CON):
                existing_startdt_con += 1
        session_report["startdt_existing_act"] = existing_startdt_act
        session_report["startdt_existing_con"] = existing_startdt_con

        if args.sequence_mode == "repair":
            if existing_startdt_act == 0:
                act = encode_u_frame(int(UFrameFunction.STARTDT_ACT))
                flow.send_data(Direction.CONTROL_TO_MONITOR, act, delay=0.001)
                state.on_startdt_act("client")
                session_report["startdt_inserted"] = True
                session_report["startdt_source"] = "repair_inserted_act"
                _record_repair(
                    repairs,
                    f"session_{session_index}",
                    "STARTDT_ACT",
                    None,
                    act.hex(),
                    "missing_startdt_act",
                )
            else:
                session_report["startdt_source"] = "preserved_existing_act"

            if existing_startdt_con == 0:
                con = encode_u_frame(int(UFrameFunction.STARTDT_CON))
                flow.send_data(Direction.MONITOR_TO_CONTROL, con, delay=0.001)
                state.on_startdt_con("server")
                if not session_report["startdt_inserted"]:
                    session_report["startdt_inserted"] = True
                session_report["startdt_source"] = (
                    "repair_inserted_con"
                    if existing_startdt_act
                    else "repair_inserted_act_and_con"
                )
                _record_repair(
                    repairs,
                    f"session_{session_index}",
                    "STARTDT_CON",
                    None,
                    con.hex(),
                    "missing_startdt_con",
                )
        else:
            for record in session_records:
                function = record["u_function"]
                if function == int(UFrameFunction.STARTDT_ACT):
                    state.on_startdt_act("client")
                elif function == int(UFrameFunction.STARTDT_CON):
                    state.on_startdt_con("server")

        accepted_frames = 0
        last_supervisory_nr = {"client": None, "server": None}
        duplicate_supervisory = 0

        for record in session_records:
            header = record["header"]
            direction_name = (
                "client"
                if (str(header["src"]), int(header["sport"])) == client_key
                else "server"
            )
            peer_name = "server" if direction_name == "client" else "client"
            apdu = record["apdu"]
            original_apdu = apdu.hex()

            if args.sequence_mode == "repair":
                if record["type"] == "I":
                    n_s = state.next_ns_for_tx(direction_name)
                    n_r = state.current_nr_for_tx(direction_name)
                    apdu = _rewrite_apci_sequence(apdu, n_s=n_s, n_r=n_r)
                    if original_apdu != apdu.hex():
                        _record_repair(
                            repairs,
                            record["packet_id"],
                            "APCI",
                            original_apdu,
                            apdu.hex(),
                            "sequence_state_mismatch",
                        )
                elif record["type"] == "S":
                    n_r = state.current_nr_for_tx(direction_name)
                    apdu = _rewrite_apci_sequence(apdu, n_s=0, n_r=n_r)
                    if original_apdu != apdu.hex():
                        _record_repair(
                            repairs,
                            record["packet_id"],
                            "N(R)",
                            record["n_r"],
                            n_r,
                            "sequence_state_mismatch",
                        )
                elif record["type"] == "U":
                    function = record["u_function"]
                    if function == int(UFrameFunction.STARTDT_ACT):
                        state.on_startdt_act(direction_name)
                    elif function == int(UFrameFunction.STARTDT_CON):
                        state.on_startdt_con(direction_name)
                    elif function == int(UFrameFunction.STOPDT_ACT):
                        state.on_stopdt_act(direction_name)
                    elif function == int(UFrameFunction.STOPDT_CON):
                        state.on_stopdt_con(direction_name)

            if (
                args.sequence_mode == "repair"
                and args.suppress_duplicate_supervisory
                and record["type"] == "S"
                and last_supervisory_nr[direction_name]
                == state.current_nr_for_tx(direction_name)
            ):
                duplicate_supervisory += 1
                continue

            valid, reason = _validate_frame_apdu(
                apdu, allow_empty_iframe=args.allow_empty_iframe
            )
            if not valid:
                rejected_frames.append(
                    {
                        "packet_id": record["packet_id"],
                        "session": list(key),
                        "direction": direction_name,
                        "frame_type": record["type"],
                        "reason": reason,
                        "apdu_hex": apdu.hex(),
                        "raw_record": record["raw_record"],
                    }
                )
                continue

            flow.send_data(
                Direction.CONTROL_TO_MONITOR
                if direction_name == "client"
                else Direction.MONITOR_TO_CONTROL,
                apdu,
                delay=0.001,
            )
            accepted_frames += 1

            if args.sequence_mode == "repair" and record["type"] == "I":
                state.on_receive_i_frame(direction_name)
                state.advertise_nr(peer_name)
            elif args.sequence_mode == "repair" and record["type"] == "S":
                last_supervisory_nr[direction_name] = state.current_nr_for_tx(
                    direction_name
                )

        flow.teardown()
        packets.extend(flow.packets)
        session_report["accepted_frames"] = accepted_frames
        session_report["duplicate_supervisory_suppressed"] = duplicate_supervisory
        session_report["repairs"] = [
            item for item in repairs if item["packet_id"].startswith(f"session_{session_index}")
        ]

    if packets:
        wrpcap(str(out_path), packets)

    valid_sessions = sum(1 for session in report["sessions"] if session["valid_sequence"])
    repaired_valid_sessions = len(report["sessions"]) if args.sequence_mode == "repair" else 0
    startdt_sessions = sum(1 for session in report["sessions"] if session["startdt_inserted"])
    report["rejected_records"] = rejected_records
    report["rejected_frames"] = rejected_frames
    report["repairs"] = repairs
    report["summary"] = {
        "sessions_total": len(report["sessions"]),
        "model_sequence_valid_sessions": valid_sessions,
        "repaired_sequence_valid_sessions": repaired_valid_sessions,
        "startdt_sessions": startdt_sessions,
        "duplicate_supervisory_suppressed": sum(
            session.get("duplicate_supervisory_suppressed", 0)
            for session in report["sessions"]
        ),
        "pcap_packets": len(packets),
        "rejected_records": len(rejected_records),
        "rejected_frames": len(rejected_frames),
        "repair_actions": len(repairs),
        "rejection_reasons": dict(Counter(item["reason"] for item in rejected_frames)),
        "pcap": str(out_path),
    }
    report_path = Path(args.report) if args.report else out_path.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"PCAP: {out_path}")
    print(f"报告: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
