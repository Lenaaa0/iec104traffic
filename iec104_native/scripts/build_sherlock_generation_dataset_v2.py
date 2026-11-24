"""Sherlock IEC-104 v2 会话数据集构建器。

与历史 v2 构建器相比，本版本修复以下 P0 问题：

1. **连接实例级识别**：会话键包含来源 PCAP 和双向五元组；五元组
   在同一来源内复用时，通过连接实例序号避免错误合并。
2. **来源与时间追踪**：每个事件保留来源、时间戳、相对会话时间、
   flow_id 和 packet_index。
3. **Session 字段职责分离**：Session 目标只描述方向、帧类型、TypeID
   条件及时间间隔，不再拥有最终 N(S)/N(R) 或 ASDU hex。
4. **连接级切分**：先按完整连接实例切分，再在 split 内生成窗口。
5. **独立会话与窗口分开统计**：窗口数不会冒充独立会话数。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402
from iec104_generation.constants import SUPPORTED_TYPE_IDS  # noqa: E402

HEADER_INSTRUCTION = (
    "Please generate an IEC104 packet from {src} to {dst}, "
    "source port {sport}, destination port {dport}, protocol {proto}."
)
PAYLOAD_INSTRUCTION = (
    "Please generate the ASDU payload for IEC104 type {type_id} "
    "({type_name})."
)
SESSION_INSTRUCTION = (
    "Please generate an ordered IEC104 session event sequence for the "
    "specified bidirectional TCP connection: src={src}, dst={dst}, "
    "sport={sport}, dport={dport}. Preserve direction, frame type and "
    "protocol event relationships. Do not output TCP sequence numbers or "
    "final IEC104 send/receive sequence numbers."
)

DEFAULT_PCAPS = [
    str(ROOT / "datasets/sherlock/01-Basic/raw/train/pcap/switch-n302-pcap-mir2.pcap"),
    str(ROOT / "datasets/sherlock/01-Basic/raw/train/pcap/switch-n303-pcap-mir6.pcap"),
    str(ROOT / "datasets/sherlock/01-Basic/raw/train/pcap/switch-n318-pcap-mir3.pcap"),
    str(ROOT / "datasets/sherlock/01-Basic/raw/train/pcap/switch-n321-pcap-mir2.pcap"),
]


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sherlock IEC104 -> 连接级 v2 训练集")
    p.add_argument("--pcap", nargs="+", default=DEFAULT_PCAPS)
    p.add_argument(
        "--out_dir",
        default=str(ROOT / "iec104_native/data_sherlock_gen_v2"),
    )
    p.add_argument("--port", type=int, default=2404)
    p.add_argument("--max_packets_per_session", type=int, default=64)
    p.add_argument("--max_sessions", type=int, default=100000)
    p.add_argument("--seed", type=int, default=20261115)
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument(
        "--session-window-size",
        type=int,
        default=16,
        help="Session 事件窗口大小；0 表示每个完整会话一个窗口",
    )
    p.add_argument(
        "--session-window-stride",
        type=int,
        default=8,
        help="Session 窗口步长；必须小于窗口大小",
    )
    return p.parse_args()


@dataclass
class SessionRecord:
    """一条完整双向连接实例。"""

    source_pcap_id: str
    session_id: str
    canonical_key: Tuple[str, str, int, int]
    events: List[Dict[str, Any]]

    @property
    def start_timestamp(self) -> float:
        return float(self.events[0]["timestamp"])


def canonical_key(src: str, dst: str, sport: int, dport: int) -> Tuple[str, str, int, int]:
    if (src, sport) <= (dst, dport):
        return (src, dst, sport, dport)
    return (dst, src, dport, sport)


def flow_id(src: str, dst: str, sport: int, dport: int) -> str:
    return f"{src}:{sport}->{dst}:{dport}"


def parse_single_apdu(payload: bytes) -> Optional[Dict[str, Any]]:
    if not payload or payload[0] != 0x68:
        return None
    try:
        parsed = parse_apdu(payload)
    except Exception:
        return None
    if parsed.warnings or parsed.total_length != len(payload):
        return None
    asdu = payload[6:]
    if parsed.apdu_type.name == "I" and not asdu:
        return None
    if parsed.apdu_type.name in ("S", "U") and asdu:
        return None
    return {
        "apci": payload[:6],
        "asdu": asdu,
        "type": parsed.apdu_type.name,
        "n_s": parsed.n_s,
        "n_r": parsed.n_r,
    }


def type_name(type_id: int) -> str:
    return SUPPORTED_TYPE_IDS.get(type_id, f"TYPE_{type_id}").split(" ", 1)[-1]


def header_instruction(h: Dict[str, Any]) -> str:
    return HEADER_INSTRUCTION.format(
        src=h["src"], dst=h["dst"], sport=h["sport"], dport=h["dport"], proto=h["proto"]
    )


def payload_instruction(asdu: bytes) -> str:
    type_id = asdu[0]
    return PAYLOAD_INSTRUCTION.format(type_id=type_id, type_name=type_name(type_id))


def header_output(h: Dict[str, Any]) -> str:
    apci = bytearray(h["apci"])
    apci[1] = 0
    out = dict(h)
    out["apci"] = bytes(apci).hex()
    return str(out)


def payload_output(asdu: bytes) -> str:
    return str({"type_id": asdu[0], "asdu": asdu.hex()})


def session_event_output(event: Dict[str, Any]) -> Dict[str, Any]:
    """Session 只描述事件，不拥有最终序号或 ASDU 内容。"""
    result: Dict[str, Any] = {
        "direction": event["direction"],
        "frame_type": event["type"],
        "relative_session_time": round(float(event["relative_session_time"]), 6),
        "interarrival": round(float(event["interarrival"]), 6),
        "time_class": str(
            event.get("time_class")
            or ("response" if event["type"] == "S" else "periodic")
        ),
    }
    if event["type"] == "I":
        result["type_id"] = int(event["asdu"][0])
    return result


def session_window_output(window: List[Dict[str, Any]]) -> str:
    return json.dumps(
        [session_event_output(event) for event in window],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def split_sessions(
    sessions: List[SessionRecord], rng: random.Random, train_r: float, val_r: float
) -> Tuple[List[SessionRecord], List[SessionRecord], List[SessionRecord]]:
    order = list(range(len(sessions)))
    rng.shuffle(order)
    n = len(order)
    n_tr = int(n * train_r)
    n_va = int(n * val_r)
    return (
        [sessions[i] for i in order[:n_tr]],
        [sessions[i] for i in order[n_tr : n_tr + n_va]],
        [sessions[i] for i in order[n_tr + n_va :]],
    )


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def collect_sessions(args: argparse.Namespace) -> Tuple[List[SessionRecord], Counter]:
    from scapy.all import IP, TCP, PcapReader

    stats = Counter()
    records: List[SessionRecord] = []

    for pcap_path in args.pcap:
        path = Path(pcap_path)
        source_pcap_id = path.name
        # key: (src, dst, sport, dport)；同一来源中五元组可复用，故增加实例号。
        grouped: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = defaultdict(list)
        instance_counts: Counter = Counter()

        with PcapReader(str(path)) as reader:
            for packet_index, pkt in enumerate(reader):
                if not pkt.haslayer("TCP") or not pkt.haslayer("IP"):
                    continue
                tcp = pkt["TCP"]
                sport, dport = int(tcp.sport), int(tcp.dport)
                if args.port not in (sport, dport):
                    continue
                raw = bytes(tcp.payload)
                if not raw:
                    continue
                stats["tcp_with_payload"] += 1
                parsed = parse_single_apdu(raw)
                if parsed is None:
                    stats["skipped_invalid_or_multi"] += 1
                    continue

                src, dst = pkt["IP"].src, pkt["IP"].dst
                parsed.update(
                    {
                        "src": src,
                        "dst": dst,
                        "sport": sport,
                        "dport": dport,
                        "proto": int(pkt["IP"].proto),
                        "timestamp": float(pkt.time),
                        "packet_index": packet_index,
                    }
                )
                grouped[(src, dst, sport, dport)].append(parsed)
                stats["kept"] += 1

        # 将单向流按双向连接归组。五元组复用时通过时间间隔切出不同实例。
        by_connection: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = defaultdict(list)
        for directional_key, events in grouped.items():
            src, dst, sport, dport = directional_key
            key = canonical_key(src, dst, sport, dport)
            by_connection[key].extend(events)

        for key, all_events in by_connection.items():
            all_events.sort(key=lambda item: (float(item["timestamp"]), int(item["packet_index"])))
            # 用较大的空档识别五元组复用连接，避免把多个 TCP 连接合并。
            gaps = [
                float(all_events[i + 1]["timestamp"]) - float(all_events[i]["timestamp"])
                for i in range(len(all_events) - 1)
            ]
            split_at = 60.0
            boundaries = [0] + [i + 1 for i, gap in enumerate(gaps) if gap > split_at]
            boundaries.append(len(all_events))
            for instance_no, start in enumerate(boundaries[:-1]):
                end = boundaries[instance_no + 1]
                events = all_events[start:end]
                if not events:
                    continue
                first = events[0]
                session_start = float(first["timestamp"])
                normalized: List[Dict[str, Any]] = []
                previous_timestamp = session_start
                for event_index, event in enumerate(events):
                    timestamp = float(event["timestamp"])
                    direction = (
                        "control_to_monitor"
                        if (event["src"], event["sport"]) == (first["src"], first["sport"])
                        else "monitor_to_control"
                    )
                    normalized.append(
                        {
                            **event,
                            "direction": direction,
                            "relative_session_time": timestamp - session_start,
                            "interarrival": timestamp - previous_timestamp,
                            "time_class": (
                                "response" if parsed["type"] == "S"
                                else ("control" if parsed["type"] == "U" else "periodic")
                            ),
                            "event_index": event_index,
                            "flow_id": flow_id(
                                event["src"], event["dst"], event["sport"], event["dport"]
                            ),
                            "session_start_timestamp": session_start,
                        }
                    )
                    previous_timestamp = timestamp

                instance_counts[key] += 1
                session_id = (
                    f"{source_pcap_id}:{key[0]}:{key[2]}->{key[1]}:{key[3]}"
                    f":instance_{instance_counts[key]}"
                )
                records.append(
                    SessionRecord(
                        source_pcap_id=source_pcap_id,
                        session_id=session_id,
                        canonical_key=key,
                        events=normalized,
                    )
                )

    records.sort(key=lambda item: (item.source_pcap_id, item.session_id))
    return records, stats


def make_windows(
    session: SessionRecord, window_size: int, stride: int
) -> List[Dict[str, Any]]:
    if window_size <= 0:
        windows = [session.events]
    else:
        windows = []
        for start in range(0, len(session.events), max(stride, 1)):
            chunk = session.events[start : start + window_size]
            if not chunk:
                break
            windows.append(chunk)
            if start + window_size >= len(session.events):
                break

    output = []
    for window_id, window in enumerate(windows):
        first = window[0]
        output.append(
            {
                "instruction": SESSION_INSTRUCTION.format(
                    src=first["src"],
                    dst=first["dst"],
                    sport=first["sport"],
                    dport=first["dport"],
                ),
                "output": session_window_output(window),
                "metadata": {
                    "source_pcap_id": session.source_pcap_id,
                    "session_id": session.session_id,
                    "window_id": window_id,
                    "window_start_event_index": int(first["event_index"]),
                    "window_event_count": len(window),
                    "session_event_count": len(session.events),
                    "start_ns": 0,
                    "receive_expected_ns": 0,
                    "startdt_state": "unknown_until_control_event",
                },
            }
        )
    return output


def main() -> int:
    args = get_args()
    if args.session_window_size > 0 and args.session_window_stride <= 0:
        raise ValueError("session-window-stride 必须大于 0")
    if args.session_window_size > 0 and args.session_window_stride > args.session_window_size:
        raise ValueError("session-window-stride 不得大于 session-window-size")

    rng = random.Random(args.seed)
    sessions, stats = collect_sessions(args)
    if len(sessions) > args.max_sessions:
        sessions = sessions[: args.max_sessions]

    train_s, val_s, test_s = split_sessions(
        sessions, rng, args.train_ratio, args.val_ratio
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_stats: Dict[str, Any] = {}
    session_manifest: List[Dict[str, Any]] = []
    for name, session_groups in (
        ("train", train_s),
        ("validation", val_s),
        ("test", test_s),
    ):
        header_rows: List[Dict[str, Any]] = []
        payload_rows: List[Dict[str, Any]] = []
        session_rows: List[Dict[str, Any]] = []
        split_tuples: Counter = Counter()
        split_types: Counter = Counter()
        source_counts: Counter = Counter()

        for session in session_groups:
            source_counts[session.source_pcap_id] += 1
            session_manifest.append(
                {
                    "source_pcap_id": session.source_pcap_id,
                    "session_id": session.session_id,
                    "split": name,
                    "canonical_key": list(session.canonical_key),
                    "event_count": len(session.events),
                    "start_timestamp": session.start_timestamp,
                    "duration": float(session.events[-1]["relative_session_time"]),
                    "frame_distribution": dict(
                        Counter(event["type"] for event in session.events)
                    ),
                }
            )

            windows = make_windows(
                session, args.session_window_size, args.session_window_stride
            )
            session_rows.extend(windows)

            for event in session.events:
                h = {
                    "src": event["src"],
                    "dst": event["dst"],
                    "proto": event["proto"],
                    "sport": event["sport"],
                    "dport": event["dport"],
                    "apci": event["apci"],
                }
                header_rows.append(
                    {
                        "instruction": header_instruction(h),
                        "output": header_output(h),
                        "metadata": {
                            "source_pcap_id": session.source_pcap_id,
                            "session_id": session.session_id,
                            "flow_id": event["flow_id"],
                            "packet_index": event["packet_index"],
                            "event_index": event["event_index"],
                            "timestamp": event["timestamp"],
                            "relative_session_time": event["relative_session_time"],
                        },
                    }
                )
                split_tuples[(event["src"], event["dst"], event["sport"], event["dport"])] += 1
                if event["asdu"]:
                    # Payload PEFT 只处理 I 帧；S/U 帧没有 ASDU。
                    payload_rows.append(
                        {
                            "instruction": payload_instruction(event["asdu"]),
                            "output": payload_output(event["asdu"]),
                            "metadata": {
                                "source_pcap_id": session.source_pcap_id,
                                "session_id": session.session_id,
                                "flow_id": event["flow_id"],
                                "packet_index": event["packet_index"],
                                "event_index": event["event_index"],
                                "timestamp": event["timestamp"],
                                "relative_session_time": event["relative_session_time"],
                            },
                        }
                    )
                    split_types[event["asdu"][0]] += 1

        header_n = write_jsonl(out_dir / f"header_{name}.jsonl", header_rows)
        payload_n = write_jsonl(out_dir / f"payload_{name}.jsonl", payload_rows)
        session_n = write_jsonl(out_dir / f"session_{name}.jsonl", session_rows)
        split_stats[name] = {
            "independent_sessions": len(session_groups),
            "session_windows": session_n,
            "header": header_n,
            "payload": payload_n,
            "session": session_n,
            "unique_tuples": len(split_tuples),
            "unique_types": len(split_types),
            "type_distribution": {str(k): v for k, v in split_types.items()},
            "source_pcap_distribution": dict(source_counts),
        }
        print(
            f"{name}: sessions={len(session_groups)} windows={session_n} "
            f"header={header_n} payload={payload_n}"
        )

    all_session_ids = [session.session_id for session in sessions]
    split_ids = {
        "train": {session.session_id for session in train_s},
        "validation": {session.session_id for session in val_s},
        "test": {session.session_id for session in test_s},
    }
    manifest = {
        "version": "v2_connection_instance_event_plan_v3",
        "seed": args.seed,
        "split_strategy": "group_by_source_pcap_and_connection_instance",
        "session_schema": {
            "owns": ["direction", "frame_type", "type_id", "timing"],
            "does_not_own": ["final_n_s", "final_n_r", "asdu_hex", "tcp_seq", "tcp_ack"],
        },
        "instructions": {
            "header": HEADER_INSTRUCTION,
            "payload": PAYLOAD_INSTRUCTION,
            "session": SESSION_INSTRUCTION,
        },
        "stats": dict(stats),
        "global": {
            "independent_sessions": len(sessions),
            "source_pcap_count": len({session.source_pcap_id for session in sessions}),
            "unique_session_ids": len(set(all_session_ids)),
            "session_event_count": sum(len(session.events) for session in sessions),
        },
        "splits": split_stats,
        "session_id_overlap": {
            "train_val": len(split_ids["train"] & split_ids["validation"]),
            "train_test": len(split_ids["train"] & split_ids["test"]),
            "val_test": len(split_ids["validation"] & split_ids["test"]),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "session_manifest.json").write_text(
        json.dumps(session_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest["global"], ensure_ascii=False, indent=2))
    print("session id overlap:", manifest["session_id_overlap"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
