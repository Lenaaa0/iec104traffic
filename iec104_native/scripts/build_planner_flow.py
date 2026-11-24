"""Session Planner + Time Sampler 到双向 PCAP 的确定性组流器。

本模块不调用神经网络，用于先验证 Planner/时间轴/协议状态/TCP 之间的
职责闭环。后续 Header PEFT 和 Payload PEFT 只需替换两个明确的 provider：

* HeaderProvider：提供五元组和 APCI 候选；
* PayloadProvider：按 TypeID 提供 ASDU。

状态机仍是最终 N(S)/N(R) 的唯一来源。
"""

from __future__ import annotations

import argparse
import json
from itertools import cycle, islice
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import encode_i_frame, encode_s_frame, encode_u_frame
from iec104_generation.constants import UFrameFunction
from iec104_generation.protocol_state import ProtocolState
from iec104_generation.schema import Direction
from iec104_generation.session_plan import SessionPlan
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder

from iec104_native.session_planner import SessionPlanner, load_templates
from iec104_native.time_sampler import TimeSampler, load_timing_observations


@dataclass(frozen=True)
class HeaderCandidate:
    src: str
    dst: str
    sport: int
    dport: int
    frame_type: str


class FixedHeaderProvider:
    """为整条会话提供固定五元组；APCI 帧型服从 Planner。"""

    def __init__(self, src: str, dst: str, sport: int, dport: int) -> None:
        self.src = src
        self.dst = dst
        self.sport = sport
        self.dport = dport

    def candidate(self, frame_type: str) -> HeaderCandidate:
        return HeaderCandidate(self.src, self.dst, self.sport, self.dport, frame_type)


class Type13PayloadProvider:
    """确定性 TypeID 13 ASDU provider，仅用于无模型基线。"""

    def __init__(self, *, value: int = 23000) -> None:
        self.value = value

    def asdu(self, type_id: int) -> bytes:
        if type_id != 13:
            raise ValueError(f"基线 provider 仅支持 TypeID 13，收到 {type_id}")
        # TypeID + VSQ + COT + CA + IOA + normalized value
        return bytes([13, 0x01, 0x01]) + (1).to_bytes(2, "little") + (
            30001
        ).to_bytes(3, "little") + self.value.to_bytes(2, "little", signed=True)


@dataclass
class AssemblyReport:
    sessions: int = 0
    events: int = 0
    packets: int = 0
    startdt_inserted: int = 0
    #: keep-alive 模式下插入的 TESTFR 心跳次数。
    heartbeats_inserted: int = 0
    rejected_events: List[Dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rejected_events is None:
            self.rejected_events = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sessions": self.sessions,
            "events": self.events,
            "packets": self.packets,
            "startdt_inserted": self.startdt_inserted,
            "heartbeats_inserted": self.heartbeats_inserted,
            "rejected_events": len(self.rejected_events),
            "rejected_details": self.rejected_events[:20],
        }


def _direction(direction_name: str) -> Direction:
    if direction_name == "control_to_monitor":
        return Direction.CONTROL_TO_MONITOR
    if direction_name == "monitor_to_control":
        return Direction.MONITOR_TO_CONTROL
    raise ValueError(f"未知方向: {direction_name}")


def build_plan_pcap(
    plan: SessionPlan,
    *,
    header: Any,
    payload: Any,
    sampler: TimeSampler,
    base_timestamp: float,
    client_isn: int,
    server_isn: int,
    report: Optional[AssemblyReport] = None,
    timing_scale: float = 1.0,
    keep_alive: bool = False,
    heartbeat_interval: float = 15.0,
    packet_budget: Optional[int] = None,
) -> List[object]:
    """把一条 Session Plan 组装为双向 PCAP 包列表。

    Args:
        keep_alive: 为 ``True`` 时不发送 TCP 挥手，连接保持打开，
            并在事件之间按 ``heartbeat_interval`` 插入 TESTFR 心跳
            （U 帧）。真实变电站的 IEC-104 连接通常长期保持
            （数小时到数天），而不是几秒后就断开。
        heartbeat_interval: TESTFR 心跳间隔（秒）。
    """
    report = report or AssemblyReport()
    # Header provider 可按事件返回不同五元组；会话级 provider 则始终返回
    # 同一端点。先取第一个候选建立 TCP 端点，再校验整条会话一致性。
    first_candidate = header.candidate(plan.events[0].frame_type)
    client = TcpEndpoint(ip=first_candidate.src, port=first_candidate.sport)
    server = TcpEndpoint(ip=first_candidate.dst, port=first_candidate.dport)
    flow = TcpFlowBuilder(
        client=client,
        server=server,
        client_isn=client_isn,
        server_isn=server_isn,
        base_timestamp=base_timestamp,
    )
    flow.handshake()

    state = ProtocolState()
    state.on_startdt_act("client")
    state.on_startdt_con("server")
    act = encode_u_frame(int(UFrameFunction.STARTDT_ACT))
    con = encode_u_frame(int(UFrameFunction.STARTDT_CON))
    flow.send_data(Direction.CONTROL_TO_MONITOR, act, delay=0.0)
    flow.send_data(Direction.MONITOR_TO_CONTROL, con, delay=0.0)
    report.startdt_inserted += 1

    events = plan.events
    if packet_budget is not None:
        if keep_alive or packet_budget < 8:
            raise ValueError("精确计数需要至少8个包的完整连接")
        # One TCP record per accepted event, plus handshake, STARTDT and close.
        # Reuse the ordinary monitoring portion of the planner's template.
        normal = [e for e in events if
                  (e.direction == "monitor_to_control" and e.frame_type == "I" and e.type_id == 13)
                  or (e.direction == "control_to_monitor" and e.frame_type == "S")]
        start = next((i for i, e in enumerate(normal) if e.frame_type == "I"), None)
        if packet_budget > 8 and start is None:
            raise ValueError("模板缺少普通 TypeID 13 遥测")
        if start is not None:
            normal = normal[start:] + normal[:start]
        events = list(islice(cycle(normal), packet_budget - 8))

    classes = [event.time_class for event in events]
    relative_times, _ = sampler.sample(len(events), classes) if events else ([], None)
    relative_times = [value * timing_scale for value in relative_times]
    previous_time = 0.0

    for index, event in enumerate(events):
        direction_name = event.direction
        direction_key = "client" if direction_name == "control_to_monitor" else "server"
        delay = max(0.0, float(relative_times[index]) - previous_time)
        previous_time = float(relative_times[index])

        try:
            candidate = header.candidate(event.frame_type)
            if (
                candidate.src != first_candidate.src
                or candidate.dst != first_candidate.dst
                or candidate.sport != first_candidate.sport
                or candidate.dport != first_candidate.dport
            ):
                raise ValueError("header_endpoint_changed_within_session")
            if event.frame_type == "I":
                if event.type_id is None:
                    raise ValueError("I 帧缺少 TypeID")
                attempts = 1 if packet_budget is None else 5
                for attempt in range(attempts):
                    try:
                        asdu = payload.asdu(event.type_id)
                        break
                    except ValueError:
                        if attempt + 1 == attempts:
                            raise
                n_s = state.next_ns_for_tx(direction_key)
                n_r = state.current_nr_for_tx(direction_key)
                apdu = encode_i_frame(n_s=n_s, n_r=n_r, asdu_bytes=asdu)
                state.on_receive_i_frame(direction_key)
                state.advertise_nr("server" if direction_key == "client" else "client")
            elif event.frame_type == "S":
                n_r = state.current_nr_for_tx(direction_key)
                apdu = encode_s_frame(n_r=n_r)
                state.advertise_nr(direction_key)
            elif event.frame_type == "U":
                apdu = b""
            else:
                raise ValueError(f"未知帧型: {event.frame_type}")
        except Exception as exc:
            report.rejected_events.append(
                {"event_index": index, "reason": str(exc), "event": event.to_dict()}
            )
            if packet_budget is not None:
                raise ValueError(f"第 {index + 1} 个事件生成失败: {exc}") from exc
            continue

        flow.send_data(_direction(direction_name), apdu, delay=delay)
        report.events += 1

    if keep_alive:
        # 真实变电站的 IEC-104 连接长期保持。插入一段 TESTFR 心跳后
        # **不发送挥手**，连接保持打开状态。
        testfr_act = encode_u_frame(int(UFrameFunction.TESTFR_ACT))
        testfr_con = encode_u_frame(int(UFrameFunction.TESTFR_CON))
        flow.send_data(
            Direction.CONTROL_TO_MONITOR, testfr_act, delay=heartbeat_interval
        )
        flow.send_data(
            Direction.MONITOR_TO_CONTROL, testfr_con, delay=0.0
        )
        report.heartbeats_inserted = getattr(report, "heartbeats_inserted", 0) + 1
    else:
        flow.teardown()
    report.sessions += 1
    report.packets += len(flow.packets)
    return list(flow.packets)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Planner + TimeSampler -> PCAP")
    parser.add_argument(
        "--data_dir",
        default=str(ROOT / "iec104_native/data_sherlock_gen_v3"),
    )
    parser.add_argument(
        "--mode", choices=("bootstrap", "markov", "hybrid"), default="hybrid"
    )
    parser.add_argument(
        "--timing_mode", choices=("synthetic", "sherlock", "replay"), default="sherlock"
    )
    parser.add_argument(
        "--timing-scale",
        type=float,
        default=1.0,
        help="Sherlock/replay 时间间隔缩放；1.0 保持真实分布",
    )
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument(
        "--out",
        default=str(ROOT / "iec104_native/output/session_planner_v1/planner_flow.pcap"),
    )
    parser.add_argument(
        "--report",
        default=str(ROOT / "iec104_native/output/session_planner_v1/planner_flow.report.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    data_dir = Path(args.data_dir)
    templates = load_templates(
        data_dir / "manifest.json", data_dir, allowed_splits=("train",)
    )
    observations, timelines = load_timing_observations(data_dir, allowed_splits=("train",))
    planner = SessionPlanner(templates, seed=args.seed, mode=args.mode)
    sampler = TimeSampler(
        observations,
        timelines,
        mode=args.timing_mode,
        seed=args.seed,
        synthetic_interval=0.01,
    )
    report = AssemblyReport()
    packets: List[object] = []
    for index in range(args.count):
        plan = planner.plan(session_id=f"planner_{index:06d}")
        header = FixedHeaderProvider(
            src=f"10.10.{index % 250}.1",
            dst=f"10.20.{index % 250}.2",
            sport=50000 + index,
            dport=2404,
        )
        packets.extend(
            build_plan_pcap(
                plan,
                header=header,
                payload=Type13PayloadProvider(),
                sampler=sampler,
                base_timestamp=1700000000.0 + index * 20.0,
                client_isn=1000 + index * 10000,
                server_isn=5000 + index * 10000,
                report=report,
                timing_scale=args.timing_scale,
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from scapy.all import wrpcap

    if packets:
        wrpcap(str(out_path), packets)
    report_path = Path(args.report)
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    print(f"PCAP: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
