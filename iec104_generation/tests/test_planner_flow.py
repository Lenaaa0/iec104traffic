"""Planner + TimeSampler + 状态机 + TCP Builder 组流测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "iec104_native/scripts/build_planner_flow.py"
SPEC = importlib.util.spec_from_file_location("build_planner_flow", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

from iec104_generation.session_plan import SessionPlan, SessionPlanEvent
from iec104_native.time_sampler import TimeSampler


def _plan() -> SessionPlan:
    return SessionPlan(
        session_id="test",
        events=[
            SessionPlanEvent(
                direction="control_to_monitor",
                frame_type="I",
                type_id=13,
                time_class="periodic",
                request_id="r0",
            ),
            SessionPlanEvent(
                direction="monitor_to_control",
                frame_type="S",
                time_class="response",
                response_id="r0",
            ),
            SessionPlanEvent(
                direction="control_to_monitor",
                frame_type="I",
                type_id=13,
                time_class="periodic",
                request_id="r1",
            ),
        ],
        mode="test",
    )


def test_planner_flow_builds_bidirectional_tcp_session() -> None:
    report = MODULE.AssemblyReport()
    packets = MODULE.build_plan_pcap(
        _plan(),
        header=MODULE.FixedHeaderProvider("10.0.0.1", "10.0.0.2", 5000, 2404),
        payload=MODULE.Type13PayloadProvider(),
        sampler=TimeSampler(mode="synthetic", seed=1, synthetic_interval=0.01),
        base_timestamp=1700000000.0,
        client_isn=1000,
        server_isn=5000,
        report=report,
    )
    assert report.sessions == 1
    assert report.events == 3
    assert report.rejected_events == []
    assert report.startdt_inserted == 1
    # 3 TCP handshake + 2 STARTDT + 3 events + 3 teardown
    assert len(packets) == 3 + 2 + 3 + 3

    directions = {packet["IP"].src for packet in packets if packet.haslayer("TCP")}
    assert directions == {"10.0.0.1", "10.0.0.2"}


def test_planner_flow_rejects_invalid_type_id_event() -> None:
    plan = SessionPlan(
        session_id="bad",
        events=[
            SessionPlanEvent(
                direction="control_to_monitor",
                frame_type="I",
                type_id=13,
            )
        ],
    )
    # 模拟 provider 不支持 TypeID 13 以外的类型。
    class UnsupportedPayload:
        def asdu(self, type_id: int) -> bytes:
            raise ValueError(f"unsupported {type_id}")

    report = MODULE.AssemblyReport()
    MODULE.build_plan_pcap(
        plan,
        header=MODULE.FixedHeaderProvider("10.0.0.1", "10.0.0.2", 5000, 2404),
        payload=UnsupportedPayload(),
        sampler=TimeSampler(mode="synthetic", seed=1),
        base_timestamp=1700000000.0,
        client_isn=1000,
        server_isn=5000,
        report=report,
    )
    assert report.events == 0
    assert len(report.rejected_events) == 1
