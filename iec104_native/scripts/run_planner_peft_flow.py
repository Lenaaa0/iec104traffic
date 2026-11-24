#!/usr/bin/env python
# coding=utf-8
"""用真实 Header/Payload PEFT 驱动 Planner 组流。

本脚本加载现有 PEFT checkpoint，不训练模型。它用于验证：

* Planner → Header/Payload PEFT → 状态机 → TCP Builder → PCAP；
* Header/Payload 模型失败是否被完整记录；
* 状态机仍是最终 N(S)/N(R) 的唯一来源。

默认只生成少量事件，避免对每条数千事件会话做数千次 6B 推理。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iec104_generation.session_plan import SessionPlan, SessionPlanEvent
from iec104_generation.trafficllm_backend import ChatGLM2Backend

from iec104_native.peft_providers import PeftHeaderProvider, PeftPayloadProvider
from iec104_native.scripts.build_planner_flow import (
    AssemblyReport,
    build_plan_pcap,
)
from iec104_native.time_sampler import TimeSampler


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="真实 PEFT + Planner 组流")
    parser.add_argument(
        "--header_peft",
        default=str(ROOT / "iec104_native/peft/sherlock_header"),
    )
    parser.add_argument(
        "--payload_peft",
        default=str(ROOT / "iec104_native/peft/sherlock_payload"),
    )
    parser.add_argument(
        "--model_path", default=str(ROOT / "models/chatglm2/chatglm2-6b")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-events", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument(
        "--out",
        default=str(
            ROOT / "iec104_native/output/session_planner_v1/peft_planner_flow.pcap"
        ),
    )
    parser.add_argument(
        "--report",
        default=str(
            ROOT
            / "iec104_native/output/session_planner_v1/peft_planner_flow.report.json"
        ),
    )
    return parser.parse_args()


def _sample_plan() -> SessionPlan:
    events: List[SessionPlanEvent] = [
        SessionPlanEvent(
            direction="control_to_monitor",
            frame_type="I",
            type_id=13,
            time_class="periodic",
            request_id="req_0",
            payload_source="payload_peft",
        ),
        SessionPlanEvent(
            direction="monitor_to_control",
            frame_type="S",
            time_class="response",
            response_id="req_0",
        ),
    ]
    return SessionPlan(
        session_id="peft_smoke",
        events=events,
        mode="peft_smoke",
        metadata={"planner_version": "session-planner-v1"},
    )


def main() -> int:
    args = get_args()
    header_backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=args.header_peft,
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=128,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8,
        top_p=0.8,
    )
    payload_backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=args.payload_peft,
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=128,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8,
        top_p=0.8,
    )
    header_provider = PeftHeaderProvider(
        header_backend,
        instruction_template="Please generate a packet of IEC104 traffic.",
    )
    payload_provider = PeftPayloadProvider(
        payload_backend,
        instruction_template="Please generate a packet of IEC104 traffic.",
    )

    plan = _sample_plan()
    plan = SessionPlan(
        session_id=plan.session_id,
        events=plan.events[: max(1, args.max_events)],
        mode=plan.mode,
        metadata=plan.metadata,
    )
    report = AssemblyReport()
    sampler = TimeSampler(mode="synthetic", seed=args.seed, synthetic_interval=0.01)
    try:
        packets = build_plan_pcap(
            plan,
            header=header_provider,
            payload=payload_provider,
            sampler=sampler,
            base_timestamp=1700000000.0,
            client_isn=1000,
            server_isn=5000,
            report=report,
        )
    except Exception as exc:
        result = {
            "assembly": report.to_dict(),
            "header_failures": [
                failure.to_dict() for failure in header_provider.failures
            ],
            "payload_failures": [
                failure.to_dict() for failure in payload_provider.failures
            ],
            "plan": plan.to_dict(),
            "fatal_error": str(exc),
            "pcap": None,
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if packets:
        from scapy.all import wrpcap

        wrpcap(str(out_path), packets)

    result = {
        "assembly": report.to_dict(),
        "header_failures": [
            failure.to_dict() for failure in header_provider.failures
        ],
        "payload_failures": [
            failure.to_dict() for failure in payload_provider.failures
        ],
        "plan": plan.to_dict(),
        "pcap": str(out_path),
    }
    report_path = Path(args.report)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
