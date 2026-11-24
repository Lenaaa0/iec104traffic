#!/usr/bin/env python
# coding=utf-8
"""IEC-104 v3 APDU 会话 -> 双向 TCP -> PCAP（P0-1）。

输入：评估产物（模型生成的 APCI 头，含 prediction 存档）
流程：模型 APCI -> 拼接器(长度回填) -> 双向会话编排(序号覆盖)
      -> TcpFlowBuilder(TCP握手/数据/挥手) -> scapy -> PCAP

用法::

    python3 iec104_native/scripts/build_pcap_v3.py \
        --eval_report iec104_native/output/eval_v3_ckpt8000.json \
        --out iec104_native/output/v3_session.pcap
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.pcap_writer import write_pcap  # noqa: E402
from iec104_generation.schema import Direction  # noqa: E402
from iec104_generation.tcp_flow_builder import (  # noqa: E402
    TcpEndpoint,
    TcpFlowBuilder,
)
from iec104_native.flow_assembler_v3 import Iec104SessionBuilder  # noqa: E402


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IEC-104 v3 会话 -> PCAP")
    p.add_argument("--eval_report", type=str,
                   default=str(ROOT / "iec104_native" / "output" / "eval_v3_ckpt8000.json"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--client_ip", type=str, default="192.168.1.10")
    p.add_argument("--server_ip", type=str, default="192.168.1.20")
    p.add_argument("--port", type=int, default=2404)
    p.add_argument("--out", type=str,
                   default=str(ROOT / "iec104_native" / "output" / "v3_session.pcap"))
    p.add_argument("--session_json", type=str,
                   default=str(ROOT / "iec104_native" / "output" / "v3_session.json"))
    return p.parse_args()


def main() -> int:
    args = get_args()
    report = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
    samples = report["samples"][: args.n]
    model_outputs = [s["prediction"] for s in samples]

    builder = Iec104SessionBuilder(seed=args.seed)
    frames = builder.build_session(model_outputs, handshake=True)
    print(f"会话帧数: {len(frames)}（握手 2 + 数据 {len(frames)-2}）")

    mix = {"I": 0, "S": 0, "U": 0}
    for f in frames:
        mix[f.frame_type.name] += 1
    print(f"帧混合: {mix}")

    client = TcpEndpoint(ip=args.client_ip, port=args.port,
                         mac="02:00:00:00:00:01")
    server = TcpEndpoint(ip=args.server_ip, port=args.port,
                         mac="02:00:00:00:00:02")
    flow = TcpFlowBuilder(client, server,
                          client_isn=1000, server_isn=5000,
                          base_timestamp=1700000000.0)
    flow.handshake()
    for f in frames:
        d = (Direction.CONTROL_TO_MONITOR
             if f.direction == "control_to_monitor"
             else Direction.MONITOR_TO_CONTROL)
        flow.send_data(d, f.apdu, delay=0.005)
    flow.teardown()

    out = write_pcap(flow.packets, Path(args.out))
    print(f"PCAP 已写入: {out}（{len(flow.packets)} 包）")

    Path(args.session_json).write_text(json.dumps({
        "source_eval_report": args.eval_report,
        "n_eval_samples": len(samples),
        "n_session_frames": len(frames),
        "frame_mix": mix,
        "frames": [
            {"direction": f.direction, "frame_type": f.frame_type.name,
             "n_s": f.n_s, "n_r": f.n_r, "source": f.source,
             "u_function": f.u_function, "apdu": f.apdu.hex()}
            for f in frames
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"会话明细已写入: {args.session_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
