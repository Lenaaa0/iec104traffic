#!/usr/bin/env python
# coding=utf-8
"""端到端生成 IEC-104 Flood（洪泛）攻击 PCAP。

链路（真实模型端到端）：
    SANDI Flood 站点点表（lab_flood 抓包解析出的 16 个重复结构）
      + 逐字段 PEFT 真实模型（ChatGLM2-6B + scene.pt 共享 LoRA，scene=1）
      -> 连接模式与条件时序调度 + 共享模型逐字段采样数值/品质
      + 语法约束（服务端->主站、单对象、cot=1 周期遥测、训练时序，或显式间隔/速率控制）
      -> 确定性 APDU/ASDU 编码 + TCP 组流 -> PCAP -> scapy 回读校验。

用法::

    python -m iec104_native.scripts.make_flood_pcap \\
        --sessions 4 --packets 600 --gap-cap 20000 \\
        --out iec104_native/output/sandi_flood/flood-4x600.pcap
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from iec104_native.shared_scene import DEFAULT_ADAPTER, DEFAULT_MODEL, generate_full, generate_sender

ROOT = Path(__file__).resolve().parents[2]
FLOOD_OUT = ROOT / "iec104_native/output/sandi_flood"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--full-session", action="store_true", help="生成双向完整会话；默认仅输出单向攻击I帧")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--packets", type=int, default=600)
    ap.add_argument("--flood-type", type=int, help="可选固定洪泛类型，必须有训练支持；不指定时按训练连接模式采样")
    ap.add_argument("--station", type=int, default=5)
    ap.add_argument("--gap-cap", type=int, default=None,
                    help="可选最大间隔（微秒）；省略时保留模型学习的时间分布")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--out", type=Path, default=FLOOD_OUT / "flood.pcap")
    args = ap.parse_args()

    generate = (lambda **kw: generate_full("flood", **kw)) if args.full_session else generate_sender
    result = generate(sessions=args.sessions, packets=args.packets,
                           out=args.out, adapter=args.adapter, model_path=args.model_path,
                           seed=args.seed, station=args.station, temperature=args.temperature,
                           gap_cap=args.gap_cap, flood_type=args.flood_type)
    print(json.dumps(dict(capture=str(args.out), budgets=result["budgets"],
                          endpoints=result["endpoints"],
                          checkpoint=result["checkpoint"], verified=result["verified"]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
