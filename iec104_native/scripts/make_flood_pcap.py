#!/usr/bin/env python
# coding=utf-8
"""端到端生成 IEC-104 Flood（洪泛）攻击 PCAP。

链路（真实模型端到端）：
    SANDI Flood 站点点表（lab_flood 抓包解析出的 16 个重复结构）
      + 逐字段 PEFT 真实模型（ChatGLM2-6B + delta.pt LoRA）
      -> 逐字段自回归采样（方向 / TypeID / COT / 公共地址 / IOA / 数值 / 品质）
      + 语法约束（服务端->主站、单对象、cot=1 周期遥测、短间隔=洪泛速率）
      -> 确定性 APDU/ASDU 编码 + TCP 组流 -> PCAP -> scapy 回读校验。

用法::

    python -m iec104_native.scripts.make_flood_pcap \\
        --sessions 4 --packets 600 --gap-cap 20000 \\
        --out iec104_native/output/sandi_flood/flood-4x600.pcap
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

from iec104_native.packet_instruction import PacketRequest
from iec104_native.sandi2.generate import write
from iec104_native.sandi_fields.generate import Generator
from iec104_native.sandi_fields.model import OUT, load

ROOT = Path(__file__).resolve().parents[2]
FLOOD_DATA = ROOT / "iec104_native/output/sandi_flood/flood.data.gz"
FLOOD_OUT = ROOT / "iec104_native/output/sandi_flood"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, default=OUT / "v2/delta.pt")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--data", type=Path, default=FLOOD_DATA)
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--packets", type=int, default=600)
    ap.add_argument("--station", type=int, default=5)
    ap.add_argument("--gap-cap", type=int, default=20000,
                    help="每条遥测最大间隔（微秒），控制洪泛速率")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--out", type=Path, default=FLOOD_OUT / "flood.pcap")
    args = ap.parse_args()

    with gzip.open(args.data, "rb") as fh:
        data = pickle.load(fh)
    layouts, groups, stats = data
    print(f"[flood] data={args.data} layouts={len(layouts)} "
          f"groups={[len(g) for g in groups]} stats={stats}", flush=True)

    model = load(args.adapter, args.model_path)
    gen = Generator(model, temperature=args.temperature, constraints="points",
                    data=data, gap_cap=args.gap_cap, single_object=True)
    request = PacketRequest(args.sessions, args.packets, "total")
    report_path = args.out.with_suffix(".report.json")
    result = write(gen, request.budgets(), args.seed, args.out, report_path,
                   "field-peft", None, args.station)
    print(json.dumps(dict(capture=str(args.out), budgets=result["budgets"],
                          endpoints=result["endpoints"],
                          stats=[s["field_sampling"] for s in result["stats"]]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
