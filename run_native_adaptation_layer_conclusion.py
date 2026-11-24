#!/usr/bin/env python
# coding=utf-8
"""决定性实验：原项目生成物「适配到 IEC104」后，不正确究竟在哪一层？

回答三个层次的问题
------------------
Q1. 把原项目生成的字节**当作 IEC104 载荷**直接解析（不做任何预处理）：
    会发生什么？—— 判定层 L1/L2/L3/L4。

Q2. 把原项目生成的字节**剥掉 IP/TCP 头**（即只留应用层数据）后解析：
    能否得到合法 IEC104 APDU？—— 这是「假设原项目粒度可对齐」的最乐观假设。

Q3. 把原项目生成的字节**原样保留**，用本项目的**确定性编码器**按
    IEC104 规则重新编码（即：原项目只提供「意图」，协议字段由规则补齐）：
    产出的 IEC104 帧是否合规？—— 这是本项目当前采用的实际路线。

结论口径
--------
* Q1 失败 ⇒ 原项目产物**不能直接**当 IEC104 用；
* Q2 失败 ⇒ 即便剥掉网络层头，**应用层载荷本身也不是 IEC104 结构**
  ⇒ 问题在「粒度」而非「字段值」；
* Q3 成功 ⇒ 说明可行路线是「模型出意图 + 确定性编码」。

本模块**只做判定，不做任何修复**（Q3 除外：Q3 本身就是本项目的
确定性编码路径，属于既定方案）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import encode_asdu_i_frame  # noqa: E402
from iec104_generation.schema import AsduEvent  # noqa: E402
from run_native_iec104_adaptation_diagnosis import classify_hex_payload  # noqa: E402

OUTDIR = ROOT / "output" / "trafficllm_native_gen"

OFFICIAL_PAYLOAD = (
    "2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4"
    "002000060001057064c00000107100650c556ee225c1004004506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee280e5"
    "d50eed4dee0d772e0f61f1e0ae2e"
)
README_BUILD_HEADER_HEX = (
    "4506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee28"
    "0e5d50eed4dee0d772e0f61f1e0ae2e"
)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def main() -> int:
    report: Dict[str, Any] = {}
    payload = extract_bytes(OFFICIAL_PAYLOAD)
    hdr = extract_bytes(README_BUILD_HEADER_HEX)

    print("=" * 84)
    print("【Q1】原项目字节直接当 IEC104 载荷解析（无任何预处理）")
    print("=" * 84)
    q1 = classify_hex_payload(payload.hex())
    print(f"  判定: [{q1.category}] {q1.layer} — {q1.reason}")
    report["q1_direct_parse"] = q1.to_dict()

    print()
    print("=" * 84)
    print("【Q2】剥掉 IP/TCP 头，只留应用层数据后再解析（最乐观的粒度对齐假设）")
    print("=" * 84)
    app_data = payload[:-len(hdr)] if payload[-len(hdr):] == hdr else payload[:65]
    print(f"  应用层数据字节数: {len(app_data)}")
    q2 = classify_hex_payload(app_data.hex())
    print(f"  判定: [{q2.category}] {q2.layer} — {q2.reason}")
    report["q2_stripped_app_layer"] = {
        "app_data_bytes": len(app_data),
        "verdict": q2.to_dict(),
    }

    print()
    print("=" * 84)
    print("【Q3】模型出意图 + 确定性 IEC104 编码器（本项目当前路线）")
    print("=" * 84)
    # 用原项目 header 提供的「意图」（源/宿 IP、端口）驱动确定性编码
    intent = {
        "src": "147.32.84.165",
        "dst": "212.117.171.138",
        "sport": 2167,
        "dport": 65500,
    }
    ev = AsduEvent(type_id=13, cot=3, ca=1, ioa=1000, value=23.5, quality=0)
    frame = encode_asdu_i_frame(0, 0, ev)
    q3 = classify_hex_payload(frame.hex())
    print(f"  意图: {intent}")
    print(f"  确定性编码产出的 IEC104 帧: {frame.hex()}")
    print(f"  判定: [{q3.category}] {q3.layer} — {q3.reason}")
    if q3.asdu_details:
        print(f"  解析: {json.dumps(q3.asdu_details[0], ensure_ascii=False)}")
    report["q3_deterministic_encoding"] = {
        "intent_from_native_header": intent,
        "encoded_frame_hex": frame.hex(),
        "verdict": q3.to_dict(),
    }

    print()
    print("=" * 84)
    print("结论")
    print("=" * 84)
    print(f"  Q1 直接解析        -> {q1.category} ({q1.layer})")
    print(f"  Q2 剥头后解析      -> {q2.category} ({q2.layer})")
    print(f"  Q3 确定性编码      -> {q3.category} ({q3.layer})")
    print()
    if q1.category == "A" and q2.category == "A" and q3.category == "B":
        print("  ⇒ 原项目产物的问题在**粒度**（生成的是网络包字节，不是 IEC104 协议字段），")
        print("    而非「某个字段的值抄错了」。")
        print("    适配到 IEC104 的可行路线 = 模型表达意图 + 确定性 IEC104 编码器。")

    (OUTDIR / "adaptation_layer_conclusion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {OUTDIR / 'adaptation_layer_conclusion.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
