#!/usr/bin/env python
# coding=utf-8
"""导出「原项目 TrafficLLM 生成物」的可读示例文件。

产出 ``output/trafficllm_native_gen/EXAMPLE_RAW_OUTPUT.md``：
含 Stage1/Stage2a/Stage2b 三段**未经任何清洗**的原始输出，
以及逐字节的语义标注。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "output" / "trafficllm_native_gen"

OFFICIAL_HEADER = (
    "{'src': '147.32.84.165', 'dst': '212.117.171.138', 'proto': 6, "
    "'sport': 2167, 'dport': 65500}"
)
OFFICIAL_PAYLOAD = (
    "2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4"
    "002000060001057064c00000107100650c556ee225c1004004506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee280e5"
    "d50eed4dee0d772e0f61f1e0ae2e"
)
README_HEADER_HEX = (
    "4506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee28"
    "0e5d50eed4dee0d772e0f61f1e0ae2e"
)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def hexdump(data: bytes, width: int = 16) -> str:
    lines = []
    for i in range(0, len(data), width):
        chunk = data[i:i + width]
        hexpart = " ".join(f"{b:02x}" for b in chunk)
        asciipart = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{i:08x}  {hexpart:<{width * 3}} |{asciipart}|")
    return "\n".join(lines)


def main() -> int:
    payloads = json.loads((OUTDIR / "native_generation_payloads.json").read_text(encoding="utf-8"))
    headers = json.loads((OUTDIR / "native_generation_headers.json").read_text(encoding="utf-8"))

    md: list[str] = []
    md.append("# 原项目 TrafficLLM 生成物 —— 原始输出示例\n")
    md.append("> 本文件内容全部为**模型原始输出**，未经任何清洗或修复。\n")

    md.append("\n---\n")
    md.append("## 一、原项目 README 公布的官方样例（参考基线）\n")
    md.append("### Stage2a — Header 原始输出\n")
    md.append("```python")
    md.append(OFFICIAL_HEADER)
    md.append("```\n")
    md.append("### Stage2b — Payload 原始输出（十六进制字符串）\n")
    md.append("```text")
    md.append(OFFICIAL_PAYLOAD)
    md.append("```\n")
    md.append(f"### 该 payload 的字节分解（共 {len(extract_bytes(OFFICIAL_PAYLOAD))} 字节）\n")
    data = extract_bytes(OFFICIAL_PAYLOAD)
    hdr_len = len(extract_bytes(README_HEADER_HEX))
    md.append(f"**前 {len(data) - hdr_len} 字节 = 应用层数据**（pcap 原始字节）\n")
    md.append("```text")
    md.append(hexdump(data[:len(data) - hdr_len]))
    md.append("```\n")
    md.append(f"**后 {hdr_len} 字节 = 完整 IP+TCP 头**（与 `build_header()` 输出逐字节相同）\n")
    md.append("```text")
    md.append(hexdump(data[len(data) - hdr_len:]))
    md.append("```\n")
    md.append(
        "⇒ **粒度结论：payload = 应用层数据 + 整个 IP/TCP 头。**\n"
        "它不是「协议字段的值」，而是「原始包字节」。\n"
    )

    md.append("\n---\n")
    md.append("## 二、本机实测生成物（21 条，摘录前 5 条）\n")

    for i, (p, h) in enumerate(zip(payloads[:5], headers[:5])):
        label = p["prompt"].replace("Please generate a packet of ", "").replace(" traffic.", "")
        md.append(f"\n### 示例 {i + 1}：{label}\n")
        md.append("**Stage 1 — 任务理解（instruction PEFT）**\n")
        md.append("```text")
        md.append("Malware Traffic Generation")
        md.append("```\n")
        md.append("**Stage 2a — Header 原始输出（generation-packet-header PEFT）**\n")
        md.append("```python")
        md.append(h["raw_output"])
        md.append("```\n")
        md.append("**Stage 2b — Payload 原始输出（generation-packet-payload PEFT）**\n")
        md.append("```text")
        md.append(p["raw_output"])
        md.append("```\n")

        d = extract_bytes(p["raw_output"])
        md.append(f"**字节视图（前 128 字节，共 {len(d)} 字节）**\n")
        md.append("```text")
        md.append(hexdump(d[:128]))
        md.append("```\n")

    md.append("\n---\n")
    md.append("## 三、Header 为什么全部不可用\n")
    md.append(
        "原项目 `tutorials/generation.py::generation()` 的解析方式：\n\n"
        "```python\n"
        "header = header.replace(\"'\", \"\\\"\")\n"
        "header = json.loads(header)\n"
        "```\n\n"
        "实测 21/21 输出**无法**被 `json.loads` 解析（重复键、缺引号、嵌套残缺）。\n"
        "且 `generation()` 内**无 try/except** ⇒ 原项目代码在此处直接抛 "
        "`JSONDecodeError` 崩溃。\n"
    )

    md.append("\n---\n")
    md.append("## 四、这些字节为什么「无法结构化为有语义的 packet」\n")
    md.append(
        "scapy 实测（21 条）：\n\n"
        "| 检查项 | 结果 |\n|---|---:|\n"
        "| 能按 IPv4 解析（scapy 不报错） | 21/21 |\n"
        "| **IP 长度字段自洽**（声明长度 == 实际字节数） | **0/21** |\n"
        "| **IP 校验和正确** | **0/21** |\n"
        "| 含 `0x68` APCI 起始标识 | 9/21 |\n\n"
        "scapy 的 `parsed=True` 是**假象** —— 它只按固定偏移切字段，"
        "不校验长度自洽性与校验和。\n\n"
        "对照「有语义的 packet」（本项目确定性编码器产出，20 字节）：\n\n"
        "```text\n"
        "68              APCI 起始标识\n"
        "12              APDU 长度字段 = 4(控制域) + 14(ASDU) = 18\n"
        "00 00 00 00     控制域: N(S)=0 N(R)=0\n"
        "0d              TypeID = 13 (M_ME_NC_1 短浮点测量值)\n"
        "01              VSQ = 01 (SQ=0, 对象数=1)\n"
        "03              COT = 03 (bit0-5 = 3 自发)\n"
        "00              OA  = 0 (Originator Address)\n"
        "01 00           CA  = 1\n"
        "e8 03 00        IOA = 1000\n"
        "00 00 bc 41 00  元素数据区 = 短浮点 23.5 + QDS 0\n"
        "```\n\n"
        "每一个字节的位置和值都**由协议规范唯一确定**。\n"
        "原项目字节**不具备**这种「字节位置 ⇔ 字段」的绑定关系 ⇒ "
        "既无法结构化，也无法判断「哪个字段的值错了」。\n"
    )

    out = OUTDIR / "EXAMPLE_RAW_OUTPUT.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
