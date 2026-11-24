#!/usr/bin/env python
# coding=utf-8
"""回答：「原项目生成的字节，能否结构化为有语义的 packet？」

做法
----
1. 把模型生成的字节分别交给 **scapy** 尝试按 IP / TCP / 以太网解析，
   看它能否解出**自洽的字段**（长度自洽、校验和正确、字段值在合法范围）；
2. 与**本项目确定性编码器**产出的合法 IEC104 帧做对照，
   展示「有语义的 packet」长什么样；
3. 列出「IEC104 语义化所必需的锚点」，逐项检查原项目字节是否具备。

本模块**只做分析与对照，不做任何修复**。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scapy.all import IP, TCP, Ether, Raw  # noqa: E402
from scapy.utils import checksum  # noqa: E402

from iec104_generation.apdu_encoder import encode_asdu_i_frame  # noqa: E402
from iec104_generation.schema import AsduEvent  # noqa: E402

OUTDIR = ROOT / "output" / "trafficllm_native_gen"


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def try_parse_as_ip(data: bytes) -> Dict[str, Any]:
    """尝试按 IPv4 解析，检查长度字段与校验和是否自洽。"""
    r: Dict[str, Any] = {"parsed": False}
    try:
        p = IP(data)
    except Exception as exc:  # noqa: BLE001
        r["error"] = f"{type(exc).__name__}: {exc}"
        return r

    r["parsed"] = True
    r["version"] = p.version
    r["ihl"] = p.ihl
    r["len_field"] = p.len
    r["actual_bytes"] = len(data)
    r["proto"] = p.proto
    r["src"] = p.src
    r["dst"] = p.dst
    # 长度字段自洽：声明长度应等于实际字节数
    r["len_field_self_consistent"] = (p.len == len(data))
    # IP 头校验和
    orig_ck = p.chksum
    p2 = IP(bytes(p))
    p2.chksum = None
    p2 = IP(bytes(p2))
    r["ip_checksum_valid"] = (orig_ck == p2.chksum)
    return r


def try_parse_as_tcp(data: bytes) -> Dict[str, Any]:
    """尝试按 TCP 解析，检查长度字段与校验和是否自洽。"""
    r: Dict[str, Any] = {"parsed": False}
    try:
        p = TCP(data)
    except Exception as exc:  # noqa: BLE001
        r["error"] = f"{type(exc).__name__}: {exc}"
        return r

    r["parsed"] = True
    r["sport"] = p.sport
    r["dport"] = p.dport
    r["dataofs"] = p.dataofs
    r["flags"] = str(p.flags)
    orig_ck = p.chksum
    p2 = TCP(bytes(p))
    p2.chksum = None
    p2 = TCP(bytes(p2))
    r["tcp_checksum_valid"] = (orig_ck == p2.chksum)
    return r


def iec104_anchors(data: bytes) -> Dict[str, Any]:
    """检查 IEC104 语义化所需的锚点是否具备。"""
    return {
        "APCI 起始标识 0x68 存在": any(b == 0x68 for b in data),
        "首个 0x68 之后有合法 APDU 长度字段": None,  # 下面算
        "含 IOA 可定位性": None,
    }


def analyze_one(label: str, data: bytes) -> Dict[str, Any]:
    ip_r = try_parse_as_ip(data)
    tcp_r = try_parse_as_tcp(data)

    # IEC104 锚点检查
    has_68 = 0x68 in data
    apdu_len_ok = False
    if has_68:
        i = data.index(0x68)
        if i + 1 < len(data):
            apdu_len_ok = 4 <= data[i + 1] <= 253

    print(f"\n--- {label} ({len(data)} 字节) ---")
    print(f"  按 IP 解析 : parsed={ip_r.get('parsed')} version={ip_r.get('version')} "
          f"len字段={ip_r.get('len_field')} 实际={len(data)} "
          f"长度自洽={ip_r.get('len_field_self_consistent')} "
          f"校验和正确={ip_r.get('ip_checksum_valid')}")
    if "error" in ip_r:
        print(f"               error={ip_r['error']}")
    print(f"  按 TCP 解析: parsed={tcp_r.get('parsed')} sport={tcp_r.get('sport')} "
          f"dport={tcp_r.get('dport')} dataofs={tcp_r.get('dataofs')} "
          f"校验和正确={tcp_r.get('tcp_checksum_valid')}")
    if "error" in tcp_r:
        print(f"               error={tcp_r['error']}")
    print(f"  IEC104 锚点: 含 0x68={has_68}  长度字段合法={apdu_len_ok}")

    return {
        "label": label,
        "bytes": len(data),
        "hex_head": data[:48].hex(),
        "ip": ip_r,
        "tcp": tcp_r,
        "iec104_has_apci_start": has_68,
        "iec104_apdu_len_field_valid": apdu_len_ok,
    }


def main() -> int:
    payloads = json.loads(
        (OUTDIR / "native_generation_payloads.json").read_text(encoding="utf-8")
    )

    print("=" * 84)
    print("【1】模型生成的字节：能否被 scapy 结构化为有语义的 packet？")
    print("=" * 84)

    rows = []
    for item in payloads[:6]:
        data = extract_bytes(item["raw_output"])
        label = item["prompt"].replace("Please generate a packet of ", "").replace(" traffic.", "")
        rows.append(analyze_one(label, data))

    print("\n" + "=" * 84)
    print("【2】对照：本项目确定性编码器产出的合法 IEC104 帧（有语义的 packet）")
    print("=" * 84)
    ev = AsduEvent(type_id=13, cot=3, ca=1, ioa=1000, value=23.5, quality=0)
    frame = encode_asdu_i_frame(0, 0, ev)
    ctrl = rows_ok = analyze_one("合法 IEC104 I 帧", frame)

    print(f"\n  字节分解（这就是「有语义的 packet」该有的样子）：")
    print(f"    68        APCI 起始标识")
    print(f"    {frame[1]:02x}        APDU 长度字段 = 4(控制域) + {len(frame)-6}(ASDU) = {frame[1]}")
    ctrl_bytes = frame[2:6]
    ctrl_val = struct.unpack("<I", ctrl_bytes)[0]
    n_s = (ctrl_val >> 1) & 0x7FFF
    n_r = (ctrl_val >> 17) & 0x7FFF
    print(f"    {' '.join(f'{b:02x}' for b in ctrl_bytes)}   控制域: N(S)={n_s} N(R)={n_r}")
    print(f"    {frame[6]:02x}        TypeID = 13 (M_ME_NC_1 短浮点测量值)")
    print(f"    {frame[7]:02x}        VSQ = {frame[7]:02x} (SQ=0, 对象数=1)")
    print(f"    {frame[8]:02x}        COT = {frame[8]:02x} (bit0-5=3 自发)")
    print(f"    {frame[9]:02x}        OA  = {frame[9]} (Originator Address)")
    print(f"    {frame[10]:02x} {frame[11]:02x}   CA  = {struct.unpack('<H', frame[10:12])[0]}")
    print(f"    {' '.join(f'{b:02x}' for b in frame[12:15])}   IOA = {int.from_bytes(frame[12:15], 'little')}")
    print(f"    {' '.join(f'{b:02x}' for b in frame[15:])}    元素数据区 = 短浮点 {struct.unpack('<f', frame[15:19])[0]} + QDS {frame[19]}")

    # ---- 汇总 ----
    print("\n" + "=" * 84)
    print("【3】IEC104 语义化所需的锚点 —— 原项目字节逐项检查")
    print("=" * 84)
    all_rows = []
    for item in payloads:
        data = extract_bytes(item["raw_output"])
        label = item["prompt"].replace("Please generate a packet of ", "").replace(" traffic.", "")
        ip_r = try_parse_as_ip(data)
        has68 = 0x68 in data
        all_rows.append({
            "label": label,
            "has_apci_start_0x68": has68,
            "ip_parse_ok": ip_r.get("parsed", False),
            "ip_len_self_consistent": ip_r.get("len_field_self_consistent"),
            "ip_checksum_valid": ip_r.get("ip_checksum_valid"),
        })

    n = len(all_rows)
    stats = {
        "样本数": n,
        "含 0x68 APCI 起始标识": sum(1 for r in all_rows if r["has_apci_start_0x68"]),
        "能按 IPv4 解析": sum(1 for r in all_rows if r["ip_parse_ok"]),
        "IP 长度字段自洽": sum(1 for r in all_rows if r["ip_len_self_consistent"]),
        "IP 校验和正确": sum(1 for r in all_rows if r["ip_checksum_valid"]),
    }
    for k, v in stats.items():
        print(f"  {k:24s}: {v}/{n}")

    out = {
        "scapy_parse_samples": rows,
        "legal_iec104_control": ctrl,
        "anchor_statistics": stats,
    }
    (OUTDIR / "structurability_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nWrote {OUTDIR / 'structurability_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
