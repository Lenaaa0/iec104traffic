#!/usr/bin/env python
# coding=utf-8
"""解析 TrafficLLM 原项目「payload」的真实语义边界（字节级）。

原项目 ``tutorials/generation.py`` 的产物形如::

    header = "{'src': ..., 'dst': ..., 'proto': 6, 'sport': ..., 'dport': ...}"
    payload = "2080008070002000706001000607080077a00050701e64026035700..."

本脚本对 payload 做**字节级结构剖析**，回答：
生成的到底是「IP 包」「TCP 段」「应用层 payload」还是别的什么？

判据（全部基于 IANA/RFC 字段号，不猜测）：
* 第 1 字节高 4 位 == 4 且低 4 位 >= 5  ⇒ IPv4 头（IHL>=5）
* IPv4 头的 protocol 字段（偏移 9）== 6 ⇒ TCP
* TCP 头的 data offset（偏移 13 高 4 位）⇒ TCP 头长度
* 去掉 IPv4+TCP 头之后的剩余字节 ⇒ 真正的应用层 payload

本模块**只做剖析，不做任何修复**。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# 原项目 README 中公布的官方样例产物（用于确认语义边界，与本地实测互证）
OFFICIAL_SAMPLE = (
    "2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4"
    "002000060001057064c00000107100650c556ee225c1004004506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee280e5"
    "d50eed4dee0d772e0f61f1e0ae2e"
)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def analyze(data: bytes) -> Dict[str, Any]:
    """剖析一段字节流的网络层结构。"""
    info: Dict[str, Any] = {
        "total_bytes": len(data),
        "first_bytes_hex": data[:16].hex(),
        "layer_stack": [],
        "ip_version": None,
        "ip_header_len": None,
        "ip_protocol": None,
        "ip_protocol_name": None,
        "tcp_header_len": None,
        "l4_payload_bytes": None,
        "l4_payload_head_hex": None,
        "conclusion": "",
    }

    if len(data) < 20:
        info["conclusion"] = "字节数不足 20，无法容纳 IPv4 最小头"
        return info

    # ---- IPv4 ----
    ver_ihl = data[0]
    version = ver_ihl >> 4
    ihl = (ver_ihl & 0x0F) * 4
    info["ip_version"] = version
    info["ip_header_len"] = ihl if version == 4 else None

    if version != 4 or ihl < 20 or len(data) < ihl:
        # 可能是以太网头（0x68 起始正好也是以太类型位置巧合）
        ethertype = struct.unpack(">H", data[12:14])[0] if len(data) >= 14 else None
        info["ethertype"] = ethertype
        info["conclusion"] = (
            f"首字节 0x{ver_ihl:02X}：version={version}, IHL={ihl} ⇒ "
            f"**不是 IPv4 头**。若按以太帧解读，ethertype=0x{ethertype:04X}。"
            if ethertype is not None else
            f"首字节 0x{ver_ihl:02X}：version={version}, IHL={ihl} ⇒ **不是 IPv4 头**"
        )
        return info

    info["layer_stack"].append("IPv4")
    total_len = struct.unpack(">H", data[2:4])[0]
    proto = data[9]
    src = ".".join(str(b) for b in data[12:16])
    dst = ".".join(str(b) for b in data[16:20])
    info.update({
        "ip_total_length_field": total_len,
        "ip_src": src,
        "ip_dst": dst,
        "ip_protocol": proto,
        "ip_protocol_name": {6: "TCP", 17: "UDP"}.get(proto, f"proto-{proto}"),
    })

    offset = ihl

    # ---- TCP / UDP ----
    if proto == 6 and len(data) >= offset + 20:
        info["layer_stack"].append("TCP")
        sport = struct.unpack(">H", data[offset:offset + 2])[0]
        dport = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        data_off = (data[offset + 12] >> 4) * 4
        flags = data[offset + 13]
        info.update({
            "tcp_sport": sport,
            "tcp_dport": dport,
            "tcp_header_len": data_off,
            "tcp_flags": hex(flags),
            "tcp_flag_names": _tcp_flags(flags),
        })
        offset += data_off
    elif proto == 17 and len(data) >= offset + 8:
        info["layer_stack"].append("UDP")
        sport = struct.unpack(">H", data[offset:offset + 2])[0]
        dport = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        info.update({"udp_sport": sport, "udp_dport": dport})
        offset += 8

    l4_payload = data[offset:]
    info["l4_payload_bytes"] = len(l4_payload)
    info["l4_payload_head_hex"] = l4_payload[:32].hex()

    if len(l4_payload) == 0:
        info["conclusion"] = (
            f"={'/'.join(info['layer_stack'])}，应用层 payload 为 0 字节"
        )
    else:
        info["conclusion"] = (
            f"{'/'.join(info['layer_stack'])}，其后 {len(l4_payload)} 字节为应用层 payload"
            f"（前 32 字节: {l4_payload[:32].hex()}）"
        )

    return info


def _tcp_flags(flags: int) -> List[str]:
    names = []
    for bit, name in (
        (0x01, "FIN"), (0x02, "SYN"), (0x04, "RST"), (0x08, "PSH"),
        (0x10, "ACK"), (0x20, "URG"), (0x40, "ECE"), (0x80, "CWR"),
    ):
        if flags & bit:
            names.append(name)
    return names


def main() -> int:
    outdir = ROOT / "output" / "trafficllm_native_gen"

    print("=" * 78)
    print("【1】原项目官方 README 公布的样例产物 —— 语义边界")
    print("=" * 78)
    official = analyze(extract_bytes(OFFICIAL_SAMPLE))
    print(json.dumps(official, ensure_ascii=False, indent=2))

    # ---- 本地实测 ----
    files = sorted(outdir.glob("decode_ablation_*.json"))
    rows = []
    for f in files:
        name = f.stem.replace("decode_ablation_", "")
        entries = json.loads(f.read_text(encoding="utf-8"))
        for e in entries:
            data = extract_bytes(e["stage2b_payload"])
            a = analyze(data)
            a.update({
                "strategy": name,
                "prompt": e["prompt"],
                "payload_char_len": len(e["stage2b_payload"]),
            })
            rows.append(a)
            print(f"\n[{name}] {e['prompt']}  ({len(data)} 字节)")
            print(f"  结论: {a['conclusion']}")
            if a["ip_version"] == 4:
                print(f"  IPv4: {a.get('ip_src')} -> {a.get('ip_dst')} "
                      f"proto={a.get('ip_protocol_name')} "
                      f"ip_total_len_field={a.get('ip_total_length_field')} "
                      f"(实际字节 {len(data)})")

    out = {
        "official_sample": official,
        "measured": rows,
    }
    (outdir / "payload_semantic_boundary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {outdir / 'payload_semantic_boundary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
