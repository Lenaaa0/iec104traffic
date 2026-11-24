#!/usr/bin/env python
# coding=utf-8
"""验证 TrafficLLM 原项目 payload 的**嵌套结构**假设。

观察
----
原项目官方 README 的样例 payload::

    2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4
    002000060001057064c00000107100650c556ee225c1004
    4506010035065c8600e3d6e45677f2fd65f044ccd5c41a507e0e00640e0ac4ff20141450000e017
    bd4decefe7ae4da6fe07a20dba7cee280e5d50eed4dee0d772e0f61f1e0ae2e

其中 ``45 06`` 恰是 IPv4 头（version=4, IHL=5, protocol=6/TCP）的开头，
而 ``4506010035065c8600e3d6e45677f2fd`` 与 README 中 ``build_header()``
用 scapy 生成的 IP 头字节**完全一致**。

假设
----
模型生成的 payload = **应用层数据 + 一整个完整的 IP/TCP 包**
（训练数据来自 pcap 的字节流，截断自应用层起始处，且包含后续 IP/TCP 头）。

本脚本用**纯字节判定**（不依赖模型输出）验证该假设：
在 payload 中扫描所有可能的 IPv4 头起点，检查其后的 TCP 头是否自洽。

本模块**只做验证，不做任何修复**。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OFFICIAL_SAMPLE = (
    "2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4"
    "002000060001057064c00000107100650c556ee225c1004004506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee280e5"
    "d50eed4dee0d772e0f61f1e0ae2e"
)

# README 中 build_header() 生成的 IP+TCP 头（scapy 输出，Ethernet 已被剥掉）
README_HEADER_HEX = (
    "4506010035065c8600e3d6e45677f2fd"          # IP 头 20 字节
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee28"
    "0e5d50eed4dee0d772e0f61f1e0ae2e"
)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def scan_embedded_ipv4(data: bytes) -> List[Dict[str, Any]]:
    """扫描字节流中所有自洽的 IPv4 头候选。"""
    hits: List[Dict[str, Any]] = []
    for off in range(len(data) - 20):
        ver_ihl = data[off]
        if (ver_ihl >> 4) != 4:
            continue
        ihl = (ver_ihl & 0x0F) * 4
        if ihl < 20 or off + ihl > len(data):
            continue
        total_len = struct.unpack(">H", data[off + 2:off + 4])[0]
        proto = data[off + 9]
        src = ".".join(str(b) for b in data[off + 12:off + 16])
        dst = ".".join(str(b) for b in data[off + 16:off + 20])

        entry: Dict[str, Any] = {
            "offset": off,
            "ihl": ihl,
            "ip_total_length_field": total_len,
            "ip_protocol": proto,
            "ip_src": src,
            "ip_dst": dst,
            "tcp_sport": None,
            "tcp_dport": None,
            "tcp_header_len": None,
            "self_consistent": False,
            "note": "",
        }

        # IP 长度字段必须自洽：声明长度 + 偏移 <= 数据总长
        ip_len_ok = (off + total_len) <= len(data)

        if proto == 6 and off + ihl + 20 <= len(data):
            t = off + ihl
            entry["tcp_sport"] = struct.unpack(">H", data[t:t + 2])[0]
            entry["tcp_dport"] = struct.unpack(">H", data[t + 2:t + 4])[0]
            entry["tcp_header_len"] = (data[t + 12] >> 4) * 4
            # TCP 头长必须 >= 20
            tcp_ok = entry["tcp_header_len"] >= 20
            entry["self_consistent"] = bool(ip_len_ok and tcp_ok)
            entry["note"] = (
                f"IP长度字段自洽={ip_len_ok}, TCP头长={entry['tcp_header_len']}>=20={tcp_ok}"
            )
        else:
            entry["self_consistent"] = bool(ip_len_ok)
            entry["note"] = f"IP长度字段自洽={ip_len_ok} (proto={proto})"

        if entry["self_consistent"]:
            hits.append(entry)
    return hits


def main() -> int:
    outdir = ROOT / "output" / "trafficllm_native_gen"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("【1】官方样例：payload 内部嵌套结构验证")
    print("=" * 78)
    data = extract_bytes(OFFICIAL_SAMPLE)
    print(f"payload 总长: {len(data)} 字节")
    print(f"README build_header 生成的 IP+TCP 头长度: {len(extract_bytes(README_HEADER_HEX))} 字节")

    hits = scan_embedded_ipv4(data)
    for h in hits:
        print(f"\n  发现自洽 IPv4 头 @ offset {h['offset']}:")
        for k, v in h.items():
            if k not in ("offset",):
                print(f"    {k}: {v}")

    # 与 README header 逐字节比对
    hdr = extract_bytes(README_HEADER_HEX)
    print("\n  与 README build_header 字节比对：")
    for h in hits:
        seg = data[h["offset"]:h["offset"] + len(hdr)]
        same = seg == hdr
        print(f"    offset {h['offset']} 起 {len(hdr)} 字节 == README header ? {same}")
        if not same:
            # 找第一处不同
            for i, (a, b) in enumerate(zip(seg, hdr)):
                if a != b:
                    print(f"      首个差异 @ +{i}: 模型=0x{a:02X} README=0x{b:02X}")
                    break

    report = {"official": {"hits": hits, "total_bytes": len(data)}}

    # ---- 本地实测 ----
    print("\n" + "=" * 78)
    print("【2】本地实测：模型生成的 payload 中是否存在自洽 IPv4 头")
    print("=" * 78)
    rows = []
    for f in sorted(outdir.glob("decode_ablation_*.json")):
        name = f.stem.replace("decode_ablation_", "")
        for e in json.loads(f.read_text(encoding="utf-8")):
            d = extract_bytes(e["stage2b_payload"])
            h = scan_embedded_ipv4(d)
            rows.append({
                "strategy": name,
                "prompt": e["prompt"],
                "bytes": len(d),
                "embedded_ipv4_hits": len(h),
                "hits": h[:5],
            })
            print(f"\n[{name}] {e['prompt']} ({len(d)} 字节)")
            if not h:
                print("  未发现自洽 IPv4 头")
            for x in h[:5]:
                print(f"  @ {x['offset']}: {x['ip_src']}->{x['ip_dst']} "
                      f"proto={x['ip_protocol']} sport={x['tcp_sport']} dport={x['tcp_dport']} "
                      f"iplen={x['ip_total_length_field']} {x['note']}")

    report["measured"] = rows
    (outdir / "payload_nested_structure.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {outdir / 'payload_nested_structure.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
