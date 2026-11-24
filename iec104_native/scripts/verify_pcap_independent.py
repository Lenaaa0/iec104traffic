#!/usr/bin/env python
# coding=utf-8
"""独立校验生成的 IEC-104 PCAP：**不 import 任何项目模块**。

目的：避免「用生成器自己的解析器验证生成器自己的产物」这种自证循环。
本脚本严格按 IEC 60870-5-104 §5 手写 APDU 解码，从 PCAP 文件读回字节，
独立核对帧型、N(S)/N(R)、ASDU 结构与 TCP 连接完整性。

控制域（4 字节小端 32 位整数）::

    bit0      0 = I 帧；1 = S/U 帧
    bit1..15  N(S)（I 帧）
    bit17..31 N(R)（I/S 帧）
    bit2..7   U 功能码（控制八位组 1 的 bit2..7，仅 U 帧）

帧型判别（注意：不能用 ``ctrl & 0x03``，因为 bit1 属于 N(S））::

    ctrl & 0x01 == 0  -> I 帧
    ctrl & 0x03 == 1  -> S 帧
    ctrl & 0x03 == 3  -> U 帧

APDU 总长 = 2（0x68 + 长度字段）+ 长度字段；长度字段 = 4（控制域）+ ASDU 长度。

用法::

    python3 iec104_native/scripts/verify_pcap_independent.py \\
        iec104_native/output/demo/iec104_demo.pcap
"""

from __future__ import annotations

import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

#: 控制八位组 1 的 bit2..7 取值 -> 名称（IEC 60870-5-104 表 5）。
U_OCTET_NAMES: Dict[int, str] = {
    0x07: "STARTDT_ACT",
    0x0B: "STARTDT_CON",
    0x13: "STOPDT_ACT",
    0x23: "STOPDT_CON",
    0x43: "TESTFR_ACT",
    0x83: "TESTFR_CON",
}


def frame_type(ctrl: int) -> str:
    """按标准判别帧型。

    ``bit1`` 属于 N(S) 字段，不能用于帧型判别。
    """
    if ctrl & 0x01 == 0:
        return "I"
    return "S" if (ctrl & 0x03) == 1 else "U"


def split_apdus(raw: bytes) -> Tuple[List[bytes], bytes]:
    """把一个 TCP 段的载荷切分为若干 APDU，返回 ``(apdus, leftover)``。"""
    out: List[bytes] = []
    off = 0
    while off + 2 <= len(raw):
        if raw[off] != 0x68:
            return out, raw[off:]
        declared = raw[off + 1]
        if declared < 4 or declared > 253:
            return out, raw[off:]
        total = 2 + declared
        if off + total > len(raw):
            return out, raw[off:]
        out.append(raw[off : off + total])
        off += total
    return out, raw[off:]


def decode_asdu(asdu: bytes) -> Dict[str, Any]:
    """解析 ASDU 头部（TypeID/VSQ/COT/CA/IOA）与数据区长度。

    注意：IOA 固定 3 字节，OA（源发地址）1 字节可选，本函数按
    ``TypeID(1) VSQ(1) COT(2) CA(2) IOA(3)`` 解析，即不含 OA 的常见形式。
    """
    if len(asdu) < 10:
        return {}
    return {
        "type_id": asdu[0],
        "sq": (asdu[1] >> 7) & 0x01,
        "num_objects": asdu[1] & 0x7F,
        "cot": asdu[2] & 0x3F,
        "ca": struct.unpack("<H", asdu[3:5])[0],
        "ioa": struct.unpack("<I", asdu[6:10])[0] & 0x00FFFFFF,
        "body_len": len(asdu) - 10,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python3 verify_pcap_independent.py <pcap>")
        return 2
    pcap_path = Path(sys.argv[1])

    from scapy.all import IP, TCP, rdpcap

    packets = rdpcap(str(pcap_path))
    print(f"PCAP: {pcap_path}")
    print(f"总包数: {len(packets)}")

    # 按 TCP 连接切分：每个不带 ACK 的 SYN 开启一条新连接。
    connections: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None
    for pkt in packets:
        if IP not in pkt or TCP not in pkt:
            continue
        ip, tcp = pkt[IP], pkt[TCP]
        if "S" in str(tcp.flags) and "A" not in str(tcp.flags):
            current = {
                "id": len(connections) + 1,
                "packets": [],
                "apdus": [],
                "bad_segments": 0,
                "endpoint": (ip.src, tcp.sport, ip.dst, tcp.dport),
            }
            connections.append(current)
        if current is None:
            current = {
                "id": 0,
                "packets": [],
                "apdus": [],
                "bad_segments": 0,
                "endpoint": None,
            }
            connections.append(current)
        current["packets"].append(pkt)

        raw = bytes(tcp.payload)
        if not raw:
            continue
        apdus, leftover = split_apdus(raw)
        if leftover:
            current["bad_segments"] += 1
        for apdu in apdus:
            ctrl = struct.unpack("<I", apdu[2:6])[0]
            ftype = frame_type(ctrl)
            n_s = (ctrl >> 1) & 0x7FFF if ftype == "I" else None
            n_r = (ctrl >> 17) & 0x7FFF if ftype in ("I", "S") else None
            current["apdus"].append((ftype, n_s, n_r, apdu))

    all_ns_ok = True
    all_nr_ok = True
    total_bad = 0
    type_ids: Counter = Counter()
    frame_types: Counter = Counter()

    for conn in connections:
        src, sport, dst, dport = conn["endpoint"]
        print(f"\n--- 连接 #{conn['id']}: {src}:{sport} -> {dst}:{dport} "
              f"({len(conn['packets'])} 包) ---")
        ns_by_dir: Dict[str, List[int]] = defaultdict(list)
        nr_by_dir: Dict[str, List[int]] = defaultdict(list)
        for ftype, n_s, n_r, apdu in conn["apdus"]:
            frame_types[ftype] += 1
            if ftype == "I":
                ns_by_dir[src].append(n_s)
                nr_by_dir[src].append(n_r)
                info = decode_asdu(apdu[6:])
                if info:
                    type_ids[info["type_id"]] += 1
                    print(
                        f"   I  N(S)={n_s} N(R)={n_r} | TID={info['type_id']} "
                        f"SQ={info['sq']} NUM={info['num_objects']} COT={info['cot']} "
                        f"CA={info['ca']} IOA={info['ioa']} bodylen={info['body_len']}"
                    )
                else:
                    print(f"   I  N(S)={n_s} N(R)={n_r} ASDU_SHORT")
            elif ftype == "S":
                nr_by_dir[dst].append(n_r)
                print(f"   S  N(R)={n_r}")
            else:
                print(f"   U  {U_OCTET_NAMES.get(apdu[2], f'0x{apdu[2]:02X}')}")

        for direction, values in ns_by_dir.items():
            ok = all(b > a for a, b in zip(values, values[1:]))
            all_ns_ok = all_ns_ok and ok
            print(f"   >> {direction} N(S)={values} 严格递增={ok}")
        for direction, values in nr_by_dir.items():
            if not values:
                continue
            ok = all(b >= a for a, b in zip(values, values[1:]))
            all_nr_ok = all_nr_ok and ok
            print(f"   >> {direction} N(R)={values} 单调不减={ok}")
        total_bad += conn["bad_segments"]

    print("\n" + "=" * 72)
    print(f"TCP 连接数: {len(connections)}")
    print(f"非法/残留 TCP 段: {total_bad} (应为 0)")
    print(f"所有连接 N(S) 严格递增: {all_ns_ok}")
    print(f"所有连接 N(R) 单调不减: {all_nr_ok}")
    print(f"帧型统计: {dict(frame_types)}")
    print(f"TypeID 统计: {dict(type_ids)}")

    # ---- 全局时间戳单调性 ------------------------------------------------
    # 各 session 的时间轴必须顺序累加。若用 base + index*固定间隔，
    # 后一个 session 的起点会落进前一个 session 的时间范围内部，
    # Wireshark 按时间排序后就会出现"时间戳倒流"。
    all_times = [
        float(pkt.time) for pkt in packets if IP in pkt and TCP in pkt
    ]
    inversions = [
        i
        for i in range(1, len(all_times))
        if all_times[i] < all_times[i - 1]
    ]
    time_monotonic = not inversions
    print(f"全局时间戳单调递增: {time_monotonic} (倒流点 {len(inversions)})")
    if inversions:
        for i in inversions[:5]:
            print(
                f"   >> 位置 {i}: {all_times[i-1]:.6f} -> {all_times[i]:.6f} "
                f"(回退 {all_times[i-1]-all_times[i]:.6f}s)"
            )
    if all_times:
        print(f"时间跨度: {all_times[-1]-all_times[0]:.1f}s")

    ok = total_bad == 0 and all_ns_ok and all_nr_ok and time_monotonic
    print(f"\n独立校验结论: {'通过' if ok else '未通过'}")

    out = pcap_path.with_suffix(".independent_verify.json")
    out.write_text(
        __import__("json").dumps(
            {
                "pcap": str(pcap_path),
                "packets": len(packets),
                "connections": len(connections),
                "bad_segments": total_bad,
                "ns_strictly_increasing": all_ns_ok,
                "nr_non_decreasing": all_nr_ok,
                "time_monotonic": time_monotonic,
                "time_inversions": len(inversions),
                "time_span_seconds": (
                    round(all_times[-1] - all_times[0], 6) if all_times else 0.0
                ),
                "frame_types": dict(frame_types),
                "type_ids": {str(k): v for k, v in sorted(type_ids.items())},
                "passed": ok,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"结果: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
