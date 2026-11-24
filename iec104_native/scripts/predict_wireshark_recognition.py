#!/usr/bin/env python
# coding=utf-8
"""模拟 Wireshark 的 IEC-104 dissector 选择逻辑，预测哪些包会被识别。

本脚本**按 Wireshark 源码逐行复刻**关键判定，用于在无法安装 tshark 的
环境下离线预判识别率。

复刻依据
--------

1. ``epan/dissectors/packet-iec104.c``::

       proto_reg_handoff_iec60870_104():
           dissector_add_uint_with_preference("tcp.port", IEC104_PORT,
                                              iec60870_104_handle);

   即 dissector **只挂在 TCP 2404** 上。

2. ``epan/dissectors/packet-tcp.c`` 的 ``dissect_tcp``::

       if (try_server_port &&
           dissector_try_uint_with_data(subdissector_table,
                                       tcpd->server_port, ...))
           return true;

   Wireshark 用握手推断出的 ``tcpd->server_port`` 选 dissector。
   ``tcpd->server_port`` 来自 **SYN/SYN-ACK 握手**：
   SYN 的**目的端口**就是 server 端口。

   因此：**若 SYN 由 2404 侧发起，server_port 就是临时端口，
   整条连接都不会被识别为 IEC-104。**

3. ``epan/dissectors/packet-iec104.c`` 的帧型判别::

       temp8 = tvb_get_uint8(tvb, Off + 2);
       if ((temp8 & 0x01) == 0)
           type = 0;          /* I */
       else
           type = temp8 & 0x03;

   注意 bit1 属于 N(S)，因此**不能用 ``ctrl & 0x03`` 判帧型**。

4. ``get_iec104apdu_len``：APDU 总长 = 2 + 长度字段；
   ``dissect_iec60870_104`` 要求长度字段 >= ``APDU_MIN_LEN``(4)。

用法::

    python3 iec104_native/scripts/predict_wireshark_recognition.py <pcap>
"""

from __future__ import annotations

import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

APCI_START = 0x68
APCI_LEN = 6
APDU_MIN_LEN = 4
APDU_MAX_LEN = 253
IEC104_PORT = 2404


def frame_type(ctrl: int) -> str:
    """与 Wireshark ``dissect_iec60870_104`` 一致的帧型判别。"""
    if ctrl & 0x01 == 0:
        return "I"
    return "S" if (ctrl & 0x03) == 1 else "U"


def split_apdus(raw: bytes) -> Tuple[List[bytes], bytes]:
    """与 Wireshark ``get_iec104apdu_len`` 一致的 APDU 切分。"""
    out: List[bytes] = []
    off = 0
    while off + 2 <= len(raw):
        if raw[off] != APCI_START:
            return out, raw[off:]
        declared = raw[off + 1]
        if declared < APDU_MIN_LEN or declared > APDU_MAX_LEN:
            return out, raw[off:]
        total = 2 + declared
        if off + total > len(raw):
            return out, raw[off:]
        out.append(raw[off : off + total])
        off += total
    return out, raw[off:]


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python3 predict_wireshark_recognition.py <pcap>")
        return 2
    pcap_path = Path(sys.argv[1])

    from scapy.all import IP, TCP, rdpcap

    packets = rdpcap(str(pcap_path))

    # ---- 第一遍：按 TCP 连接分组，推断 server_port -----------------------
    connections: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None
    for pkt in packets:
        if IP not in pkt or TCP not in pkt:
            continue
        ip, tcp = pkt[IP], pkt[TCP]
        if "S" in str(tcp.flags) and "A" not in str(tcp.flags):
            current = {
                "id": len(connections) + 1,
                "client": (ip.src, tcp.sport),
                "server": (ip.dst, tcp.dport),
                "packets": [],
            }
            connections.append(current)
        if current is None:
            current = {
                "id": 0,
                "client": None,
                "server": None,
                "packets": [],
            }
            connections.append(current)
        current["packets"].append(pkt)

    # ---- 第二遍：逐连接判定 ---------------------------------------------
    total_payload = 0
    recognized_payload = 0
    print(f"PCAP: {pcap_path}")
    print(f"总包数: {len(packets)}   TCP 连接数: {len(connections)}\n")

    for conn in connections:
        client = conn["client"]
        server = conn["server"]
        server_port = server[1] if server else None
        # Wireshark: tcpd->server_port 来自握手；dissector 只挂 2404。
        dissector_bound = server_port == IEC104_PORT
        syn_by = "主站" if (client and client[1] != IEC104_PORT) else "子站(2404侧)"

        print(f"--- 连接 #{conn['id']} ---")
        print(f"  client = {client[0]}:{client[1]}   server = {server[0]}:{server[1]}")
        print(f"  SYN 发起方 = {syn_by}")
        print(f"  Wireshark 推断 server_port = {server_port}")
        if dissector_bound:
            print(f"  => ✓ 挂载 iec60870_104 dissector，整条连接按 IEC-104 解码")
        else:
            print(f"  => ✗ server_port != {IEC104_PORT}，Wireshark 不会挂载 "
                  f"iec60870_104，整条连接显示为裸 TCP")

        conn_recognized = 0
        conn_payload = 0
        for pkt in conn["packets"]:
            if TCP not in pkt:
                continue
            raw = bytes(pkt[TCP].payload)
            if not raw:
                continue
            conn_payload += 1
            apdus, leftover = split_apdus(raw)
            if leftover:
                print(f"     [残留] {leftover.hex()[:32]}")
                continue
            for apdu in apdus:
                declared = apdu[1]
                if declared < APDU_MIN_LEN:
                    print(f"     [ERR] ApduLen={declared} < {APDU_MIN_LEN}")
                    continue
                ctrl = struct.unpack("<I", apdu[2:6])[0]
                ftype = frame_type(ctrl)
                if dissector_bound:
                    conn_recognized += 1
                    if ftype == "I":
                        tid = apdu[6] if len(apdu) > 6 else -1
                        print(f"     [✓] {ftype} 帧  ApduLen={declared}  TypeID={tid}")
                    else:
                        print(f"     [✓] {ftype} 帧  ApduLen={declared}")
                else:
                    print(f"     [✗] {ftype} 帧（内容合法，但不会被识别为 IEC-104）")
        total_payload += conn_payload
        recognized_payload += conn_recognized
        print(f"  小结: 带载荷包 {conn_payload}，可识别 {conn_recognized}\n")

    print("=" * 72)
    print(f"带载荷 TCP 段总数: {total_payload}")
    print(f"预期被 Wireshark 识别为 IEC-104 的 APDU: {recognized_payload}")
    rate = recognized_payload / total_payload if total_payload else 0.0
    print(f"预期识别率: {rate:.4f} ({rate * 100:.2f}%)")
    ok = recognized_payload == total_payload and total_payload > 0
    print(f"结论: {'全部可识别 ✓' if ok else '存在不可识别 ✗'}")

    out = pcap_path.with_suffix(".wireshark_prediction.json")
    out.write_text(
        __import__("json").dumps(
            {
                "pcap": str(pcap_path),
                "packets": len(packets),
                "connections": len(connections),
                "payload_segments": total_payload,
                "recognized_apdus": recognized_payload,
                "expected_rate": round(rate, 6),
                "all_recognizable": ok,
                "connection_endpoints": [
                    {
                        "id": c["id"],
                        "client": f"{c['client'][0]}:{c['client'][1]}",
                        "server": f"{c['server'][0]}:{c['server'][1]}",
                        "server_port": c["server"][1],
                        "dissector_bound": c["server"][1] == IEC104_PORT,
                    }
                    for c in connections
                    if c["client"] and c["server"]
                ],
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
