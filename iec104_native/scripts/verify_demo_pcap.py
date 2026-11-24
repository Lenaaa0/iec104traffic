#!/usr/bin/env python
# coding=utf-8
"""独立校验生成的 PCAP：从文件读回字节，逐层解析并核对。

不复用组流过程，只从 PCAP 文件读回并按 IEC-104 / TCP / IP 规范解析，
用来证明「生成的 PCAP 确实是合法 IEC-104 流量」。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scapy.all import IP, TCP, rdpcap

from iec104_generation.apdu_encoder import parse_apdu
from iec104_native.asdu_validator import validate_asdu

PCAP = Path(
    sys.argv[1] if len(sys.argv) > 1
    else ROOT / "iec104_native/output/demo/iec104_demo.pcap"
)


def main() -> int:
    packets = rdpcap(str(PCAP))
    print(f"PCAP: {PCAP}")
    print(f"总包数: {len(packets)}")

    flows = Counter()
    frame_types = Counter()
    type_ids = Counter()
    asdu_ok = 0
    asdu_total = 0
    apdu_ok = 0
    apdu_total = 0
    tcp_flags = Counter()
    directions = Counter()
    ts_list = []
    rows = []

    for pkt in packets:
        if IP not in pkt or TCP not in pkt:
            continue
        ip, tcp = pkt[IP], pkt[TCP]
        flows[(ip.src, tcp.sport, ip.dst, tcp.dport)] += 1
        ts_list.append(float(pkt.time))
        flags = str(tcp.flags)
        tcp_flags[flags] += 1
        raw = bytes(tcp.payload)
        if not raw:
            continue
        apdu_total += 1
        try:
            parsed = parse_apdu(raw)
        except Exception:
            parsed = None
        if parsed is None:
            frame_types["unparsable"] += 1
            rows.append((pkt.time, ip.src, tcp.sport, ip.dst, tcp.dport, "APDU_PARSE_FAIL", raw.hex()[:60]))
            continue
        apdu_ok += 1
        ftype = parsed.apdu_type.name if hasattr(parsed, "apdu_type") else "?"
        frame_types[ftype] += 1
        asdu_bytes = getattr(parsed, "asdu_bytes", b"") or b""
        tid = "-"
        vinfo = ""
        if asdu_bytes:
            asdu_total += 1
            result = validate_asdu(asdu_bytes, strict=False)
            if result.valid:
                asdu_ok += 1
            tid = result.type_id
            type_ids[result.type_id] += 1
            vinfo = "OK" if result.valid else f"VIOL:{[v.to_dict() for v in result.violations]}"
            raw_display = asdu_bytes.hex()
        else:
            raw_display = raw.hex()
        rows.append(
            (pkt.time, ip.src, tcp.sport, ip.dst, tcp.dport, ftype, f"TID={tid} {vinfo}", raw_display)
        )

    print("\n=== TCP 五元组分布 ===")
    for key, count in flows.items():
        print(f"  {key[0]}:{key[1]} -> {key[2]}:{key[3]}   {count} 包")

    print("\n=== TCP 标志分布 ===")
    for key, count in tcp_flags.most_common():
        print(f"  {key}: {count}")

    print("\n=== IEC-104 帧型分布 ===")
    for key, count in frame_types.most_common():
        print(f"  {key}: {count}")

    print("\n=== TypeID 分布 ===")
    for key, count in sorted(type_ids.items()):
        print(f"  TypeID {key}: {count}")

    print(f"\nAPDU 解析成功: {apdu_ok}/{apdu_total}")
    print(f"ASDU 语义校验通过: {asdu_ok}/{asdu_total}")
    if ts_list:
        span = max(ts_list) - min(ts_list)
        print(f"时间跨度: {span:.3f} s")

    print("\n=== 逐包明细（前 24 条带载荷包）===")
    shown = 0
    for row in rows:
        if row[5] in ("unparsable",) or row[6].startswith("TID=-"):
            continue
        t, src, sport, dst, dport, ftype, vinfo, rawhex = row
        print(
            f"  t={t:.6f} {src}:{sport:<6} -> {dst}:{dport:<5} "
            f"{ftype:<3} {vinfo:<18} {rawhex[:56]}"
        )
        shown += 1
        if shown >= 24:
            break

    result = {
        "pcap": str(PCAP),
        "packets": len(packets),
        "apdu_parse": f"{apdu_ok}/{apdu_total}",
        "asdu_semantic": f"{asdu_ok}/{asdu_total}",
        "frame_types": dict(frame_types),
        "type_ids": {str(k): v for k, v in sorted(type_ids.items())},
        "flows": {f"{k[0]}:{k[1]}->{k[2]}:{k[3]}": v for k, v in flows.items()},
    }
    out = PCAP.with_suffix(".verify.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n校验结果: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
