#!/usr/bin/env python
# coding=utf-8
"""按「连接实例」统计真实独立连接数（会话级建模的上限）。"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/users/zln/workspace/trafficLLM")
from scapy.all import PcapReader, TCP, IP
from iec104_generation.apdu_encoder import parse_apdu

ROOT = Path("/root/autodl-tmp/users/zln/workspace/trafficLLM/datasets/sherlock/01-Basic/raw")

def collect(pcap_path: Path):
    """返回 (每方向事件列表 by 五元组, 全局事件时间戳序)"""
    grouped = defaultdict(list)
    with PcapReader(str(pcap_path)) as reader:
        for idx, pkt in enumerate(reader):
            if not pkt.haslayer("TCP") or not pkt.haslayer("IP"):
                continue
            tcp = pkt["TCP"]
            raw = bytes(tcp.payload)
            if not raw or raw[0] != 0x68:
                continue
            try:
                parsed = parse_apdu(raw)
            except Exception:
                continue
            if parsed.warnings or parsed.total_length != len(raw):
                continue
            src, dst = pkt["IP"].src, pkt["IP"].dst
            sport, dport = int(tcp.sport), int(tcp.dport)
            grouped[(src, sport, dst, dport)].append(
                (float(pkt.time), idx, parsed.apdu_type.name, raw[6:])
            )
    return grouped

def instances(grouped):
    """按 60s 空档切连接实例（与训练脚本一致）。"""
    out = []
    for key, evs in grouped.items():
        evs.sort(key=lambda x: (x[0], x[1]))
        times = [e[0] for e in evs]
        gaps = [times[i+1] - times[i] for i in range(len(times)-1)]
        bounds = [0] + [i+1 for i, g in enumerate(gaps) if g > 60.0]
        bounds.append(len(evs))
        for i in range(len(bounds)-1):
            seg = evs[bounds[i]:bounds[i+1]]
            if seg:
                out.append((key, seg))
    return out

summary = {}
for split in ("train", "test"):
    all_inst = []
    for p in sorted((ROOT / split / "pcap").glob("*.pcap")):
        g = collect(p)
        inst = instances(g)
        all_inst.extend((p.name, k, s) for k, s in inst)
        print(f"{split}/{p.name}: 方向组={len(g)} 连接实例={len(inst)}")
    summary[split] = all_inst
    print(f"  >>> {split} 总连接实例 = {len(all_inst)}\n")

print("=" * 90)
# 全局：把 4 个 PCAP 一起看（同一台交换机的不同镜像）
for split in ("train", "test"):
    all_inst = summary[split]
    # 合并跨 pcap 的同五元组，再按时间切
    by_tuple = defaultdict(list)
    for pname, key, seg in all_inst:
        for e in seg:
            by_tuple[key].append(e)
    merged_inst = 0
    for key, evs in by_tuple.items():
        evs.sort(key=lambda x: (x[0], x[1]))
        times = [e[0] for e in evs]
        gaps = [times[i+1]-times[i] for i in range(len(times)-1)]
        bounds = [0] + [i+1 for i, g in enumerate(gaps) if g > 60.0]
        bounds.append(len(evs))
        merged_inst += len(bounds) - 1
    print(f"{split}: 4 个 PCAP 合并后独立连接实例 = {merged_inst}")

print("\n" + "=" * 90)
print("事件数分布（每连接实例）")
print("=" * 90)
for split in ("train", "test"):
    sizes = sorted(len(seg) for _, _, seg in summary[split])
    if not sizes:
        continue
    print(f"{split}: n={len(sizes)} min={sizes[0]} median={sizes[len(sizes)//2]} max={sizes[-1]} sum={sum(sizes)}")
