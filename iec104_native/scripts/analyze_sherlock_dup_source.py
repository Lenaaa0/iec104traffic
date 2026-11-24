#!/usr/bin/env python
# coding=utf-8
"""判断重复是「镜像口重叠」还是「仿真本身周期性」导致的。"""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/users/zln/workspace/trafficLLM")
from scapy.all import PcapReader, TCP, IP
from iec104_generation.apdu_encoder import parse_apdu

ROOT = Path("/root/autodl-tmp/users/zln/workspace/trafficLLM/datasets/sherlock/01-Basic/raw/train/pcap")

def collect(path):
    """按连接实例收集 ASDU（带时间戳和五元组）。"""
    grouped = defaultdict(list)
    with PcapReader(str(path)) as reader:
        for idx, pkt in enumerate(reader):
            if not pkt.haslayer("TCP") or not pkt.haslayer("IP"):
                continue
            tcp = pkt["TCP"]; raw = bytes(tcp.payload)
            if not raw or raw[0] != 0x68:
                continue
            try: parsed = parse_apdu(raw)
            except Exception: continue
            if parsed.warnings or parsed.total_length != len(raw):
                continue
            src, dst = pkt["IP"].src, pkt["IP"].dst
            grouped[(src, int(tcp.sport), dst, int(tcp.dport))].append(
                (float(pkt.time), idx, raw[6:], parsed.apdu_type.name)
            )
    return grouped

def instances(grouped, gap=60.0):
    out = []
    for key, evs in grouped.items():
        evs.sort(key=lambda x: (x[0], x[1]))
        times = [e[0] for e in evs]
        bounds = [0] + [i+1 for i in range(len(times)-1) if times[i+1]-times[i] > gap]
        bounds.append(len(evs))
        for i in range(len(bounds)-1):
            seg = evs[bounds[i]:bounds[i+1]]
            if seg: out.append((key, seg))
    return out

files = sorted(ROOT.glob("*.pcap"))
data = {}
for f in files:
    g = collect(f)
    data[f.name] = instances(g)
    print(f"{f.name}: 连接实例={len(data[f.name])}")

print("\n" + "=" * 95)
print("问题1：mir2 (n302) 与 mir2 (n321) —— 同一镜像口的不同交换机，能否互相解释重复？")
print("=" * 95)
n302 = data.get("switch-n302-pcap-mir2.pcap", [])
n321 = data.get("switch-n321-pcap-mir2.pcap", [])
h302 = Counter(hashlib.md5(e[2]).hexdigest() for _, seg in n302 for e in seg)
h321 = Counter(hashlib.md5(e[2]).hexdigest() for _, seg in n321 for e in seg)
inter = set(h302) & set(h321)
print(f"  n302 实例数={len(n302)}  n321 实例数={len(n321)}")
print(f"  n302 唯一ASDU={len(h302)}  n321 唯一ASDU={len(h321)}")
print(f"  共同 ASDU={len(inter)}  共同行数={sum(min(h302[x],h321[x]) for x in inter)}")
print(f"  -> mir2 之间的重复: {'高' if len(inter) > 100 else '低'}")

print("\n" + "=" * 95)
print("问题2：n302(mir2) 与 n318(mir3) —— 不同镜像口，同一台交换机")
print("=" * 95)
h318 = Counter(hashlib.md5(e[2]).hexdigest() for _, seg in data.get("switch-n318-pcap-mir3.pcap",[]) for e in seg)
inter2 = set(h302) & set(h318)
same = sum(min(h302[x], h318[x]) for x in inter2)
print(f"  n302 唯一ASDU={len(h302)}  n318 唯一ASDU={len(h318)}")
print(f"  共同 ASDU={len(inter2)}  完全相同的行数={same}")
print(f"  -> 跨镜像口重复: {'高' if same > 1000 else '低'}")

print("\n" + "=" * 95)
print("问题3：单个 PCAP 内部，不同连接实例之间是否重复？(排除镜像重叠)")
print("=" * 95)
for name, insts in data.items():
    per_inst = []
    allh = Counter()
    for key, seg in insts:
        h = Counter(hashlib.md5(e[2]).hexdigest() for e in seg)
        per_inst.append((key, len(seg), len(h)))
        allh.update(h)
    tot = sum(allh.values())
    dup_inside = tot - len(allh)
    # 跨实例重复 = 总重复 - 实例内重复
    inside = sum(n - u for _, n, u in per_inst)
    cross = dup_inside - inside
    print(f"\n  {name}")
    print(f"    实例数={len(insts)} 总ASDU行={tot} 唯一={len(allh)}")
    print(f"    实例内重复={inside}  跨实例重复={cross} ({cross/max(tot,1):.1%})")
    # 找跨实例重复最多的实例对
    hs = [(key, Counter(hashlib.md5(e[2]).hexdigest() for e in seg)) for key, seg in insts]
    best = []
    for i in range(len(hs)):
        for j in range(i+1, len(hs)):
            ov = set(hs[i][1]) & set(hs[j][1])
            if ov:
                best.append((sum(min(hs[i][1][x], hs[j][1][x]) for x in ov), hs[i][0], hs[j][0], len(ov)))
    best.sort(reverse=True)
    for cnt, k1, k2, nv in best[:5]:
        print(f"      实例 {k1[0]}:{k1[1]} <-> {k2[0]}:{k2[1]}  共同ASDU={nv} 相同行数={cnt}")

print("\n" + "=" * 95)
print("问题4：ASDU 内容本身的重复率 —— 遥测值是否周期性重复？")
print("=" * 95)
for name, insts in data.items():
    allh = Counter()
    for key, seg in insts:
        for e in seg:
            allh[hashlib.md5(e[2]).hexdigest()] += 1
    tot = sum(allh.values())
    dist = Counter(allh.values())
    print(f"\n  {name}: 总行={tot} 唯一={len(allh)} 重复率={(tot-len(allh))/tot:.1%}")
    print(f"    出现次数分布 (次数:种类数): {dict(sorted(dist.items())[:10])}")
    top = allh.most_common(3)
    print(f"    最高频出现 {top[0][1]} 次的 ASDU 占比 {top[0][1]/tot:.2%}")
