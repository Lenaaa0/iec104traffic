#!/usr/bin/env python
# coding=utf-8
"""分析所有 Sherlock PCAP 中的 IEC-104 真实数据量。"""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/root/autodl-tmp/users/zln/workspace/trafficLLM")
from scapy.all import PcapReader, TCP, IP
from iec104_generation.apdu_encoder import parse_apdu

ROOT = Path("/root/autodl-tmp/users/zln/workspace/trafficLLM/datasets/sherlock/01-Basic/raw")

def analyze(pcap_path: Path):
    info = {
        "path": str(pcap_path.relative_to(ROOT)),
        "total_packets": 0,
        "tcp_payload": 0,
        "iec104_ok": 0,
        "type_ids": Counter(),
        "frame_types": Counter(),
        "asdu_hash": Counter(),
        "apci_hash": Counter(),
        "tuples": Counter(),
        "first_ts": None, "last_ts": None,
        "timestamps": [],
    }
    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            info["total_packets"] += 1
            if not pkt.haslayer("TCP") or not pkt.haslayer("IP"):
                continue
            tcp = pkt["TCP"]
            raw = bytes(tcp.payload)
            if not raw:
                continue
            info["tcp_payload"] += 1
            ts = float(pkt.time)
            if info["first_ts"] is None:
                info["first_ts"] = ts
            info["last_ts"] = ts
            if raw[0] != 0x68:
                continue
            try:
                parsed = parse_apdu(raw)
            except Exception:
                continue
            if parsed.warnings or parsed.total_length != len(raw):
                continue
            info["iec104_ok"] += 1
            info["frame_types"][parsed.apdu_type.name] += 1
            asdu = raw[6:]
            if asdu:
                info["type_ids"][asdu[0]] += 1
                info["asdu_hash"][hashlib.md5(asdu).hexdigest()] += 1
            info["apci_hash"][hashlib.md5(raw[:6]).hexdigest()] += 1
            info["tuples"][(pkt["IP"].src, int(tcp.sport), pkt["IP"].dst, int(tcp.dport))] += 1
    return info

results = []
for split in ("train", "test"):
    for p in sorted((ROOT / split / "pcap").glob("*.pcap")):
        print(f"[分析中] {split}/{p.name} ...", flush=True)
        results.append(analyze(p))

print("\n" + "=" * 100)
print("PCAP 级别统计")
print("=" * 100)
for r in results:
    dur = (r["last_ts"] - r["first_ts"]) if r["first_ts"] else 0
    print(f"\n{r['path']}")
    print(f"  总包数={r['total_packets']:>8}  TCP带载荷={r['tcp_payload']:>7}  合法IEC104={r['iec104_ok']:>7}")
    print(f"  帧型: {dict(r['frame_types'])}")
    print(f"  TypeID: {dict(r['type_ids'])}")
    print(f"  唯一 ASDU 内容={len(r['asdu_hash'])}  唯一 APCI={len(r['apci_hash'])}  唯一五元组={len(r['tuples'])}")
    print(f"  时间跨度={dur:.1f}s")

print("\n" + "=" * 100)
print("跨 split 重复分析")
print("=" * 100)
train_asdu = Counter()
test_asdu = Counter()
train_by_src = {}
for r in results:
    if r["path"].startswith("train"):
        train_asdu.update(r["asdu_hash"])
        train_by_src[r["path"].split("/")[-1]] = r["asdu_hash"]
    else:
        test_asdu.update(r["asdu_hash"])

for name, h in train_by_src.items():
    print(f"  train/{name}: 唯一 ASDU={len(h)}, 重复行={sum(v-1 for v in h.values())}")

overlap = set(train_asdu) & set(test_asdu)
print(f"\n  train 唯一 ASDU 总数 = {len(train_asdu)}")
print(f"  test  唯一 ASDU 总数 = {len(test_asdu)}")
print(f"  train∩test 重复 ASDU = {len(overlap)}")
if overlap:
    print(f"  test 中属于 train 的行数 = {sum(test_asdu[h] for h in overlap)} / {sum(test_asdu.values())}")

# 同一设备名 train vs test 对比
print("\n" + "=" * 100)
print("同名设备 train/test 对比（是否同一份内容？）")
print("=" * 100)
tmap = {r["path"].split("/")[-1]: r for r in results if r["path"].startswith("train")}
smap = {r["path"].split("/")[-1]: r for r in results if r["path"].startswith("test")}
for name in sorted(set(tmap) & set(smap)):
    t, s = tmap[name], smap[name]
    inter = set(t["asdu_hash"]) & set(s["asdu_hash"])
    print(f"\n  {name}")
    print(f"    train: IEC104={t['iec104_ok']} 唯一ASDU={len(t['asdu_hash'])}")
    print(f"    test : IEC104={s['iec104_ok']} 唯一ASDU={len(s['asdu_hash'])}")
    print(f"    共同 ASDU = {len(inter)}")
    if inter:
        tc = Counter({h: t['asdu_hash'][h] for h in inter})
        sc = Counter({h: s['asdu_hash'][h] for h in inter})
        exact = sum(min(tc[h], sc[h]) for h in inter)
        print(f"    内容+次数完全一致的行数 = {exact}")
