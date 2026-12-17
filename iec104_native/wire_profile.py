"""Fit per-scene TCP/IP header profiles from the declared training captures.

These are empirical generation domains (TTL/window/IP-ID strategy/options),
like gap profiles and point support. No evaluation/test captures are read.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scapy.all import IP, TCP, PcapReader

ROOT = Path(__file__).resolve().parents[1]


def direction_stats(path, server_port=2404):
    """Per-direction header counters for one bidirectional capture."""
    ttl = defaultdict(Counter)
    window = defaultdict(Counter)
    ids = defaultdict(list)
    syn_options = defaultdict(Counter)
    payload = defaultdict(Counter)
    push = defaultdict(lambda: [0, 0])  # [data packets, data packets with PSH]
    with PcapReader(str(path)) as reader:
        for p in reader:
            if IP not in p or TCP not in p:
                continue
            ip, tcp = p[IP], p[TCP]
            d = "server" if int(tcp.sport) == server_port else "client"
            ttl[d][int(ip.ttl)] += 1
            window[d][int(tcp.window)] += 1
            ids[d].append(int(ip.id))
            if int(tcp.flags) & 2:
                opts = []
                for o in tcp.options:
                    if len(o) > 1 and isinstance(o[1], int):
                        opts.append((o[0], o[1]))
                    else:
                        opts.append(o[0])
                syn_options[d][tuple(opts)] += 1
            if tcp.payload:
                payload[d][len(tcp.payload)] += 1
                push[d][0] += 1
                push[d][1] += bool(int(tcp.flags) & 8)
    out = {}
    for d in ("server", "client"):
        seq = ids[d]
        if len(seq) >= 3:
            diffs = np.diff(np.asarray(seq, dtype=np.int64) % 65536)
            monotonic = float(np.mean((diffs == 1) | (diffs == 0)))
        else:
            monotonic = None
        out[d] = dict(
            ttl=dict(ttl[d]), window=dict(window[d]),
            ipid_mode="monotonic" if monotonic is not None and monotonic >= 0.8 else "random",
            ipid_monotonic_fraction=monotonic,
            syn_options=[list(k) for k, v in syn_options[d].most_common(3)],
            payload_sizes=dict(payload[d]),
            push_fraction=(push[d][1] / push[d][0]) if push[d][0] else None,
        )
    return out


def scanner_stats(path):
    """Scanner-side stats for a SYN-only sender capture (SANDI scan).

    Botnet-style captures spread probes across several scanner hosts with
    different header styles; fit the most active host (the same criterion the
    evaluator scanner-aware comparison uses).
    """
    sources = Counter()
    with PcapReader(str(path)) as reader:
        for p in reader:
            if IP not in p or TCP not in p or int(p[TCP].flags) != 2:
                continue
            sources[p[IP].src] += 1
    src_ip = sources.most_common(1)[0][0] if sources else None
    ttl, window = Counter(), Counter()
    ids = []
    with PcapReader(str(path)) as reader:
        for p in reader:
            if IP not in p or TCP not in p or int(p[TCP].flags) != 2 or p[IP].src != src_ip:
                continue
            ttl[int(p[IP].ttl)] += 1
            window[int(p[TCP].window)] += 1
            ids.append(int(p[IP].id))
    monotonic = None
    if len(ids) >= 3:
        diffs = np.diff(np.asarray(ids, dtype=np.int64) % 65536)
        monotonic = float(np.mean((diffs == 1) | (diffs == 0)))
    return dict(ttl=dict(ttl), window=dict(window),
                ipid_mode="monotonic" if monotonic is not None and monotonic >= 0.8 else "random",
                ipid_monotonic_fraction=monotonic, syn_options=[], payload_sizes={}, push_fraction=None)


def fit(normal_pcap, flood_pcap, scan_pcap):
    normal = direction_stats(normal_pcap)
    flood = direction_stats(flood_pcap)
    scan = scanner_stats(scan_pcap)
    profile = dict(version="wire-profile-v1",
                   normal=normal, flood=flood, portscan=dict(scanner=scan),
                   fitted_from={str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                for p in (normal_pcap, flood_pcap, scan_pcap)},
                   note="training-side captures only; empirical header domains, not protocol rules")
    return profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=Path, default=ROOT / "reports/evaluation_v2_2026-12-08/raw_reference/normal-train_source.pcap")
    ap.add_argument("--flood", type=Path, default=ROOT / "reports/evaluation_v2_2026-12-08/raw_reference/flood-train_source.pcap")
    ap.add_argument("--scan", type=Path, default="/root/autodl-tmp/users/zln/data/sandi2024/raw_iec104/raw/iec104/attack-data/capture104-portscanattack.pcap")
    ap.add_argument("--out", type=Path, default=ROOT / "iec104_native/output/wire_profiles.json")
    a = ap.parse_args()
    profile = fit(a.normal, a.flood, a.scan)
    a.out.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps({k: (v if k != "normal" else {d: {kk: vv for kk, vv in v[d].items() if kk != "payload_sizes"} for d in v}) for k, v in profile.items()},
                     ensure_ascii=False, indent=1)[:1600])


if __name__ == "__main__":
    main()
