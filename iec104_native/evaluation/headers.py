"""Header-level wire realism: TCP/IP header statistics and comparisons.

A supplementary axis for the frozen cohort evaluator. Header fields are not
part of the frozen v2 classifier features; this module reports descriptive
distances only. Distributions are fitted/compared per direction.
"""
from collections import Counter, defaultdict

import numpy as np
from scapy.all import IP, TCP, PcapReader
from scipy.stats import ks_2samp

from .fidelity import js


def header_stats(path, server_port=2404, syn_only=False, source_ip=None):
    """Per-direction TCP/IP header statistics for one capture.

    syn_only keeps only SYN packets (scanner-side audits of sender-only
    captures, where responses would otherwise pollute the direction bucket).
    """
    ttl = defaultdict(Counter)
    window = defaultdict(Counter)
    ids = defaultdict(list)
    syn_options = defaultdict(Counter)
    payload = defaultdict(Counter)
    push = defaultdict(lambda: [0, 0])
    with PcapReader(str(path)) as reader:
        for p in reader:
            if IP not in p or TCP not in p:
                continue
            if syn_only and int(p[TCP].flags) != 2:
                continue
            ip, tcp = p[IP], p[TCP]
            if source_ip is not None and ip.src != source_ip:
                continue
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
        if not ids[d]:
            continue
        seq = ids[d]
        if len(seq) >= 3:
            diffs = np.diff(np.asarray(seq, dtype=np.int64) % 65536)
            monotonic = float(np.mean((diffs == 1) | (diffs == 0)))
        else:
            monotonic = None
        out[d] = dict(ttl=dict(ttl[d]), window=dict(window[d]),
                      ipid_monotonic_fraction=monotonic,
                      syn_options=dict(syn_options[d]),
                      payload_sizes=dict(payload[d]),
                      push_fraction=(push[d][1] / push[d][0]) if push[d][0] else None)
    return out


def _compare_dist(a, b):
    if not a or not b:
        return None
    keys = sorted(set(a) | set(b))
    if len(keys) < 2:
        if len(keys) == 1:
            k = keys[0]
            return 0.0 if a.get(k, 0) and b.get(k, 0) else 1.0
        return None
    left = np.repeat(keys, [a.get(k, 0) for k in keys])
    right = np.repeat(keys, [b.get(k, 0) for k in keys])
    return float(ks_2samp(left, right).statistic)


def _dominant_syn_source(path):
    """Most frequent SYN source IP of a capture; None when ambiguous/empty."""
    from collections import Counter
    counts = Counter()
    with PcapReader(str(path)) as reader:
        for p in reader:
            if IP in p and TCP in p and int(p[TCP].flags) == 2:
                counts[p[IP].src] += 1
    if not counts:
        return None
    top, n = counts.most_common(1)[0]
    # Botnet-style captures spread probes across several scanner hosts with no
    # dominant share. Compare the synthetic scanner against the most active
    # real scanner instead of the polluted union.
    return top


def compare_headers(real_path, synthetic_path, server_port=2404, syn_only=False,
                    dominant_source=False):
    source = _dominant_syn_source(real_path) if dominant_source else None
    # Filter only the real capture: the synthetic scanner uses its own source
    # address by design and would otherwise be filtered away.
    r = header_stats(real_path, server_port, syn_only, source)
    s = header_stats(synthetic_path, server_port, syn_only, None)
    rows = []
    for d in sorted(set(r) | set(s)):
        rv, sv = r.get(d), s.get(d)
        if rv is None or sv is None:
            rows.append(dict(direction=d, status="missing_side"))
            continue
        row = dict(direction=d)
        row["ttl_js"] = js(rv["ttl"], sv["ttl"])
        row["window_ks"] = _compare_dist(rv["window"], sv["window"])
        row["payload_size_ks"] = _compare_dist(rv["payload_sizes"], sv["payload_sizes"])
        row["ipid_monotonic_fraction"] = dict(real=rv["ipid_monotonic_fraction"],
                                              synthetic=sv["ipid_monotonic_fraction"])
        row["push_fraction"] = dict(real=rv["push_fraction"], synthetic=sv["push_fraction"])
        row["syn_options"] = dict(real=list(rv["syn_options"]), synthetic=list(sv["syn_options"]))
        rows.append(row)
    return dict(version="header-fidelity-v1", directions=rows, server_port=server_port,
                note="descriptive per-direction header distances; not part of the frozen "
                     "v2 classifier feature vocabulary; real capture checksum offload may "
                     "affect header parsing")


def summarize(comparison):
    values = []
    for row in comparison["directions"]:
        for key in ("ttl_js", "window_ks", "payload_size_ks"):
            v = row.get(key)
            if v is not None:
                values.append((f"{row['direction']}.{key}", v))
    worst = sorted(values, key=lambda x: -x[1])[:6]
    return dict(worst=worst, mean=float(np.mean([v for _, v in values])) if values else None,
                status="assessed" if values else "not_assessed_insufficient_headers")
