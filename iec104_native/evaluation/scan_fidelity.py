"""Audit historical scan splits. Never join gaps across PCAPs or burst boundaries."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from .fidelity import js
from .scan import quantiles, tshark_fields
from .semantic import file_sha256


def _decode(line):
    data = json.loads(line)
    t = data['tokens']
    if not t or len(t) % 7 or data['boundaries'] != list(range(0, len(t), 7)):
        raise ValueError('Expected the seven-token, microsecond scan corpus')
    run = []
    for pos in data['boundaries']:
        if t[pos] != 256:
            raise ValueError('Bad scan record boundary')
        gap = int.from_bytes(bytes(t[pos+1:pos+5]), 'big')
        port = int.from_bytes(bytes(t[pos+5:pos+7]), 'big')
        if not port or (run and gap >= 1_000_000):
            raise ValueError('Invalid intra-burst record')
        run.append((None if not run else gap, port))
    return run


def reference_runs(directory, raw, tshark):
    """Recover corpus source boundaries and verify the SANDI holdout directly."""
    directory = Path(directory)
    manifest = directory/'manifest.json'
    test = directory/'test.jsonl'
    meta = json.loads(manifest.read_text())
    parts = {}
    with test.open() as stream:
        for source, item in meta['sources'].items():
            n = item['probes']
            remaining = n - int(.85*n)
            runs = []
            while remaining > 0:
                run = _decode(next(stream))
                remaining -= len(run)
                runs.append(run)
            if remaining:
                raise ValueError('Scan source boundary does not match manifest')
            parts[source] = runs
        if next(stream, None) is not None:
            raise ValueError('Unmapped scan records')
    fields = ['frame.time_relative', 'tcp.dstport', 'tcp.flags', 'tcp.len', 'ip.src', 'ip.dst', 'ip.frag_offset']
    rows = tshark_fields(raw, fields, tshark, ['-Y', 'tcp.flags.syn==1 && tcp.flags.ack==0'])
    rows = sorted((Decimal(time), int(port), int(flags, 0), int(size), src, dst, int(frag, 0))
                  for time, port, flags, size, src, dst, frag in rows)
    if len(rows) != meta['sources']['sandi']['probes']:
        raise ValueError('Unexpected SANDI raw reference size')
    cut = int(.85*len(rows))
    boundary = round((rows[cut][0]-rows[cut-1][0])*1_000_000)
    bursts, endpoints = [], []
    for i, (time, port, flags, size, src, dst, frag) in enumerate(rows[cut:], cut):
        if flags != 2 or size or frag:
            raise ValueError('SANDI test view no longer matches simple SYN records')
        gap = round((time-rows[i-1][0])*1_000_000)
        if i == cut or gap >= 1_000_000:
            bursts.append([])
            endpoints.append(set())
        endpoints[-1].add((src, dst))
        bursts[-1].append((None if not bursts[-1] else gap, port))
    if bursts != parts['sandi'] or any(len(s) != 1 for s in endpoints):
        raise ValueError('PCAP and corpus differ, or a burst mixes endpoint pairs')
    primary = bursts[1:] if boundary < 1_000_000 else bursts
    audit = dict(sha256={str(p):file_sha256(p) for p in (test,manifest,raw)},
                 raw_probes=len(rows), temporal_cut=cut, split_gap_us=boundary,
                 test_burst_sizes=list(map(len, bursts)), primary_burst_sizes=list(map(len, primary)),
                 excluded_boundary_probes=len(rows)-cut-sum(map(len,primary)),
                 verified_port_and_intra_burst_time=True, original_captures=1,
                 scope='Same SANDI capture, chronological tail, first split-spanning burst removed. '
                       'End of capture can censor the final burst. Other sources are descriptive raw test slices only.')
    return primary, parts, audit


def describe(runs, width=128):
    ports = [p for run in runs for _, p in run]
    gaps = [gap for run in runs for gap, _ in run[1:]]
    bands = Counter('1-1023' if p < 1024 else '1024-49151' if p < 49152 else '49152-65535' for p in ports)
    windows = [run[i:i+width] for run in runs for i in range(0, len(run)-width+1, width)]
    unique = [len({p for _, p in w}) for w in windows]
    summary = dict(probes=len(ports), bursts=len(runs), burst_sizes=list(map(len,runs)),
                   intra_burst_gaps=len(gaps), iat_us_p10_p50_p90=quantiles(gaps),
                   zero_gap_fraction=gaps.count(0)/len(gaps) if gaps else None,
                   port_bands=dict(bands), distinct_ports=len(set(ports)), width=width, windows=len(windows),
                   distinct_ports_per_window_p10_p50_p90=quantiles(unique))
    return summary, Counter(ports), bands, gaps, unique


def compare_scan(real, synthetic, width=128):
    r, rp, rb, rg, ru = describe(real, width)
    s, sp, sb, sg, su = describe(synthetic, width)
    def ks(a,b):
        return float(ks_2samp(a,b,method='asymp').statistic) if a and b else None
    return dict(real=r, synthetic=s, exact_port_js=js(rp,sp), band_js=js(rb,sb),
                intra_burst_gap_ks=ks(rg,sg), distinct_per_window_ks=ks(ru,su),
                intra_burst_gap_w1_us=float(wasserstein_distance(rg,sg)) if rg and sg else None,
                reference_port_mass_seen=sum(v for k,v in rp.items() if k in sp)/sum(rp.values()) if rp else None,
                scope='Descriptive distances only. No inter-file gaps. Sparse exact-port JS depends on sample size.')


def scan_report(files, directory, raw, tshark):
    primary, parts, audit = reference_runs(directory, raw, tshark)
    if not files or not all(files.values()) or not primary:
        return dict(status='not_assessed_invalid_or_missing_input', audit=audit)
    synthetic = [r for runs in files.values() for r in runs]
    # Compare equal probe budgets without concatenating incomplete intervals.
    budget = min(sum(map(len,v)) for v in files.values())
    eligible = [run[:budget] for run in primary if len(run) >= budget]
    matched = {}
    for name, runs in files.items():
        if sum(map(len,runs)) == budget:
            matched[name] = [compare_scan([r],runs) for r in eligible]
    return dict(status='retrospective_diagnostic', audit=audit,
                primary=compare_scan(primary,synthetic),
                per_file={name:compare_scan(primary,runs) for name,runs in files.items()},
                matched_probe_budget=budget, matched_real_bursts=len(eligible), matched_by_file=matched,
                matched_real_vs_real=compare_scan([eligible[0]],[eligible[1]]) if len(eligible)==2 else None,
                all_test_slices={k:compare_scan(v,synthetic) for k,v in parts.items()},
                caveat='Source slices were split by probe index, not by complete experiment. '
                       'No response or open-port inference. No independent round or site generalization.')
