"""Read-only, sender-side PCAP checks. One probe is not one distinct port."""
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scapy.all import IP, TCP, PcapReader

from .semantic import file_sha256, tcp_payload
from .transport import inspect_wire


def tshark_fields(path, fields, executable=None, options=()):
    executable = executable or shutil.which('tshark')
    if not executable:
        raise FileNotFoundError('TShark unavailable')
    env = dict(os.environ)
    lib = Path(executable).parent.parent/'lib/x86_64-linux-gnu'
    if lib.exists():
        env['LD_LIBRARY_PATH'] = str(lib) + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    cmd = [str(executable), '-n', '-2', '-r', str(path), *options, '-T', 'fields']
    for field in fields:
        cmd.extend(['-e', field])
    output = subprocess.run(cmd, check=True, text=True, capture_output=True, env=env, timeout=120)
    return [line.split('\t') for line in output.stdout.splitlines()]


def _decoder(path, records, executable):
    fields = ['frame.number', 'ip.src', 'ip.dst', 'tcp.srcport', 'tcp.dstport',
              'tcp.flags', 'tcp.len', '_ws.malformed']
    try:
        rows = tshark_fields(path, fields, executable)
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(status='not_assessed', reason=str(exc))
    mismatches = []
    for i, row in enumerate(rows, 1):
        try:
            number, src, dst, sport, dport, flags, length, malformed = row
            actual = (int(number), src, dst, int(sport), int(dport), int(flags, 0), int(length))
            if malformed or i > len(records) or records[i-1] != actual:
                mismatches.append(i)
        except ValueError:
            mismatches.append(i)
    return dict(status='agree' if not mismatches and len(rows) == len(records) and rows else 'disagree',
                packets=len(rows), mismatches=len(mismatches), first_mismatches=mismatches[:20], fields=fields)


def quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist() if len(values) else None


def evaluate_scan(path, expected=None, targets=None, tshark=None, *, return_runs=False):
    """Offline IPv4 SYN-only contract for this project's generated files."""
    for n in (expected, targets):
        if n is not None and (type(n) is not int or n < 1):
            raise ValueError('Expected counts must be positive integers')
    digest = file_sha256(path)
    records, errors, probes = [], [], []
    sources, destinations, source_ports = set(), set(), set()
    with PcapReader(str(path)) as capture:
        for i, p in enumerate(capture, 1):
            if IP not in p or int(p[IP].proto) != 6 or TCP not in p or p[IP].payload is not p[TCP]:
                records.append(None)
                errors.append(i)
                continue
            ip, tcp = p[IP], p[TCP]
            length = len(tcp_payload(ip, tcp))
            records.append((i, ip.src, ip.dst, int(tcp.sport), int(tcp.dport), int(tcp.flags), length))
            if (int(tcp.flags) != 2 or int(tcp.reserved) or length or not tcp.sport or not tcp.dport
                    or ip.src == ip.dst or int(ip.frag) or int(ip.flags) & 1):
                errors.append(i)
                continue
            sources.add(ip.src)
            source_ports.add(int(tcp.sport))
            destinations.add(ip.dst)
            probes.append((int(p.time * 1_000_000_000), ip.dst, int(tcp.dport)))
    count = len(records)
    ports = [r[2] for r in probes]
    distinct = len(set(ports))
    gaps = np.diff([r[0] for r in probes]) / 1000
    runs = []
    for i, (_, dst, port) in enumerate(probes):
        if not i or dst != probes[i-1][1] or gaps[i-1] >= 1_000_000:
            runs.append([])
        runs[-1].append((None if not runs[-1] else float(gaps[i-1]), port))
    wire = inspect_wire(path, 'synthetic')
    decoder = _decoder(path, records, tshark)
    if file_sha256(path) != digest:
        raise ValueError('Capture changed during scan evaluation')
    sender_only = bool(probes) and not errors and len(sources) == 1 and not sources & destinations
    checks = dict(nonempty=count > 0, pure_syn=bool(probes) and not errors, sender_only=sender_only,
                  wire=wire['clean'])
    if expected is not None:
        checks['packet_budget'] = count == expected
        checks['probe_budget'] = len(probes) == expected
    if targets is not None:
        checks['target_count'] = len(destinations) == targets
    status = 'pass' if all(checks.values()) and decoder['status'] != 'disagree' else 'fail'
    report = dict(report_version='scan-quality-v4', path=str(path), sha256=digest, status=status,
                  checks=checks, packets=count, expected_packet_count=expected, expected_targets=targets,
                  syn_probes=len(probes), syn_fraction=len(probes)/count if count else None,
                  unexpected_packets=len(errors), first_unexpected_packets=errors[:20],
                  packet_budget_match=checks.get('packet_budget'), sender_only=sender_only,
                  source_count=len(sources), source_port_count=len(source_ports), target_count=len(destinations),
                  distinct_destination_ports=distinct, repetition_factor=len(ports)/distinct if ports else None,
                  iat_us_p10_p50_p90=quantiles(gaps),
                  zero_gap_fraction=float(np.mean(gaps == 0)) if len(gaps) else None,
                  sequential_adjacent_fraction=float(np.mean(np.diff(ports) == 1)) if len(gaps) else None,
                  pause_separated_batches=1+int(sum(gaps >= 1_000_000)) if probes else 0,
                  target_or_pause_run_sizes=list(map(len, runs)), batch_pause_threshold_s=1,
                  wire=wire, independent_decoder=decoder, iec104_semantics=None,
                  iec104_applicability='not applicable to SYN-only probes',
                  target_response_rate=None,
                  response_observability='sender-only; responses unobserved' if sender_only else 'mixed or insufficient evidence',
                  count_scope='probe records; unique destination ports reported separately')
    if return_runs:
        return report, runs if status == 'pass' else []
    return report
