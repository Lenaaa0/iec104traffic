"""Measure emitted PCAPs and independently check TShark's protocol dissection."""
import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scapy.all import IP, TCP, PcapReader

from iec104_native.sandi2.codec import parse_segment
from .data import ANALOG, CONTEXT, OUT, read, usable, values_in
from .generate import interactions


def quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist() if values else []


def summary(sequences):
    types = Counter({tid: 0 for tid in (1, 9, 13, 30, 34, 36, 100, 103)})
    gaps, delays, changes = [], defaultdict(list), defaultdict(list)
    gi, clock = Counter(), Counter()
    finished = []
    for sequence in sequences:
        previous, active, syncing = {}, {}, {}
        elapsed = 0.0
        for index, (layout, gap, values, clock_lags) in enumerate(sequence):
            elapsed += gap / 1000
            if index:
                gaps.append(gap / 1000)
            types.update(frame[1] for frame in layout[1] if frame[0] == "I")
            for key, value in zip(values_in(layout), values):
                if key[2] not in ANALOG:
                    continue
                if key in previous:
                    when, old = previous[key]
                    for group in (key[2], "all") if key[2] in (34, 36) else (key[2],):
                        delays[group].append(elapsed - when)
                        changes[group].append(abs(value - old))
                previous[key] = elapsed, value
            timed = iter(clock_lags)
            sync_times = []
            for frame in layout[1]:
                if frame[0] == "I" and frame[1] in (30, 34, 36, 103):
                    offsets = [next(timed) for _ in frame[-1]]
                    if frame[1] == 103:
                        sync_times.append(round(elapsed) + offsets[0])
            sync_times = iter(sync_times)
            for server, tid, cause, oa, ca in interactions(layout):
                key = (oa, ca)
                if tid == 103:
                    date = next(sync_times)
                    if not server and cause == 6:
                        clock["requests"] += 1
                        syncing[key] = date
                    elif server and cause == 7 and key in syncing:
                        clock["matched"] += 1
                        clock["timestamp_difference_over_1ms"] += int(abs(syncing.pop(key) - date) > 1)
                    else:
                        clock["orphan_confirmations"] += 1
                    continue
                if tid == 100 and not server and cause == 6:
                    gi["requests"] += 1
                    if key in active:
                        gi["overlapping_requests"] += 1
                    active[key] = {"request": index, "request_ms": elapsed, "confirm": None, "data": 0, "ca": ca}
                elif tid == 100 and server and cause == 7 and key in active and active[key]["confirm"] is None:
                    gi["confirmations"] += 1
                    active[key]["confirm"] = index
                elif tid == 100 and server and cause == 10 and key in active:
                    entry = active.pop(key)
                    if entry["confirm"] is not None and entry["data"]:
                        gi["complete"] += 1
                        finished.append(dict(entry, end=index, duration_ms=elapsed - entry["request_ms"]))
                    else:
                        gi["incomplete_termination"] += 1
                elif tid == 100:
                    gi["orphan_control"] += 1
                else:
                    matches = [item for item in active.values() if item["confirm"] is not None and item["ca"] == ca]
                    if server and len(matches) == 1:
                        matches[0]["data"] += 1
                    else:
                        gi["orphan_data_apdus"] += 1
        if active:
            gi["unfinished"] += len(active)
        if syncing:
            clock["unfinished"] += len(syncing)
    return dict(records=sum(map(len, sequences)), types=types, gap_ms=quantiles(gaps),
                points={group: dict(revisit_ms=quantiles(ds), changes=quantiles(changes[group]),
                                    n=len(ds), flat_fraction=float(np.mean(np.asarray(changes[group]) == 0)))
                        for group, ds in delays.items()},
                gi=gi, clock=clock, completed_gi=finished)


def reference():
    layouts, groups, _ = read()
    records = []
    for _, _, rows in groups[2]:
        sequence = []
        for row in rows:
            if row is None or not usable(layouts[row[0]]):
                if sequence:
                    records.append(sequence)
                sequence = []
            else:
                code, gap, values, lags = row
                sequence.append((layouts[code], gap, values, lags))
        if sequence:
            records.append(sequence)
    return records


def from_wire(path):
    packets = defaultdict(list)
    with PcapReader(str(path)) as capture:
        for packet in capture:
            tcp = packet[TCP]
            endpoints = ((packet[IP].src, tcp.sport), (packet[IP].dst, tcp.dport))
            packets[tuple(sorted(endpoints))].append(packet)
    sequences = []
    for stream in packets.values():
        previous = stream[4].time
        seq = []
        for packet in stream[5:-3]:
            tcp = packet[TCP]
            layout, vals, lags, _ = parse_segment(bytes(tcp.payload), tcp.sport == 2404, int(packet.time * 1000))
            seq.append((layout, round((packet.time - previous) * 1_000_000), vals, lags))
            previous = packet.time
        sequences.append(seq)
    return sequences


def tshark(path, executable):
    cmd = [str(executable), "-n", "-r", str(path), "-o", "tcp.check_checksum:TRUE", "-o", "ip.check_checksum:TRUE"]
    fields = ["frame.number", "tcp.stream", "tcp.len", "iec60870_104.apdulen", "iec60870_104.type",
              "iec60870_asdu.typeid"]
    output = subprocess.check_output(cmd + ["-T", "fields"] + [part for field in fields for part in ("-e", field)],
                                     text=True)
    streams, asdus, apci = Counter(), Counter(), Counter()
    missing = []
    for line in output.splitlines():
        number, stream, size, lengths, kinds, types = line.split("\t")
        streams[stream] += 1
        apci.update(int(kind, 0) for kind in kinds.split(",") if kind)
        asdus.update(int(t) for t in types.split(",") if t)
        if sum(2 + int(length) for length in lengths.split(",") if length) != int(size):
            missing.append(int(number))
    check = ("_ws.malformed || tcp.analysis.retransmission || tcp.analysis.fast_retransmission"
             " || tcp.analysis.lost_segment || ip.checksum.status == 0 || tcp.checksum.status == 0")
    errors = subprocess.check_output(cmd + ["-Y", check, "-T", "fields", "-e", "frame.number"], text=True)
    return dict(streams=dict(streams), packets=sum(streams.values()), apci=apci, typeids=asdus,
                undecoded_payload=missing, flagged_frames=errors.splitlines())


def windows(sequences):
    return [seq[i:i + CONTEXT] for seq in sequences for i in range(0, len(seq) - CONTEXT + 1, CONTEXT)]


def js_distance(a, b):
    a = np.array([a[t] for t in sorted(a)], dtype=float)
    b = np.array([b[t] for t in sorted(b)], dtype=float)
    if not a.sum() or not b.sum():
        return None
    a /= a.sum()
    b /= b.sum()
    m = (a + b) / 2
    return math.sqrt(sum(np.sum(x[x > 0] * np.log2(x[x > 0] / m[x > 0])) for x in (a, b)) / 2)


def run(args):
    real = reference()
    reference_full = summary(real)
    report = {"holdout": reference_full, "holdout64": summary(windows(real)), "captures": {}}
    for path in args.capture:
        wire = from_wire(path)
        full = summary(wire)
        tsh = tshark(path, args.tshark)
        if (tsh["undecoded_payload"] or tsh["flagged_frames"] or
                Counter(tsh["typeids"]) != Counter({k: v for k, v in full["types"].items() if v}) or
                list(tsh["streams"].values()) != [len(seq) + 8 for seq in wire]):
            raise ValueError(f"TShark disagrees with independent readback for {path}: {tsh}")
        report["captures"][path.stem] = dict(full=full, window64=summary(windows(wire)), tshark=tsh,
                                            type_js_distance=js_distance(full["types"], reference_full["types"]))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=OUT / "wire.json")
    parser.add_argument("--tshark", default="tshark")
    run(parser.parse_args())
