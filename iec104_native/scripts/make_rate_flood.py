"""Shared-model offline flood with exact packet budgets and a fixed send schedule.

Sender-only mode counts every emitted packet. Full-session mode includes eight
TCP/STARTDT/close records; the requested rate applies to its data records.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from tempfile import TemporaryDirectory

from iec104_native.shared_scene import (
    DEFAULT_ADAPTER, DEFAULT_MODEL, create_generator, packet_budgets,
    validate_rate, check_business,
)


def offset_us(index, rate):
    """Round each absolute offset, avoiding accumulated reciprocal truncation."""
    return int((Decimal(index) * 1_000_000 / Decimal(str(rate))).to_integral_value(
        rounding=ROUND_HALF_EVEN))


def assemble_sender_only(events, endpoint, base, rate=None, wire=None, rng=None):
    from scapy.all import Ether, IP, TCP, Raw
    from iec104_native.sandi2.codec import serialize

    client, port, server = endpoint
    packets, seq, sent = [], 1000, 0
    elapsed_us = 0
    profile = (wire or {}).get("server") or {}
    local_rng = rng if rng is not None else random.Random(0)
    ttl_dist = profile.get("ttl") or {}
    window_dist = profile.get("window") or {}
    ipid_mode = profile.get("ipid_mode")
    ipid = local_rng.randrange(0, 65536)
    def pick(dist, default):
        if not dist:
            return default
        keys = list(dist)
        weights = list(dist.values())
        return local_rng.choices(keys, weights=weights, k=1)[0]
    for index, (layout, gap, values, clocks) in enumerate(events):
        direction, frames = layout
        if not direction or not frames or any(f[0] != "I" for f in frames):
            raise ValueError("Sender-only flood must contain station-to-master I frames")
        controls = []
        for _ in frames:
            controls.append(struct.pack("<HH", 2 * (sent % 32768), 0))
            sent += 1
        elapsed_us += int(gap) if index else 0
        offset = offset_us(index, rate) if rate is not None else elapsed_us
        when = Decimal(str(base)) + Decimal(offset) / 1_000_000
        apdu = serialize(layout, values, clocks, controls, int(when * 1000))
        if ipid_mode == "monotonic":
            packet_ip_id = ipid
            ipid = (ipid + 1) % 65536
        elif ipid_mode == "random":
            packet_ip_id = local_rng.randrange(0, 65536)
        else:
            packet_ip_id = None
        ip_kwargs = dict(src=f"198.51.100.{server}", dst=f"192.0.2.{client}", ttl=int(pick(ttl_dist, 64)))
        if packet_ip_id is not None:
            ip_kwargs["id"] = packet_ip_id
        packet = (Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")
                  / IP(**ip_kwargs)
                  / TCP(sport=2404, dport=port, seq=seq, ack=0, flags="PA", window=int(pick(window_dist, 8192)))
                  / Raw(load=apdu))
        packet.time = when
        packets.append(packet)
        seq += len(apdu)
    return packets


def verify_rate_capture(path, budgets, rate, sender_only, expected=None, gen=None, sender_expected_offsets=None):
    """Validate actual saved bytes and timestamps, including short sender streams."""
    from scapy.all import IP, TCP, PcapReader
    from iec104_generation.flow_validator import verify_ip_checksum, verify_tcp_checksum
    from iec104_native.sandi2.codec import parse_segment
    from iec104_native.sandi2.fields import entries
    from iec104_native.sandi2.generate import validate

    groups = {}
    previous_time = None
    with PcapReader(str(path)) as reader:
        for packet in reader:
            ip, tcp = packet[IP], packet[TCP]
            if not verify_ip_checksum(bytes(ip))[0] or not verify_tcp_checksum(bytes(packet), ip.src, ip.dst)[0]:
                raise ValueError("Invalid IP/TCP checksum")
            if previous_time is not None and packet.time < previous_time:
                raise ValueError("Capture timestamps are not monotonic")
            previous_time = packet.time
            key = tuple(sorted(((ip.src, tcp.sport), (ip.dst, tcp.dport))))
            groups.setdefault(key, []).append(packet)
    if list(map(len, groups.values())) != budgets:
        raise ValueError("Rate capture packet budget mismatch")
    if not sender_only:
        validate(path, budgets, expected)
    max_error = 0
    data_counts = []
    for stream_index,stream in enumerate(groups.values()):
        records = stream if sender_only else stream[5:-3]
        data_counts.append(len(records))
        sent, seq = 0, 1000
        for index, packet in enumerate(records):
            tcp = packet[TCP]
            elapsed_us = int(round((packet.time - records[0].time) * 1_000_000))
            # Full sessions start their first event after one requested interval.
            wanted = (offset_us(index, rate) if sender_only else offset_us(index + 1, rate) - offset_us(1, rate)) if rate is not None else elapsed_us
            if rate is None and sender_expected_offsets is not None:wanted=sender_expected_offsets[stream_index][index]
            error = abs(elapsed_us - wanted)
            max_error = max(max_error, error)
            if error > 1:
                raise ValueError(f"Rate schedule mismatch at record {index}: {error} us")
            if not sender_only:
                continue
            if tcp.sport != 2404 or int(tcp.flags) != 24 or tcp.ack != 0 or tcp.seq != seq:
                raise ValueError("Invalid sender-only TCP direction/flags/sequence")
            payload = bytes(tcp.payload)
            layout, values, clocks, controls = parse_segment(payload, True, int(packet.time * 1000))
            if not layout[1] or any(frame[0] != "I" for frame in layout[1]):
                raise ValueError("Sender-only capture contains a non-I frame")
            for control in controls:
                tx, rx = struct.unpack("<HH", control)
                if tx != 2 * (sent % 32768) or rx != 0:
                    raise ValueError("Invalid sender-only IEC-104 sequence")
                sent += 1
            if gen is not None:
                station = int(packet[IP].src.rsplit(".", 1)[1])
                if any(key not in gen.known_points[station] for key, _, _ in entries(layout, values, clocks)):
                    raise ValueError("Sender-only capture contains out-of-catalog points")
            seq += len(payload)
    return dict(packets=sum(budgets), budgets=budgets, data_records=data_counts,
                requested_rate_pps=rate, max_schedule_error_us=max_error if rate is not None or sender_expected_offsets is not None else None,
                nominal_windows_s=[n / rate for n in data_counts] if rate is not None else None,
                rate_scope=("each_sender_stream" if sender_only else "each_session_data_records") if rate is not None else "natural_sender_intervals",
                checksums=True, sequence_numbers=True, timestamps=True)


def generate_rate(*, sessions=1, packets=3000, rate=3000, sender_only=True, out,
                  adapter=DEFAULT_ADAPTER, model_path=DEFAULT_MODEL, seed=927,
                  temperature=None, model=None):
    if sender_only:
        from iec104_native.shared_scene import generate_sender
        return generate_sender(out=out,sessions=sessions,packets=packets,rate=rate,seed=seed,
                               adapter=adapter,model_path=model_path,temperature=temperature,model=model)
    rate = validate_rate(rate)
    budgets = packet_budgets(sessions, packets, sender_only=sender_only)
    gen, meta = create_generator("flood", adapter=adapter, model_path=model_path,
                                temperature=temperature, single_object=True,
                                sender_only=sender_only, model=model)
    import torch
    from scapy.all import wrpcap

    rng = random.Random(seed)
    gpu_rng = torch.Generator(device="cuda").manual_seed(seed)
    endpoints = [rng.choice(gen.fields["endpoints"]) for _ in budgets]
    counts = budgets if sender_only else [n - 8 for n in budgets]
    blocks = gen.sequences(counts, gpu_rng, endpoints)
    all_packets, expected, assigned, sampling = [], [], [], []
    base, used = Decimal("1700000000"), set()
    for endpoint, block in zip(endpoints, blocks):
        client, port, server = endpoint
        while (client, port, server) in used or port == 2404:
            port = 1024 + (port - 1023) % 64512
        endpoint = (client, port, server)
        used.add(endpoint)
        assigned.append(endpoint)
        events, traces, stats = block
        sampling.append(stats)
        if sender_only:
            generated = assemble_sender_only(events, endpoint, base, rate)
        else:
            # Retain every modeled event: dropping ACKs would violate the budget.
            events = [(layout, offset_us(i + 1, rate) - offset_us(i, rate), values, clocks)
                      for i, (layout, _, values, clocks) in enumerate(events)]
            generated, payloads, _ = gen.assemble((events, traces, stats), endpoint, float(base), rng)
            expected.append(payloads)
        all_packets.extend(generated)
        base = Decimal(str(generated[-1].time)) + 1
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        pending = Path(directory) / "capture.pcap"
        wrpcap(str(pending), all_packets)
        validation = verify_rate_capture(pending, budgets, rate, sender_only, expected, gen)
        if not sender_only:
            validation["business"] = check_business(pending, "flood", gen)
        report = dict(meta, seed=seed, budgets=budgets, endpoints=assigned, verified=True,
                      request=dict(sessions=sessions, packets=packets, rate_pps=rate),
                      sampled_gap_overridden=True, field_sampling=sampling, validation=validation)
        report_path = pending.with_suffix(".report.json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        pending.replace(out)
        report_path.replace(out.with_suffix(".report.json"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--packets", type=int, default=3000)
    parser.add_argument("--rate", type=float, default=3000)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--sender-only", dest="sender_only", action="store_true", default=True, help="仅发出单向I包，默认模式")
    modes.add_argument("--full-session", dest="sender_only", action="store_false", help="双向完整会话，仅作补充实验")
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate_rate(**vars(args))
    print(json.dumps(dict(capture=str(args.out), verified=result["verified"],
                          checkpoint=result["checkpoint"], validation=result["validation"])))


if __name__ == "__main__":
    main()
