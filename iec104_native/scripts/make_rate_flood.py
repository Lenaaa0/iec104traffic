#!/usr/bin/env python
# coding=utf-8
"""Generate a high-rate, one-directional IEC-104 flood.

Two modes:
  * default (two-way): full handshake + STARTDT + telemetry + teardown, client
    acks every w=8 I-frames (server-dominant).
  * --sender-only: NO handshake, NO teardown, NO receiver response; only the
    sender's IEC-104 telemetry APDU segments are emitted at the fixed rate.
    In this mode --packets is the exact number of sender packets.

Content comes from the field model (delta.pt); rate/direction are deterministic.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
from pathlib import Path

import torch
from scapy.all import Ether, IP, TCP, Raw, wrpcap

from iec104_native.packet_instruction import PacketRequest
from iec104_native.sandi2.codec import serialize
from iec104_native.sandi_fields.generate import Generator
from iec104_native.sandi_fields.model import OUT, load

ROOT = Path(__file__).resolve().parents[2]
CLIENT_IP = "192.0.2.10"
SERVER_IP = "198.51.100.5"
SERVER_PORT = 2404
CLIENT_MAC = "02:00:00:00:00:02"
SERVER_MAC = "02:00:00:00:00:01"
ACK_WINDOW = 8  # IEC-104 w=8 sliding window


def generate_events(args):
    model = load(args.adapter, args.model_path)
    gen = Generator(model, temperature=args.temperature, constraints="points",
                    single_object=True, server_only=args.sender_only)
    request = PacketRequest(args.sessions, args.packets, "total")
    budgets = request.budgets()
    rng = random.Random(args.seed)
    gpu_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    pool = [ep for ep in gen.fields["endpoints"]]
    endpoints = [rng.choice(pool) for _ in budgets]
    # sender-only has no handshake/STARTDT/teardown, so no -8 offset.
    counts = budgets if args.sender_only else [b - 8 for b in budgets]
    blocks = gen.sequences(counts, gpu_rng, endpoints)
    return gen, blocks, endpoints, rng


def thin_client_acks(events, window=ACK_WINDOW):
    result = []
    server_i_since_ack = 0
    for event in events:
        layout, gap, values, clocks = event
        server, frames = layout
        if server:
            result.append(event)
            server_i_since_ack += sum(1 for f in frames if f[0] == "I")
        else:
            if server_i_since_ack >= window:
                result.append(event)
                server_i_since_ack = 0
    return result


def assemble_sender_only(events, client_port, base, gap_us):
    """Emit only the sender's APDU segments, no handshake, no receiver response."""
    packets = []
    t = base
    seq = 1000  # arbitrary ISN; no handshake establishes a real one
    sent = 0
    for layout, _gap, values, clocks in events:
        server, frames = layout
        if not server:
            continue
        ctrl = []
        for f in frames:
            if f[0] == "I":
                ctrl.append(struct.pack("<HH", 2 * (sent % 32768), 0))
                sent += 1
            else:
                ctrl.append(struct.pack("<HH", 1, 0))
        apdu = serialize(layout, values, clocks, ctrl, int(t * 1000))
        pkt = (Ether(src=SERVER_MAC, dst=CLIENT_MAC)
               / IP(src=SERVER_IP, dst=CLIENT_IP)
               / TCP(sport=SERVER_PORT, dport=client_port, seq=seq, flags="PA", window=8192)
               / Raw(load=apdu))
        pkt.time = t
        packets.append(pkt)
        seq += len(apdu)
        t += gap_us / 1e6
    return packets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, default=OUT / "v2/delta.pt")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--packets", type=int, default=3000)
    ap.add_argument("--rate", type=float, default=3000.0,
                    help="flood rate in packets per second (fixed inter-event gap = 1e6/rate us)")
    ap.add_argument("--sender-only", action="store_true",
                    help="emit only the sender's telemetry APDU segments, skip handshake/teardown/receiver")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gap_us = int(1_000_000 / args.rate)
    gen, blocks, endpoints, rng = generate_events(args)

    all_packets = []
    base = 1700000000.0
    used = set()
    for i, block in enumerate(blocks):
        c, port, s = endpoints[i]
        while (c, port, s) in used or port == SERVER_PORT:
            port = 1024 + (port - 1023) % 64512
        used.add((c, port, s))
        events, traces, stats = block
        if args.sender_only:
            events = [(layout, gap_us, values, clocks) for (layout, _g, values, clocks) in events]
            packets = assemble_sender_only(events, port, base, gap_us)
        else:
            events = thin_client_acks(events)
            events = [(layout, gap_us, values, clocks) for (layout, _g, values, clocks) in events]
            packets, _raw, _summary = gen.assemble((events, traces, stats), (c, port, s), base, rng)
        base = float(packets[-1].time) + 1 if packets else base
        all_packets.extend(packets)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(args.out), all_packets)
    print(json.dumps(dict(capture=str(args.out), packets=len(all_packets),
                          requested_rate=args.rate, fixed_gap_us=gap_us,
                          sender_only=args.sender_only), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
