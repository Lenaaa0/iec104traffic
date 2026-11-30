#!/usr/bin/env python
# coding=utf-8
"""Generate an IEC-104 flood-attack pcap (packet flooding).

Flood = deterministic session orchestration on top of the model's telemetry:
  * many rejected connection attempts (client SYN -> RTU RST);
  * several established sessions carrying valid IEC-104 telemetry from the field
    model. Stream start times are spread across --attack-span (like the SANDI
    testbed), so telemetry and the SYN->RST flood interleave uniformly.

The telemetry generator (delta.pt) is shared with the normal path, so adding the
connection-flood layer here does NOT change normal generation.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from scapy.all import Ether, IP, TCP, wrpcap

from iec104_native.packet_instruction import PacketRequest
from iec104_native.sandi_fields.generate import Generator
from iec104_native.sandi_fields.model import OUT, load

ROOT = Path(__file__).resolve().parents[2]
CLIENT_IP = "192.0.2.10"
SERVER_IP = "198.51.100.5"
SERVER_PORT = 2404
CLIENT_MAC = "02:00:00:00:00:02"
SERVER_MAC = "02:00:00:00:00:01"


def craft_syn_rst(client_port: int, t: float, rtt: float = 0.001):
    """One rejected connection attempt: client SYN, then RTU RST."""
    syn = (Ether(src=CLIENT_MAC, dst=SERVER_MAC)
           / IP(src=CLIENT_IP, dst=SERVER_IP)
           / TCP(sport=client_port, dport=SERVER_PORT, seq=0, flags="S", window=8192))
    rst = (Ether(src=SERVER_MAC, dst=CLIENT_MAC)
           / IP(src=SERVER_IP, dst=CLIENT_IP)
           / TCP(sport=SERVER_PORT, dport=client_port, seq=0, ack=1, flags="RA", window=0))
    syn.time = t
    rst.time = t + rtt
    return [syn, rst]


def generate_telemetry(args):
    """Field model telemetry sessions, start times spread across --attack-span."""
    model = load(args.adapter, args.model_path)
    gen = Generator(model, temperature=args.temperature, constraints="points")
    request = PacketRequest(args.sessions, args.packets, "total")
    budgets = request.budgets()
    rng = random.Random(args.seed)
    gpu_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    pool = [ep for ep in gen.fields["endpoints"]]
    endpoints = [rng.choice(pool) for _ in budgets]
    blocks = gen.sequences([b - 8 for b in budgets], gpu_rng, endpoints)
    all_packets = []
    base = 1700000000.0
    used = set()
    step = args.attack_span / max(1, len(blocks) - 1)
    for i, block in enumerate(blocks):
        c, port, s = endpoints[i]
        while (c, port, s) in used or port == SERVER_PORT:
            port = 1024 + (port - 1023) % 64512
        used.add((c, port, s))
        start_t = base + i * step
        packets, _raw, _summary = gen.assemble(block, (c, port, s), start_t, rng)
        all_packets.extend(packets)
    return all_packets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, default=OUT / "v2/delta.pt")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--packets", type=int, default=6000)
    ap.add_argument("--syn-attempts", type=int, default=120,
                    help="number of rejected connection attempts (SYN -> RST)")
    ap.add_argument("--attack-span", type=float, default=60.0,
                    help="seconds over which the session start times are spread")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    telemetry = generate_telemetry(args)
    t0 = min(float(p.time) for p in telemetry)
    span = max(float(p.time) for p in telemetry) - t0

    # Connection flood: rejected SYN attempts spread across the whole capture span.
    rng = random.Random(args.seed)
    flood_packets = []
    for i in range(args.syn_attempts):
        t = t0 + max(span, 1.0) * (i + 0.5) / args.syn_attempts
        port = 40000 + (i * 137) % 20000
        flood_packets.extend(craft_syn_rst(port, t))

    merged = sorted(telemetry + flood_packets, key=lambda p: float(p.time))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(args.out), merged)
    print(json.dumps(dict(capture=str(args.out), telemetry_packets=len(telemetry),
                          syn_rst_packets=len(flood_packets), total=len(merged)), ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
