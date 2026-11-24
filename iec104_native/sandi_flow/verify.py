"""Read back exactly the model events that were committed to the capture."""
import struct
from collections import defaultdict

from scapy.all import IP, TCP, PcapReader
from iec104_generation.flow_validator import verify_ip_checksum, verify_tcp_checksum
from .schema import decode

def verify_capture(path, budgets, traces):
    flows = defaultdict(list)
    with PcapReader(str(path)) as reader:
        for packet in reader:
            ip, tcp = packet[IP], packet[TCP]
            key = tuple(sorted(((ip.src, tcp.sport), (ip.dst, tcp.dport))))
            if not (verify_ip_checksum(bytes(ip))[0] and
                    verify_tcp_checksum(bytes(packet), ip.src, ip.dst)[0]):
                raise ValueError("checksum mismatch")
            flows[key].append(packet)
    counts = list(map(len, flows.values()))
    if counts != budgets:
        raise ValueError(f"PCAP count mismatch: {counts} vs {budgets}")
    for packets, trace in zip(flows.values(), traces):
        if [str(p[TCP].flags) for p in packets[:3]] != ["S", "SA", "A"]:
            raise ValueError("TCP handshake mismatch")
        if [str(p[TCP].flags) for p in packets[-3:]] != ["FA", "FA", "A"]:
            raise ValueError("TCP close mismatch")
        if [bytes(p[TCP].payload) for p in packets[3:5]] != [
                bytes.fromhex("680407000000"), bytes.fromhex("68040b000000")]:
            raise ValueError("STARTDT mismatch")
        sent = 0
        last_time = None
        for packet, expected in zip(packets[5:-3], trace["events"]):
            tcp = packet[TCP]
            raw = bytes(tcp.payload)
            observed = decode(raw, expected[0], tcp.sport == 2404)
            # The wire stores one float32. Compare at its representable precision.
            if observed is None or observed[:6] != expected[:6]:
                raise ValueError("APDU fields differ from model output")
            if expected[2] == "I":
                tx, rx = struct.unpack_from("<HH", raw, 2)
                if (tx, rx) != ((sent % 32768) << 1, 0):
                    raise ValueError("I sequence mismatch")
                sent += 1
                wanted = expected[6]
                if len(wanted) != len(observed[6]):
                    raise ValueError("object count differs")
                for (a, v, q), (b, w, r) in zip(observed[6], wanted):
                    if (a,q) != (b,r) or abs(v-w) > max(1e-42, abs(w)*1e-5):
                        raise ValueError("telemetry object differs")
            elif struct.unpack_from("<H", raw, 4)[0] != (sent % 32768) << 1:
                raise ValueError("S acknowledgement mismatch")
            now = float(packet.time)
            if last_time is not None and abs(1000*(now-last_time)-expected[0]) > .002:
                raise ValueError("interarrival time differs from model output")
            last_time = now
