"""Read a staged capture back and check counts, endpoints and protocol fields."""
from collections import defaultdict
from scapy.all import IP, TCP, PcapReader

from iec104_generation.flow_validator import FlowValidator
from iec104_native.asdu_validator import validate_asdu
from iec104_native.scripts.verify_pcap_independent import split_apdus


def verify(path, budgets):
    flows = defaultdict(list)
    last_time = None
    with PcapReader(str(path)) as reader:
        for packet in reader:
            if IP not in packet or TCP not in packet:
                raise ValueError("记录缺少 IPv4/TCP")
            if last_time is not None and packet.time < last_time:
                raise ValueError("PCAP 时间倒流")
            last_time = packet.time
            ip, tcp = packet[IP], packet[TCP]
            key = tuple(sorted(((ip.src, tcp.sport), (ip.dst, tcp.dport))))
            flows[key].append(packet)
            raw = bytes(tcp.payload)
            frames, tail = split_apdus(raw)
            if tail:
                raise ValueError("APDU 长度或边界错误")
            for frame in frames:
                if frame[2] & 1 == 0:
                    result = validate_asdu(frame[6:], expected_type_id=13, strict=False)
                    if not result.valid:
                        raise ValueError(f"ASDU 校验失败: {result.violations}")
    counts = [len(flow) for flow in flows.values()]
    if counts != budgets:
        raise ValueError(f"连接包数不匹配，期望 {budgets}，实际 {counts}")
    checks = []
    for i, packets in enumerate(flows.values()):
        if packets[0][TCP].dport != 2404:
            raise ValueError("首包目的端口不符合 IEC-104 服务端角色")
        report = FlowValidator().validate_flow(packets, flow_index=i)
        failed = {name: pair for name, pair in report.counts.items() if pair[0] != pair[1]}
        if failed:
            raise ValueError(f"连接 {i+1} 协议校验失败: {failed}")
        checks.append(report.counts)
    return dict(packets=sum(counts), packets_per_session=counts, protocol_checks=checks)
