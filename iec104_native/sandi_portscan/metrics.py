# coding=utf-8
"""端口扫描生成质量指标（8 项 + 分布距离），参考为独立留出测试集。

关键修正（12-04）：
  - 分布对比参考 = test.jsonl（各源最后 15% 探测，与训练数据时间不重叠），
    不再用全量抓包作参考（避免训练/评价重叠）；
  - JS 噪声地板 = train+validation 与 test 的端口 JS 距离——同一数据内部
    的自距，任何从训练数据学到的生成器能达到的理论下限；
  - 响应率为全量抓包描述值（可选），生成流量为纯发送端，响应标未验证。
"""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scapy.all import IP, PcapReader, TCP

from iec104_native.sandi2.learn import ROOT
from .prepare_multi import CIC_DIR, CTU_DIR, SANDI_PCAP, cicids_window, tshark_env

OUT = ROOT / "iec104_native/output/sandi_portscan"


def response_rate(tshark, path, extra="", scanner_ips=None):
    """全量抓包的 SYN-ACK/RST 计数（描述值，不含分片重组失败的低估）。"""
    syn = subprocess.run([tshark, "-2", "-n", "-r", str(path), "-Y",
                          "tcp.flags.syn==1 && tcp.flags.ack==0" + (f" && {extra}" if extra else ""),
                          "-T", "fields", "-e", "frame.number"], env=tshark_env(tshark),
                         capture_output=True, text=True).stdout.count("\n")
    dst = (" && (" + "||".join(f"ip.dst=={ip}" for ip in sorted(scanner_ips)) + ")"
           if scanner_ips else "")
    sa = subprocess.run([tshark, "-2", "-n", "-r", str(path), "-Y",
                         f"tcp.flags.syn==1 && tcp.flags.ack==1{dst}",
                         "-T", "fields", "-e", "frame.number"], env=tshark_env(tshark),
                        capture_output=True, text=True).stdout.count("\n")
    rst = subprocess.run([tshark, "-2", "-n", "-r", str(path), "-Y",
                          f"tcp.flags.rst==1{dst}",
                          "-T", "fields", "-e", "frame.number"], env=tshark_env(tshark),
                         capture_output=True, text=True).stdout.count("\n")
    return dict(syn_probes=syn, syn_ack=sa, rst=rst,
                response_ratio=round((sa + rst) / syn, 4) if syn else None,
                note="全量抓包描述值；分片重组失败可能低估，生成流量为纯发送端不适用")


def _checksum(data):
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) | data[i + 1]
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def pcap_frame_stats(path):
    """逐帧统计：总数、可解析 TCP 数、IP 总长一致数、校验和正确数。"""
    n = tcp_ok = ip_ok = csum_ok = 0
    for pkt in PcapReader(str(path)):
        n += 1
        raw = bytes(pkt)
        if len(raw) < 14 + 20:
            continue
        ip = raw[14:]
        ihl = (ip[0] & 0x0F) * 4
        if len(ip) < ihl:
            continue
        if (ip[2] << 8 | ip[3]) == len(ip):
            ip_ok += 1
        if _checksum(ip[:ihl]) == 0:
            csum_ok += 1
        if len(ip) >= ihl + 20 and (ip[9] & 0xFF) == 6:
            tcp_ok += 1
            tcp = ip[ihl:]
            pseudo = ip[12:16] + ip[16:20] + bytes([0, 6]) + len(tcp).to_bytes(2, "big")
            if _checksum(pseudo + tcp) != 0:
                csum_ok -= 1
    return dict(frames=n, valid_tcp=tcp_ok, ip_len_consistent=ip_ok,
                checksums_ok=csum_ok)


def probe_metrics(probes):
    """probes = [(t_us, port)] 时间升序。"""
    gaps_us = [int(round(b - a)) for (a, _), (b, _) in zip(probes, probes[1:])]
    ports = [p for _, p in probes]
    distinct = len(set(ports))
    def pct(xs, q):
        s = sorted(xs)
        return s[int(len(s) * q)] if s else None
    burst_sizes, in_round_dups = [], 0.0
    size, seen = 0, set()
    for g, p in zip(gaps_us, ports[1:]):
        if g >= 1_000_000:
            if size:
                burst_sizes.append(size)
                in_round_dups += size / len(seen) if seen else 0
            size, seen = 1, {p}
        else:
            size += 1
            seen.add(p)
    if size:
        burst_sizes.append(size)
        in_round_dups += size / len(seen) if seen else 0
    return dict(
        probes=len(probes),
        distinct_ports=distinct,
        duplication_factor=round(len(probes) / distinct, 3) if distinct else None,
        within_round_dup_factor=round(in_round_dups / len(burst_sizes), 3) if burst_sizes else None,
        iat_us=dict(p50=pct(gaps_us, .5), p90=pct(gaps_us, .9), p99=pct(gaps_us, .99)),
        zero_gap_ratio=round(sum(1 for g in gaps_us if g == 0) / len(gaps_us), 4) if gaps_us else None,
        burst_sizes=dict(min=min(burst_sizes) if burst_sizes else None,
                         median=pct(burst_sizes, .5),
                         max=max(burst_sizes) if burst_sizes else None),
        rounds=len(burst_sizes),
    )


def decode_split(data_dir, names):
    """从 token JSONL 解出 (gap_us, port) 序列。"""
    gaps, ports = [], []
    for name in names:
        for line in (data_dir / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            tokens, boundaries = item["tokens"], item["boundaries"]
            for idx in boundaries:
                gaps.append(int.from_bytes(bytes(tokens[idx + 1:idx + 5]), "big"))
                ports.append(int.from_bytes(bytes(tokens[idx + 5:idx + 7]), "big"))
    return gaps, ports


def cumulative_probes(gaps, ports):
    probes, t = [], 0
    for g, p in zip(gaps, ports):
        probes.append((t, p))
        t += g
    return probes


def js_div(p, q, universe):
    pa = np.array([p.get(u, 0) for u in universe], dtype=float)
    qa = np.array([q.get(u, 0) for u in universe], dtype=float)
    pa /= pa.sum() or 1
    qa /= qa.sum() or 1
    m = (pa + qa) / 2
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log(a / np.where(b > 0, b, 1)), 0))
    return float(np.sqrt((kl(pa, m) + kl(qa, m)) / 2))


def generated_metrics(path, test_counts, universe):
    probes = []
    for pkt in PcapReader(str(path)):
        if IP not in pkt or TCP not in pkt:
            continue
        if int(pkt[TCP].flags) & 0x02 and not int(pkt[TCP].flags) & 0x10:
            probes.append((round(float(pkt.time) * 1e6), int(pkt[TCP].dport)))
    probes.sort()
    metrics = probe_metrics(probes)
    counts = Counter(p for _, p in probes)
    metrics["port_js_vs_test_reference"] = round(js_div(counts, test_counts, universe), 4)
    metrics["frame_stats"] = pcap_frame_stats(path)
    metrics["response"] = "not_applicable_sender_only_unverified"
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "metrics.json")
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--tshark", default=str(Path("/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark")))
    parser.add_argument("--samples", nargs="*", default=[])
    parser.add_argument("--skip-responses", action="store_true",
                        help="跳过全量抓包响应率（描述值，需扫描大 pcap）")
    args = parser.parse_args()

    result = dict()
    # 独立留出参考（test 切分）
    test_gaps, test_ports = decode_split(args.data, ("test.jsonl",))
    ref = probe_metrics(cumulative_probes(test_gaps, test_ports))
    result["reference_test"] = ref
    # 噪声地板：train+validation 与 test 的端口 JS 自距
    fit_gaps, fit_ports = decode_split(args.data, ("train.jsonl", "validation.jsonl"))
    universe = sorted(set(fit_ports) | set(test_ports))
    floor = js_div(Counter(fit_ports), Counter(test_ports), universe)
    result["js_noise_floor_train_vs_test"] = round(floor, 4)
    result["test_probes"] = len(test_ports)

    if not args.skip_responses:
        result["reference_response_full_capture"] = {}
        sources = {
            "sandi": (SANDI_PCAP, "", None),
            "ctu-1": (CTU_DIR / "ctu-idseval-6-malicious-portscan-1.pcap", "", None),
            "ctu-2": (CTU_DIR / "ctu-idseval-6-malicious-portscan-2.pcap", "", None),
            "ctu-3": (CTU_DIR / "ctu-idseval-6-malicious-portscan-3.pcap", "", None),
        }
        lo, hi, src = cicids_window(args.tshark, CIC_DIR / "TrafficLabelling/"
                                    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
        sources["cicids"] = (CIC_DIR / "Friday-WorkingHours.pcap",
                             f"frame.time_relative>={lo:.1f} && frame.time_relative<={hi:.1f} && {src}",
                             {"172.16.0.1"})
        for name, (path, extra, scanners) in sources.items():
            result["reference_response_full_capture"][name] = response_rate(
                args.tshark, path, extra, scanners)

    test_counts = Counter(test_ports)
    result["generated"] = {}
    for sample in args.samples:
        result["generated"][Path(sample).stem] = generated_metrics(
            sample, test_counts, universe)
        print(f"generated {sample} done", flush=True)

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
