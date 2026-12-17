#!/usr/bin/env python
# coding=utf-8
"""生成 TCP 端口扫描（SYN 扫掠）攻击 PCAP，只生成发送端探测，可回读校验。

三种生成模式（--generation）：
    - **auto（默认，= model）**：共享字段采样方式，模型生成目的端口和轮内微秒间隔；
      训练部分的轮次统计调度轮间停顿，不将轮次调度宣称为神经预测。
    - **empirical**：结构化经验采样——每轮按端口频率加权不重复抽端口、
      轮内/轮间 gap 分池采样、轮大小按参考分布。轮次结构完整，作对照与
      兜底；
    - **rule**：固定 2 ms 间隔 + 知名端口表（含 2404）+ 高端口扫掠 + 7.6 秒
      轮间空闲的确定性构造，适配器与语料均缺失时的兜底。

三种模式共同的结构件（与项目洪泛生成器 sender-only 同一思路）：
    - 纯发送端：只发 SYN，不生成任何响应交互；
    - 扫描方固定 192.0.2.10，源端口全程固定（种子 927 决定），仅目标端口变化。

用法::

    python -m iec104_native.scripts.make_portscan_pcap \\
        --ports 1000 --targets 1 --scope total \\
        --out output/portscan.pcap

写完后脚本回读 PCAP 校验：包数等于探测数、全部为 SYN、目的端口在允许域内、
时间戳单调，以及 IP/TCP 校验和（独立一补和实现，不依赖 scapy）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from scapy.all import Ether, IP, TCP, PcapReader, wrpcap

ROOT = Path(__file__).resolve().parents[2]
SCANNER_IP = "192.0.2.10"
SCANNER_MAC = "02:00:00:00:00:02"
TARGET_NET = "198.51.100"
TARGET_MAC_BASE = "02:00:00:00:00:"
IEC104_PORT = 2404
# 知名端口（规则模式）：SANDI 扫描抓包里的常见目标端口 + 常用服务端口，含 2404。
WELL_KNOWN = [1, 7, 21, 22, 23, 25, 53, 80, 135, 139, 143, 389, 443, 445, 587,
              993, 995, 1433, 2404, 3306, 3389, 5432, 5900, 8080, 8443]
PROBE_GAP_MS = 2.0
INTER_ROUND_GAP_MS = 7600.0   # SANDI 参考抓包轮间空隙的中位数
SEED = 927
MAX_PORTS_PER_TARGET = 60000
MAX_TARGETS = 200
MAX_ROUNDS = 50
MAX_MODEL_PROBES = 50000      # 模型模式单次生成上限（采样耗时保护）
ADAPTER = ROOT / "iec104_native/output/sandi_portscan/adapter-v4.pt"
DATA_DIR = ROOT / "iec104_native/output/sandi_portscan"


def port_plan(count):
    """知名端口优先，其余在 1025..65535 上均匀扫掠，去重后仍保持 count 个。"""
    if count <= len(WELL_KNOWN):
        return WELL_KNOWN[:count]
    if count > MAX_PORTS_PER_TARGET:
        raise ValueError(f"单个目标最多扫描 {MAX_PORTS_PER_TARGET} 个端口")
    plan = list(WELL_KNOWN)
    used = set(plan)
    extra = count - len(plan)
    span = 65535 - 1024
    for i in range(extra):
        p = 1025 + i * span // extra
        while p in used:
            p += 1
        if p > 65535:
            raise ValueError("端口数超出可分配范围")
        used.add(p)
        plan.append(p)
    return plan


def target_counts(ports, targets, scope):
    if scope == "each":
        return [ports] * targets
    base, extra = divmod(ports, targets)
    return [base + (i < extra) for i in range(targets)]


def rule_based_plans(counts, rounds, seed=SEED):
    """规则模式：每轮固定 2 ms 间隔、重洗端口顺序，轮间固定空闲。gap 单位微秒。"""
    plan = port_plan(max(counts))
    rng = random.Random(seed)
    src_port = rng.randrange(30000, 64000)
    plans = []
    for count in counts:
        probes = []
        for r in range(rounds):
            order = rng.sample(range(max(counts)), count)
            for k, idx in enumerate(order):
                gap_us = int(INTER_ROUND_GAP_MS * 1000) if (r > 0 and k == 0) \
                    else int(PROBE_GAP_MS * 1000)
                probes.append((gap_us, plan[idx]))
        plans.append(probes)
    return plans, dict(mode="rule-based", src_port=src_port, ports=set(plan[:max(counts)]))


def model_plans(counts, rounds, adapter, temperature, seed):
    """模型模式：gap 与目的端口由 sandi_portscan 适配器自回归采样。"""
    import torch
    from iec104_native.sandi_portscan.generate import Generator, domain_ports
    from iec104_native.sandi_portscan.model import load as load_portscan

    manifest_path = adapter.parent / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = DATA_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = load_portscan(adapter)
    gen = Generator(model, temperature, domain_ports(manifest))
    plans, sampling = [], []
    for t, count in enumerate(counts):
        probes, stats = gen.sequence(count * rounds, None, seed + t)
        plans.append(probes)
        sampling.append(stats)
    torch.cuda.empty_cache()
    src_port = random.Random(seed).randrange(30000, 64000)
    return plans, dict(mode="model", adapter=str(adapter), checkpoint=model.checkpoint, temperature=temperature,
                       src_port=src_port, ports=set(gen.ports), sampling=sampling,
                       inference_runtime=getattr(model,"inference_runtime","bfloat16"))


def build_packets(plans, src_port, wire=None, rng=None):
    """把每条目标机的 [(gap_us, port), ...] 计划写成 SYN 帧序列，时间线跨目标连续。"""
    packets = []
    base = 1700000000.0
    seq = 100000
    from decimal import Decimal
    t_now_us = int(base * 1_000_000)
    profile = (wire or {}).get("scanner") or {}
    local_rng = rng if rng is not None else random.Random(0)
    ttl_dist = profile.get("ttl") or {}
    window_dist = profile.get("window") or {}
    ipid_mode = profile.get("ipid_mode")
    def pick(dist, default):
        if not dist:
            return default
        keys = list(dist)
        weights = list(dist.values())
        return local_rng.choices(keys, weights=weights, k=1)[0]
    for t, probes in enumerate(plans):
        target_ip = f"{TARGET_NET}.{t + 1}"
        target_mac = f"{TARGET_MAC_BASE}{t + 1:02x}"
        for gap_us, port in probes:
            t_now_us += int(gap_us)
            if ipid_mode == "random":
                packet_ip_id = local_rng.randrange(0, 65536)
            elif ipid_mode == "monotonic":
                packet_ip_id = (seq % 65535) + 1
            else:
                packet_ip_id = (seq % 65535) + 1
            syn = (Ether(src=SCANNER_MAC, dst=target_mac)
                   / IP(src=SCANNER_IP, dst=target_ip, id=packet_ip_id, ttl=int(pick(ttl_dist, 64)))
                   / TCP(sport=src_port, dport=port, flags="S", seq=seq,
                         window=int(pick(window_dist, 1024)), options=[("MSS", 1460)]))
            syn.time = Decimal(t_now_us) / 1_000_000
            packets.append(syn)
            seq += 1
    return packets


def _checksum(data):
    """一补和校验：对含校验和字段的数据返回 0 表示正确。"""
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) | data[i + 1]
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def _verify_checksums(raw):
    """独立验证 IPv4 头与 TCP 段校验和（不依赖 scapy 的计算）。"""
    ip = raw[14:]
    ihl = (ip[0] & 0x0F) * 4
    if _checksum(ip[:ihl]) != 0:
        raise AssertionError("IP 头校验和错误")
    if (ip[2] << 8 | ip[3]) != len(ip):
        raise AssertionError("IP 总长度字段与帧长不一致")
    tcp = ip[ihl:]
    pseudo = ip[12:16] + ip[16:20] + bytes([0, 6]) + len(tcp).to_bytes(2, "big")
    if _checksum(pseudo + tcp) != 0:
        raise AssertionError("TCP 校验和错误")


def verify(path, probes, ports_allowed):
    """回读 PCAP 做结构校验，失败抛 AssertionError。"""
    pkts = list(PcapReader(str(path)))
    if len(pkts) != probes:
        raise AssertionError(f"包数 {len(pkts)} 与探测数 {probes} 不一致")
    ports = set()
    t_last = None
    for pkt in pkts:
        _verify_checksums(bytes(pkt))
        ip, tcp = pkt[IP], pkt[TCP]
        f = int(tcp.flags)
        if f != 0x02:
            raise AssertionError(f"出现预期外标志 {f}（发送端应只有 SYN）")
        if t_last is not None and pkt.time < t_last - 1e-9:
            raise AssertionError("时间戳不单调")
        t_last = pkt.time
        ports.add(int(tcp.dport))
    if not ports <= ports_allowed:
        raise AssertionError("目的端口超出允许域")
    return dict(packets=len(pkts), syn=len(pkts), distinct_dst_ports=len(ports),
                checksums_verified=len(pkts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ports", type=int, default=1000, help="端口数（scope=each 时指每个目标）")
    ap.add_argument("--targets", type=int, default=1, help="目标主机数")
    ap.add_argument("--scope", choices=("each", "total"), default="total",
                    help="端口数按每个目标还是按全部目标合计")
    ap.add_argument("--rounds", type=int, default=1,
                    help="扫描轮数（empirical/model 模式为每目标探测数乘数，轮次由 gap 决定）")
    ap.add_argument("--generation", choices=("auto", "model", "empirical", "rule"),
                    default="auto",
                    help="auto=model；模型生成端口/轮内间隔，训练统计调度轮间停顿；rule=固定规则")
    ap.add_argument("--adapter", type=Path, default=ADAPTER,
                    help="sandi_portscan 字段 PEFT 适配器（--generation model 时使用）")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--temperature", type=float, default=.75)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not 1 <= args.targets <= MAX_TARGETS:
        raise SystemExit(f"目标数需在 1..{MAX_TARGETS} 之间")
    if not 1 <= args.rounds <= MAX_ROUNDS:
        raise SystemExit(f"扫描轮数需在 1..{MAX_ROUNDS} 之间")
    if args.ports < 1:
        raise SystemExit("端口数必须是正整数")
    if args.scope == "total":
        per_target, _ = divmod(args.ports, args.targets)
        if per_target < 1:
            raise SystemExit("每个目标至少分配 1 个端口")

    counts = target_counts(args.ports, args.targets, args.scope)
    mode_name = "model" if args.generation == "auto" else args.generation
    if mode_name == "model":
        if not args.adapter.exists():
            raise SystemExit(f"适配器 {args.adapter} 不存在；请先训练，或改用 "
                             f"--generation empirical / rule 兜底")
        if sum(counts) * args.rounds > MAX_MODEL_PROBES:
            raise SystemExit(f"模型模式单次生成上限 {MAX_MODEL_PROBES} 条探测，"
                             f"当前 {sum(counts) * args.rounds} 条")
        plans, mode = model_plans(counts, args.rounds, args.adapter,
                                  args.temperature, args.seed)
    elif mode_name == "empirical":
        from iec104_native.sandi_portscan.generate import empirical_plans
        manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        domain = sorted(set(manifest["ports"]) | {IEC104_PORT})
        plans, src_port = empirical_plans(counts, args.rounds, DATA_DIR, args.seed)
        mode = dict(mode="empirical", src_port=src_port, ports=set(domain),
                    sampled_from=str(DATA_DIR))
    else:
        plans, mode = rule_based_plans(counts, args.rounds, args.seed)

    wire = None
    profile_path = ROOT / "iec104_native/output/wire_profiles.json"
    if profile_path.is_file():
        try:
            wire = json.loads(profile_path.read_text()).get("portscan")
        except (ValueError, OSError):
            wire = None
    packets = build_packets(plans, mode["src_port"], wire=wire, rng=random.Random(args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(args.out), packets)

    try:
        check = verify(args.out, sum(len(p) for p in plans), mode["ports"])
    except AssertionError as exc:
        print(f"[portscan] 回读校验失败: {exc}", flush=True)
        raise SystemExit(1)

    probes = sum(len(p) for p in plans)
    all_ports = [port for plan in plans for _, port in plan]
    gaps_us = sorted(g for plan in plans for g, _ in plan[1:])
    distinct = check["distinct_dst_ports"]
    def pct(xs, q):
        return sorted(xs)[int(len(xs) * q)] if xs else None
    from iec104_native.sample_receipts import probe_summary
    coverage = probe_summary(plans)
    burst_sizes = coverage["segment_sizes"]
    report = {
        "capture": str(args.out),
        "params": {"targets": args.targets, "ports": args.ports, "scope": args.scope,
                   "rounds": args.rounds},
        "generation": mode["mode"],
        "sender_only": True,
        "probes": probes,
        "output_coverage": coverage,
        "scanner_ip": SCANNER_IP,
        "src_port": mode["src_port"],
        "distinct_dst_ports": distinct,
        "dst_port_duplication_factor": round(probes / distinct, 3) if distinct else None,
        "iec104_port_probed": any(p == IEC104_PORT for plan in plans for _, p in plan),
        "iat_us": {"p50": pct(gaps_us, .5), "p90": pct(gaps_us, .9), "p99": pct(gaps_us, .99)},
        "zero_gap_ratio_us": round(sum(1 for g in gaps_us if g == 0) / len(gaps_us), 4)
                              if gaps_us else None,
        "round_starts": sum(1 for plan in plans for g, _ in plan if g >= 1_000_000),
        "burst_sizes": {"min": min(burst_sizes) if burst_sizes else None,
                        "median": pct(burst_sizes, .5),
                        "max": max(burst_sizes) if burst_sizes else None},
        "seed": args.seed,
        "span_s": float(round(max(pkt.time for pkt in packets) - min(pkt.time for pkt in packets), 4)),
        "verify": check,
    }
    if mode["mode"] == "model":
        report["adapter"] = mode["adapter"]
        report["checkpoint"] = mode["checkpoint"]
        report["temperature"] = mode["temperature"]
        report["sampling"] = mode["sampling"]
        report["inference_runtime"] = mode["inference_runtime"]
    elif mode["mode"] == "empirical":
        report["sampled_from"] = mode["sampled_from"]
    args.out.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
