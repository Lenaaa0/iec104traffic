# coding=utf-8
"""多源端口扫描语料：SANDI + CTU-IDSEVAL-6 三段扫描 + CICIDS2017 周五 PortScan 窗口。

旧版 JSONL 按探测位置切分，会跨轮。另写独立的完整轮次划分索引供审计。
每条探测 [START, gap×4字节(微秒), port×2字节]。
"""
import argparse
import json
import os
import subprocess
from array import array
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from iec104_native.sandi2.learn import ROOT

from .schema import CONTEXT, ROUND_GAP_US, START, encode_probe

WIRESHARK = Path("/root/autodl-tmp/users/zln/.local/opt/tshark/usr")
SANDI_PCAP = Path("/root/autodl-tmp/users/zln/data/sandi2024/raw_iec104/raw/iec104/"
                  "attack-data/capture104-portscanattack.pcap")
CTU_DIR = Path("/root/autodl-tmp/users/zln/data/ctu-idseval-6/pcap")
CIC_DIR = Path("/root/autodl-tmp/users/zln/data/cicids2017")
OUT = ROOT / "iec104_native/output/sandi_portscan"
SYN_FILTER = "tcp.flags.syn==1 && tcp.flags.ack==0"


def tshark_env(tshark):
    env = os.environ.copy()
    if Path(tshark) == WIRESHARK / "bin/tshark":
        env["LD_LIBRARY_PATH"] = str(WIRESHARK / "lib/x86_64-linux-gnu") + os.pathsep + \
            env.get("LD_LIBRARY_PATH", "")
    return env


def dump(tshark, path, extra=""):
    env = tshark_env(tshark)
    disp = SYN_FILTER + (f" && {extra}" if extra else "")
    args = [tshark, "-2", "-n", "-r", str(path), "-Y", disp,
            "-T", "fields", "-e", "frame.time_relative", "-e", "tcp.dstport"]
    rows = []
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2 or not parts[1]:
                continue
            rows.append((float(parts[0]), int(parts[1])))
    rows.sort()
    return rows


# CICIDS2017 官方攻击时刻表（ADT，UTC-3）：周五下午 PortScan 14:05–16:16、
# LoIC DDoS 15:56–16:16 与 PortScan 时段重叠。LoIC 对 80 端口发海量 SYN
# （HTTP 连接风暴），混入语料后造成 port 80 模式坍缩（诊断：语料 port 80
# 占 16.7%、最长连串 14,662，而标签中真实 PortScan 的 80 仅占 0.23%）。
# 因此扫描窗口截到 DDoS 开始前（14:00–15:56）。标签 CSV 时间戳有 +13 小时
# 偏移（CICFlowMeter 在 NZ 时区运行所致），窗口用官方时刻表 + pcap epoch 换算。
CICIDS_SCAN_WINDOW_ADT = ("2017-07-07 14:00:00", "2017-07-07 15:56:00")


def cicids_window(tshark, label_path):
    """官方时刻表窗口（相对 pcap 起点秒）+ 扫描方 IP 过滤表达式。"""
    import calendar
    import csv
    scanner_ips = set()
    with open(label_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if "PortScan" in (row.get(" Label", "") or ""):
                scanner_ips.add(row[" Source IP"].strip())
    # pcap 起点用 frame.time_epoch（原始 epoch，与显示时区无关）。
    first = subprocess.run([tshark, "-n", "-r", str(CIC_DIR / "Friday-WorkingHours.pcap"),
                            "-T", "fields", "-e", "frame.time_epoch", "-c", "1"],
                           env=tshark_env(tshark), capture_output=True, text=True).stdout.strip()
    start_epoch = float(first)
    def epoch_of(naive):  # ADT = UTC-3
        return calendar.timegm((datetime.strptime(naive, "%Y-%m-%d %H:%M:%S")
                                + timedelta(hours=3)).timetuple())
    lo = epoch_of(CICIDS_SCAN_WINDOW_ADT[0]) - start_epoch
    hi = epoch_of(CICIDS_SCAN_WINDOW_ADT[1]) - start_epoch
    src_filter = "||".join(f"ip.src=={ip}" for ip in sorted(scanner_ips))
    return lo, hi, f"({src_filter})"


def encode_run(rows):
    tokens = array("H")
    boundaries = []
    for _, port, gap_us in rows:
        boundaries.append(len(tokens))
        tokens.append(START)
        tokens.extend(encode_probe(gap_us, port))
    return tokens, boundaries


def source_runs(rows):
    """(t, port) -> [(t, port, gap_us)] 并切轮（>=1s）-> 编码 run 列表。"""
    probes = [(rows[0][0], rows[0][1], 0)]
    prev = rows[0][0]
    for t, port in rows[1:]:
        probes.append((t, port, round(1e6 * (t - prev))))
        prev = t
    rounds, cur = [], [probes[0]]
    for item in probes[1:]:
        if item[2] >= ROUND_GAP_US:
            rounds.append(cur)
            cur = []
        cur.append(item)
    rounds.append(cur)
    return [encode_run(r) for r in rounds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--tshark", default=str(WIRESHARK / "bin/tshark"))
    parser.add_argument("--skip-sandi", action="store_true")
    parser.add_argument("--skip-ctu", action="store_true")
    parser.add_argument("--skip-cicids", action="store_true")
    parser.add_argument("--cicids-label", type=Path,
                        default=CIC_DIR / "TrafficLabelling/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
    args = parser.parse_args()

    splits = {"train": [], "validation": [], "test": []}
    source_stats = {}
    grouped = {}
    all_ports = Counter()
    fit_ports = Counter()
    pools_us = dict(burst_us=[], idle_us=[], round_sizes=[])

    def add_source(name, rows):
        from .lineage import grouped_ranges
        grouped[name] = grouped_ranges([len(b) for _, b in source_runs(rows)])
        n = len(rows)
        cuts = (int(n * .7), int(n * .85))
        for split, part in zip(("train", "validation", "test"),
                               (rows[:cuts[0]], rows[cuts[0]:cuts[1]], rows[cuts[1]:])):
            splits[split].extend(source_runs(part))
        # 微秒精度 gap 池与端口频率（仅 train+validation，保持留出独立）。
        fit = rows[:cuts[1]]
        gaps_us = [0] + [round(1e6 * (b - a)) for (a, _), (b, _) in zip(fit, fit[1:])]
        size, prev_seen = 0, False
        for g in gaps_us:
            if not prev_seen:
                prev_seen = True
                size = 1
                continue
            if g >= 1_000_000:
                pools_us["round_sizes"].append(size)
                pools_us["idle_us"].append(g)
                size = 1
            else:
                pools_us["burst_us"].append(g)
                size += 1
        pools_us["round_sizes"].append(size)
        source_stats[name] = dict(probes=n, rounds=len(source_runs(rows)))
        for _, port in rows:
            all_ports[port] += 1
        for _, port in fit:
            fit_ports[port] += 1
        print(f"source {name}: probes={n} rounds={len(source_runs(rows))}", flush=True)

    if not args.skip_sandi:
        add_source("sandi", dump(args.tshark, SANDI_PCAP))
    if not args.skip_ctu:
        for pcap in sorted(CTU_DIR.glob("*portscan*.pcap")):
            add_source(f"ctu/{pcap.stem}", dump(args.tshark, pcap))
    if not args.skip_cicids:
        lo, hi, src_filter = cicids_window(args.tshark, args.cicids_label)
        rows = dump(args.tshark, CIC_DIR / "Friday-WorkingHours.pcap",
                    f"frame.time_relative>={lo:.3f} && frame.time_relative<={hi:.3f} && {src_filter}")
        source_stats["cicids"] = dict(window=[round(lo, 1), round(hi, 1)], scanner=src_filter)
        add_source("cicids", rows)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'grouped_split.json').write_text(json.dumps(dict(
        sources=grouped, indices='source-local half-open ranges, zero-based',
        scope='Complete-group index only. Legacy JSONL remains split by probe position.'
    ), indent=2), encoding='utf-8')
    for split, items in splits.items():
        payload = [dict(tokens=list(t), boundaries=list(b)) for t, b in items]
        (args.out / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in payload), encoding="utf-8")
    (args.out / "pools_us.json").write_text(json.dumps(pools_us), encoding="utf-8")
    manifest = dict(
        sources=source_stats,
        probes=sum(s["probes"] for s in source_stats.values()),
        rounds=sum(s["rounds"] for s in source_stats.values()),
        per_split=dict(rounds={k: len(v) for k, v in splits.items()},
                       probes={k: sum(len(b) for _, b in v) for k, v in splits.items()}),
        ports=sorted(all_ports), distinct_ports=len(all_ports),
        port_frequency=[list(c) for c in all_ports.most_common(50)],
        port_frequency_map={str(p): c for p, c in fit_ports.items()},
        context_probes=CONTEXT,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "port_frequency"},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
