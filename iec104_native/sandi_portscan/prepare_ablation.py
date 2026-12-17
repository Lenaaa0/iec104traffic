# coding=utf-8
"""F1/F2/F3 消融语料构建（CICIDS 只做一次 tshark 扫描，变体在 Python 内过滤）。

变体：
    f1  = 清洗窗口 + 毫秒 gap 值（只含 F1：剔除 LoIC 污染）
    f2  = 完整窗口 + 微秒 gap 值（只含 F2：微秒编码）
    f12 = 清洗窗口 + 微秒 gap 值（F1+F2；与当前主语料一致）
每个变体按相同逻辑切 train/validation/test 并保存 pools_us.json。
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .prepare_multi import (CIC_DIR, CTU_DIR, SANDI_PCAP, cicids_window,
                            encode_run, tshark_env, dump)
from .schema import ROUND_GAP_US

ROOT_OUT = Path(__file__).resolve().parents[2] / "iec104_native/output/sandi_portscan"


def build_variant(rows, gap_unit, out):
    """rows = [(t, port)]；gap_unit in {us, ms}。"""
    cuts = (int(len(rows) * .7), int(len(rows) * .85))
    ports_all = Counter(p for _, p in rows)
    ports_fit = Counter(p for _, p in rows[:cuts[1]])
    # 微秒 gap 池只从 train+validation 部分取（保持留出独立）。
    fit = rows[:cuts[1]]
    fit_gaps = [0] + [round(1e6 * (b - a)) for (a, _), (b, _) in zip(fit, fit[1:])]
    pools = dict(burst_us=[], idle_us=[], round_sizes=[])
    size, seen_flag = 0, False
    for g in fit_gaps:
        if not seen_flag:
            seen_flag = True
            size = 1
            continue
        if g >= ROUND_GAP_US:
            pools["round_sizes"].append(size)
            pools["idle_us"].append(g)
            size = 1
        else:
            pools["burst_us"].append(g)
            size += 1
    pools["round_sizes"].append(size)
    out.mkdir(parents=True, exist_ok=True)
    for split, part in zip(("train", "validation", "test"),
                           (rows[:cuts[0]], rows[cuts[0]:cuts[1]], rows[cuts[1]:])):
        probes = [(part[0][0], part[0][1], 0)]
        prev = part[0][0]
        for t, port in part[1:]:
            gap = round(1e6 * (t - prev)) if gap_unit == "us" else round(1000 * (t - prev))
            probes.append((t, port, gap))
            prev = t
        runs, cur = [], [probes[0]]
        for item in probes[1:]:
            if item[2] >= ROUND_GAP_US:
                runs.append(cur)
                cur = []
            cur.append(item)
        runs.append(cur)
        payload = [dict(tokens=list(t), boundaries=list(b)) for t, b in
                   (encode_run(r) for r in runs)]
        (out / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in payload), encoding="utf-8")
    (out / "pools_us.json").write_text(json.dumps(pools), encoding="utf-8")
    # 轮数：整份语料按 >=1s 空隙切分的轮次数（供 train.py 报告用）。
    all_gaps = [0] + [round(1e6 * (b - a)) for (a, _), (b, _) in zip(rows, rows[1:])]
    n_rounds = 1 + sum(1 for g in all_gaps[1:] if g >= ROUND_GAP_US)
    manifest = dict(
        probes=len(rows), rounds=n_rounds,
        per_split=dict(probes={"train": cuts[0], "validation": cuts[1] - cuts[0],
                               "test": len(rows) - cuts[1]}),
        ports=sorted(ports_all), distinct_ports=len(ports_all),
        port_frequency_map={str(p): c for p, c in ports_fit.items()},
        gap_unit=gap_unit,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"variant {out.name}: {len(rows)} probes, gap_unit={gap_unit}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tshark", default=None)
    args = parser.parse_args()
    tshark = args.tshark or str(Path("/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark"))

    # 各来源 dump 一次；CICIDS 用完整窗口（清洗窗口是其子集，Python 内过滤）。
    lo, hi, src = cicids_window(tshark, CIC_DIR / "TrafficLabelling/"
                                "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
    cic_full = dump(tshark, CIC_DIR / "Friday-WorkingHours.pcap",
                    f"frame.time_relative>={lo:.1f} && frame.time_relative<={hi:.1f} && {src}")
    # 清洗边界：LoIC 风暴起点（pcap 实测 14:00 后约 116 分钟，官方 15:56）。
    clean_cut = lo + 116 * 60
    cic_clean = [(t, p) for t, p in cic_full if t <= clean_cut]
    print(f"cicids full={len(cic_full)} clean={len(cic_clean)}", flush=True)

    rows = []
    def add(name, data):
        rows.extend(data)
    add("sandi", dump(tshark, SANDI_PCAP))
    for pcap in sorted(CTU_DIR.glob("*portscan*.pcap")):
        add(pcap.stem, dump(tshark, pcap))

    build_variant(rows + cic_clean, "ms", ROOT_OUT / "ablation_f1")
    build_variant(rows + cic_full, "us", ROOT_OUT / "ablation_f2")
    build_variant(rows + cic_clean, "us", ROOT_OUT / "ablation_f12")


if __name__ == "__main__":
    main()
