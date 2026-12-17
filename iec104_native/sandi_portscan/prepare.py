# coding=utf-8
"""从 SANDI 端口扫描抓包构建 token 语料（tshark -2 重组 → 按轮间空隙切轮 → 编码 → 切分）。

轮间空隙阈值 1 秒；轮按时间顺序 70/15/15 切 train/valid/test。
每条探测编码为 [START, gap×3, port×2]，gap 为与上一条探测的时间差（毫秒），
首条探测的 gap 为抓包内此前的空闲时长。
"""
import argparse
import json
import os
import subprocess
from array import array
from collections import Counter
from pathlib import Path

from iec104_native.sandi2.learn import ROOT

from .schema import CONTEXT, ROUND_GAP_US, START, encode_probe

WIRESHARK = Path("/root/autodl-tmp/users/zln/.local/opt/tshark/usr")
PCAP = Path("/root/autodl-tmp/users/zln/data/sandi2024/raw_iec104/raw/iec104/"
            "attack-data/capture104-portscanattack.pcap")
OUT = ROOT / "iec104_native/output/sandi_portscan"


def dump(tshark):
    env = os.environ.copy()
    if Path(tshark) == WIRESHARK / "bin/tshark":
        env["LD_LIBRARY_PATH"] = str(WIRESHARK / "lib/x86_64-linux-gnu") + os.pathsep + \
            env.get("LD_LIBRARY_PATH", "")
    args = [tshark, "-2", "-n", "-r", str(PCAP),
            "-Y", "tcp.flags.syn==1 && tcp.flags.ack==0",
            "-T", "fields", "-e", "frame.time_relative", "-e", "tcp.dstport"]
    rows = []
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2 or not parts[1]:
                continue
            rows.append((float(parts[0]), int(parts[1])))
    return rows


def encode_run(probes):
    """一条轮 = 一串探测 token；gap 取与上一条探测（跨轮）的时间差（毫秒）。"""
    tokens = array("H")
    boundaries = []
    for _, port, gap_ms in probes:
        boundaries.append(len(tokens))
        tokens.append(START)
        tokens.extend(encode_probe(gap_ms, port))
    return tokens, boundaries


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    rows = dump(args.tshark)
    print(f"probes={len(rows)}", flush=True)

    probes = [(rows[0][0], rows[0][1], 0.0)]  # (t, port, gap_ms)
    prev = rows[0][0]
    for t, port in rows[1:]:
        probes.append((t, port, round(1e6 * (t - prev))))
        prev = t

    rounds = []
    cur = [probes[0]]
    for item in probes[1:]:
        if item[2] >= ROUND_GAP_US:
            rounds.append(cur)
            cur = []
        cur.append(item)
    rounds.append(cur)
    print(f"rounds={len(rounds)} sizes[min,med,max]="
          f"{min(map(len, rounds))},{sorted(map(len, rounds))[len(rounds) // 2]},{max(map(len, rounds))}",
          flush=True)

    encoded = [encode_run(r) for r in rounds]
    n = len(encoded)
    splits = {"train": encoded[: int(n * .7)], "validation": encoded[int(n * .7): int(n * .85)],
              "test": encoded[int(n * .85):]}
    ports = sorted({p for _, p, _ in probes})
    gaps = sorted(g for _, _, g in probes[1:])
    round_gaps = [g for g in gaps if g >= ROUND_GAP_MS]
    burst_gaps = [g for g in gaps if g < ROUND_GAP_MS]
    for split, items in splits.items():
        payload = [dict(tokens=list(t), boundaries=list(b)) for t, b in items]
        (args.out / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in payload), encoding="utf-8")
    manifest = dict(
        source=str(PCAP), probes=len(probes), rounds=len(rounds),
        round_sizes=[len(r) for r in rounds],
        per_split=dict(rounds={k: len(v) for k, v in splits.items()},
                       probes={k: sum(len(b) for _, b in v) for k, v in splits.items()}),
        ports=ports, distinct_ports=len(ports),
        gap_ms=dict(median=sorted(gaps)[len(gaps) // 2] if gaps else None,
                    p90=sorted(gaps)[int(len(gaps) * .9)] if gaps else None,
                    max=gaps[-1] if gaps else None),
        round_gap_ms=dict(median=sorted(round_gaps)[len(round_gaps) // 2] if round_gaps else None,
                          min=round_gaps[0] if round_gaps else None,
                          max=round_gaps[-1] if round_gaps else None),
        burst_gap_ms=dict(median=sorted(burst_gaps)[len(burst_gaps) // 2] if burst_gaps else None,
                          p90=sorted(burst_gaps)[int(len(burst_gaps) * .9)] if burst_gaps else None,
                          max=burst_gaps[-1] if burst_gaps else None),
        port_frequency=[list(c) for c in Counter(p for _, p, _ in probes).most_common(50)],
        context_probes=CONTEXT,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("ports", "round_sizes")},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--tshark", default=str(WIRESHARK / "bin/tshark"))
    prepare(parser.parse_args())
