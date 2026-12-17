# coding=utf-8
"""时序坍缩与端口模式坍缩的诊断：对比训练数据与模型输出的 token 级分布。

输出：
  - gap 值分布（ms 整数）与零 gap 占比：训练语料 vs 模型采样（多温度/argmax）
  - gap 三字节的逐字节条件分布
  - 端口频率 top10 与最大占比：训练语料 vs 模型输出
  - 同端口连续重复：最长连串、连串长度分布（训练语料各来源 vs 模型输出）
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from .model import MODEL_PATH, OUT, load
from .generate import Generator, domain_ports
from .schema import START


def corpus_stats(data_dir):
    """训练+验证语料的 gap/端口/连串统计（按 token 解码）。"""
    gaps, ports = [], []
    runs = []
    for name in ("train.jsonl", "validation.jsonl"):
        for line in (data_dir / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            tokens, boundaries = item["tokens"], item["boundaries"]
            for i, idx in enumerate(boundaries):
                gap = int.from_bytes(bytes(tokens[idx + 1:idx + 5]), "big")
                port = int.from_bytes(bytes(tokens[idx + 4:idx + 6]), "big")
                gaps.append(gap)
                ports.append(port)
            runs.append([int.from_bytes(bytes(tokens[idx + 4:idx + 6]), "big")
                         for idx in boundaries])
    return dict(
        probes=len(gaps),
        gap_zero_share=sum(1 for g in gaps if g == 0) / len(gaps),
        gap_dist=Counter(gaps),
        port_top10=Counter(ports).most_common(10),
        port_max_share=Counter(ports).most_common(1)[0][1] / len(ports),
        streaks=streak_stats(runs),
    )


def streak_stats(runs):
    """同端口连续重复统计（按轮切分后的序列列表）。"""
    lens = []
    for run in runs:
        cur = 1
        for a, b in zip(run, run[1:]):
            if a == b:
                cur += 1
            else:
                lens.append(cur)
                cur = 1
        lens.append(cur)
    lens.sort()
    return dict(mean=round(sum(lens) / len(lens), 2) if lens else None,
                median=lens[len(lens) // 2] if lens else None,
                p90=lens[int(len(lens) * .9)] if lens else None,
                max=max(lens) if lens else None,
                share_singleton=sum(1 for l in lens if l == 1) / len(lens) if lens else None)


def model_stats(adapter, count, temperature, seed, manifest):
    model = load(adapter)
    gen = Generator(model, temperature, domain_ports(manifest))
    probes, _ = gen.sequence(count, None, seed)
    gaps = [g for g, _ in probes]
    ports = [p for _, p in probes]
    runs = [[p for _, p in probes]]
    return dict(
        temperature=temperature,
        probes=len(probes),
        gap_zero_share=sum(1 for g in gaps if g == 0) / len(gaps),
        gap_dist=Counter(gaps),
        port_top10=Counter(ports).most_common(10),
        port_max_share=Counter(ports).most_common(1)[0][1] / len(ports),
        streaks=streak_stats(runs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter-v3.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--out", type=Path, default=OUT / "diagnosis.json")
    args = parser.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    result = dict(corpus=corpus_stats(args.data))
    result["model"] = {}
    for t in (.75, 1.0, 0.0):
        stats = model_stats(args.adapter, args.count, t, args.seed, manifest)
        result["model"][str(t)] = stats
        print(json.dumps(stats, ensure_ascii=False), flush=True)

    def compact(d, keys=("gap_zero_share", "port_top10", "port_max_share", "streaks")):
        return {k: d[k] for k in keys}
    result["summary"] = dict(corpus=compact(result["corpus"]),
                             model={k: compact(v) for k, v in result["model"].items()})
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
