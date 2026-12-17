# coding=utf-8
"""端口扫描字段模型验收：模型采样 vs 经验分布基线 vs 留出轮次参考。

三项使用同一套统计口径：不同端口数、gap 分位数（轮内/轮间）、每轮探测数、
前 50 端口频率重合度。留出参考取 manifest 的 test 切分（prepare 时冻结）。
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .generate import Generator, domain_ports, empirical_plans
from .model import MODEL_PATH, OUT, load
from .schema import ROUND_GAP_MS


def round_sizes(gaps):
    sizes, cur = [], 1
    for g in gaps[1:]:
        if g >= 1_000_000:
            sizes.append(cur)
            cur = 1
        else:
            cur += 1
    sizes.append(cur)
    return sizes


def summarize(probes):
    gaps = [g for g, _ in probes]
    ports = [p for _, p in probes]
    burst = sorted(g for g in gaps[1:] if g < 1_000_000)
    idle = sorted(g for g in gaps[1:] if g >= 1_000_000)
    sizes = round_sizes(gaps)
    top = [p for p, _ in Counter(ports).most_common(50)]
    return dict(
        probes=len(probes),
        distinct_ports=len(set(ports)),
        burst_gap_median=burst[len(burst) // 2] if burst else None,
        burst_gap_p90=burst[int(len(burst) * .9)] if burst else None,
        idle_gap_median=idle[len(idle) // 2] if idle else None,
        rounds=len(sizes),
        round_size_median=sorted(sizes)[len(sizes) // 2] if sizes else None,
        round_size_max=max(sizes) if sizes else None,
        top50=top,
    )


def empirical_baseline(count, data_dir, seed):
    """结构化经验采样（与生成器默认模式同一实现）。"""
    plans, _ = empirical_plans([count], 1, data_dir, seed)
    return plans[0]


def evaluate(args):
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    manifest["data"] = args.data
    rng = random.Random(args.seed)

    # 留出参考：test 切分（各源最后 15% 探测）。
    ref_rows = []
    for line in (args.data / "test.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        ref_rows.append((item["tokens"], item["boundaries"]))
    ref_gaps, ref_ports = [], []
    for tokens, boundaries in ref_rows:
        for idx in boundaries:
            ref_gaps.append(int.from_bytes(bytes(tokens[idx + 1:idx + 5]), "big"))
            ref_ports.append(int.from_bytes(bytes(tokens[idx + 4:idx + 6]), "big"))
    ref_probes = list(zip(ref_gaps, ref_ports))
    ref = summarize(ref_probes)

    # 采样上限：模型自回归采样慢（约 15 探测/秒），20k 条足够做分布对比。
    sample_n = min(len(ref_probes), args.max_probes)

    # 经验分布基线（与生成器默认模式同实现、同种子、同探测数）。
    baseline = summarize(empirical_baseline(sample_n, args.data, args.seed))

    # 模型采样。
    model = load(args.adapter, args.model_path)
    gen = Generator(model, args.temperature, domain_ports(manifest))
    model_probes, stats = gen.sequence(sample_n, None, args.seed)
    mine = summarize(model_probes)

    overlap_top50 = len(set(mine["top50"]) & set(ref["top50"])) / len(ref["top50"])
    result = dict(
        adapter=str(args.adapter), seed=args.seed, temperature=args.temperature,
        reference=dict(ref, test_rounds=manifest["per_split"]["rounds"]["test"]),
        empirical_baseline=baseline,
        model=dict(mine, sampling=stats, top50_overlap_with_reference=overlap_top50),
        top50_overlap_empirical=len(set(baseline["top50"]) & set(ref["top50"])) / len(ref["top50"]),
    )
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--temperature", type=float, default=.75)
    parser.add_argument("--max-probes", type=int, default=20000,
                        help="模型与基线采样条数上限（模型采样约 15 条/秒）")
    parser.add_argument("--out", type=Path, default=OUT / "evaluation.json")
    evaluate(parser.parse_args())
