# coding=utf-8
"""端口扫描字段模型的自回归采样：模型只决定 gap（毫秒）与目的端口，
SYN 构造、固定源、轮次边界（gap>=1s）等结构件留在生成器。

采样模式与 sandi_fields.Generator 一致：字段域生成器产出候选 token，
模型在候选中按 temperature 做 softmax 采样；单元素域直接固定。
KV cache 每 CONTEXT 条探测重置一次，避免超长上下文。
"""
import json
import random
from pathlib import Path

import torch

from .model import MODEL_PATH, OUT, PortscanModel, load
from .schema import CONTEXT, MAX_GAP_US, START, select_probe


class Generator:
    def __init__(self, model, temperature=0.75, ports=(), gap_cap=None):
        self.model = model
        self.temperature = temperature
        self.ports = tuple(ports)
        self.gap_cap = gap_cap if gap_cap is not None else MAX_GAP_US

    @torch.inference_mode()
    def sequence(self, count, rng, seed=None):
        """采样 count 条探测，返回 [(gap_us, port), ...]，以及采样统计。"""
        if seed is not None:
            rng = torch.Generator(device="cuda").manual_seed(seed)
        timing = getattr(self.model, "timing_profile", None)
        timing_seed = seed if seed is not None else int(torch.randint(0, 2**31-1, (), device="cuda", generator=rng).item())
        planned_gaps = timing.sample(count, timing_seed, self.gap_cap) if timing else None
        probes = []
        stats = dict(fixed_tokens=0, sampled_tokens=0, timing=timing.metadata() if timing else None)
        pending, cache, position = [], None, 0
        for i in range(count):
            if i % CONTEXT == 0:
                pending, cache, position = [], None, 0
            pending.append(START)
            record = []
            renewal_boundary = planned_gaps is not None and (i == 0 or planned_gaps[i] >= 1_000_000)
            cap = self.gap_cap if renewal_boundary or planned_gaps is None else min(self.gap_cap, 999999)
            grammar = select_probe(self.ports, cap)
            domain = next(grammar)
            while True:
                if renewal_boundary and len(record) < 4:
                    fixed = planned_gaps[i].to_bytes(4, "big")[len(record)]
                    if fixed not in domain:raise ValueError("Scheduled scan gap outside grammar domain")
                    domain = (fixed,)
                if len(domain) == 1:
                    token = domain[0]
                    stats["fixed_tokens"] += 1
                else:
                    x = torch.tensor([pending], device="cuda")
                    pos = torch.arange(position, position + len(pending), device="cuda").unsqueeze(0)
                    logits, cache = self.model(x, cache, pos, use_cache=True, last=True)
                    position += len(pending)
                    pending = []
                    allowed = torch.tensor(domain, device="cuda")
                    choices = logits[0, -1][allowed]
                    if self.temperature > 0:
                        weights = (choices / self.temperature).softmax(-1)
                        token = domain[torch.multinomial(weights, 1, generator=rng).item()]
                    else:
                        token = domain[choices.argmax().item()]  # 温度<=0 时取 argmax
                    stats["sampled_tokens"] += 1
                pending.append(token)
                record.append(token)
                try:
                    domain = grammar.send(token)
                except StopIteration as done:
                    gap, port = done.value
                    probes.append((gap, port))
                    break
        return probes, stats


def domain_ports(manifest):
    ports = manifest["ports"]
    if 2404 not in ports:
        ports = sorted([*ports, 2404])
    return tuple(ports)


def empirical_pools(data_dir):
    """从训练语料提取经验分布：端口频率、轮内 gap、轮间 gap、轮大小。"""
    import numpy as np
    pools = dict(ports=[], weights=[], burst_gaps=[], idle_gaps=[], round_sizes=[])
    counts = {}
    for name in ("train.jsonl", "validation.jsonl"):
        for line in (data_dir / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            tokens, boundaries = item["tokens"], item["boundaries"]
            seen = False
            size = 0
            for idx in boundaries:
                gap = int.from_bytes(bytes(tokens[idx + 1:idx + 4]), "big")
                port = int.from_bytes(bytes(tokens[idx + 4:idx + 6]), "big")
                counts[port] = counts.get(port, 0) + 1
                if not seen:
                    seen = True
                    if gap >= 1_000_000:
                        pools["idle_gaps"].append(gap)
                elif gap >= 1_000_000:
                    if size:
                        pools["round_sizes"].append(size)
                    size = 0
                    pools["idle_gaps"].append(gap)
                else:
                    pools["burst_gaps"].append(gap)
                size += 1
            if size:
                pools["round_sizes"].append(size)
    ports = sorted(counts)
    pools["ports"] = ports
    pools["weights"] = np.array([counts[p] for p in ports], dtype=float)
    pools["weights"] /= pools["weights"].sum()
    return pools


def empirical_plans(counts, rounds, data_dir, seed):
    """结构化经验采样：每轮按频率加权不重复抽端口，轮内/轮间 gap 分池微秒级采样。"""
    import numpy as np
    rng = random.Random(seed)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    pools = json.loads((data_dir / "pools_us.json").read_text(encoding="utf-8"))
    ports = manifest["ports"]
    weights = np.array([manifest["port_frequency_map"].get(str(p), 0)
                        for p in ports], dtype=float)
    if weights.sum() == 0:
        weights = np.ones(len(ports))
    weights /= weights.sum()
    src_port = rng.randrange(30000, 64000)
    plans = []
    for count in counts:
        probes = []
        remaining = count * rounds
        first = True
        while remaining > 0:
            sizes = pools["round_sizes"] or [1]
            size = min(remaining, max(1, int(rng.choice(sizes))))
            picked = np.random.default_rng(rng.randrange(1 << 30)).choice(
                ports, size=size, replace=False, p=weights).tolist()
            for k, port in enumerate(picked):
                if first:
                    gap_us = 0
                    first = False
                elif k == 0:
                    gap_us = int(rng.choice(pools["idle_us"] or [6_000_000]))
                else:
                    gap_us = int(rng.choice(pools["burst_us"] or [2_000]))
                probes.append((gap_us, port))
            remaining -= size
        plans.append(probes)
    return plans, src_port


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--temperature", type=float, default=.75)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    model = load(args.adapter, args.model_path)
    gen = Generator(model, args.temperature, domain_ports(manifest))
    probes, stats = gen.sequence(args.count, None, args.seed)
    from collections import Counter
    print(json.dumps(dict(count=len(probes), stats=stats,
                          distinct_ports=len(set(p for _, p in probes)),
                          gaps_ms_median=sorted(g for g, _ in probes)[len(probes) // 2],
                          round_starts=sum(1 for g, _ in probes if g >= 1_000_000),
                          top_ports=Counter(p for _, p in probes).most_common(10)),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
