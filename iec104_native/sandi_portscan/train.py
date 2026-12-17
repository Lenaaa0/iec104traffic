# coding=utf-8
"""训练端口扫描字段模型：学 gap（毫秒）与目的端口的分布，不学语法。

语料与窗口逻辑同 sandi_fields/train.py：record 对齐的滑动窗口 + 下一 token 交叉熵。
"""
import argparse
import json
import math
import random
import time
from bisect import bisect_right
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .model import MODEL_PATH, OUT, PortscanModel, load
from .schema import CONTEXT, VOCAB


def read(data_dir):
    runs = []
    for name in ("train.jsonl", "validation.jsonl"):
        items = [json.loads(line) for line in (data_dir / name).read_text(encoding="utf-8").splitlines()]
        runs.append([(item["tokens"], item["boundaries"]) for item in items])
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return runs, manifest


RECORD = 7  # START + gap(4字节) + port(2字节)


def windows(data, width, rng=None, history_dropout=0.12):
    """record 对齐的滑动窗口；history_dropout 概率只保留窗口尾部
    1~3 条 record（打破“复制最近上下文”的自强化，同 sandi_fields 先例）。"""
    samples = []
    for tokens, boundaries in data:
        first = 0
        while first < len(boundaries) - 1:
            start = boundaries[first]
            last = bisect_right(boundaries, start + width, first + 1) - 1
            if last == first:
                last += 1
            end = boundaries[last]
            sample = [tokens[0], *tokens[start:end]]
            if rng is not None and rng.random() < history_dropout:
                keep = rng.randint(1, 3)
                sample = [tokens[0], *tokens[end - RECORD * keep:end]]
            samples.append(sample)
            first = last
    return samples


def objective(net, rows):
    width = max(map(len, rows)) - 1
    x = torch.tensor([r[:-1] + [0] * (width + 1 - len(r)) for r in rows], device="cuda")
    y = torch.tensor([r[1:] + [-100] * (width + 1 - len(r)) for r in rows], device="cuda")
    logits, _ = net(x)
    n = sum(len(r) - 1 for r in rows)
    return cross_entropy(logits.reshape(-1, VOCAB), y.flatten(), reduction="sum"), n


@torch.inference_mode()
def evaluate(net, data, size):
    net.eval()
    total, count = 0.0, 0
    for start in range(0, len(data), size):
        cost, n = objective(net, data[start:start + size])
        total += cost.item()
        count += n
    net.train()
    return total / count


def train(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    then = time.monotonic()
    runs, manifest = read(args.data)
    # 训练窗口 = CONTEXT 条探测 = 7 * CONTEXT 个 token，与生成时的 KV 重置一致。
    width = RECORD * CONTEXT
    dropout = 0.0 if args.no_dropout else 0.12
    all_train = windows(runs[0], width, rng, dropout)
    all_val = windows(runs[1], width)
    val = rng.sample(all_val, min(len(all_val), 128))
    print(dict(train_windows=len(all_train), validation_windows=len(all_val),
               val_sample=len(val), ports=manifest["distinct_ports"],
               probes=manifest["probes"], rounds=manifest["rounds"]), flush=True)
    model = load(args.init, args.model_path) if args.init else PortscanModel(args.model_path)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    warmup = max(1, args.steps // 12)
    opt_schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 + s) / warmup if s < warmup else
        .25 + .75 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))) / 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = math.inf
    rng.shuffle(all_train)
    for step in range(1, args.steps + 1):
        pos = (step - 1) * args.batch % len(all_train)
        samples = all_train[pos:pos + args.batch]
        cost, n = objective(model, samples)
        loss = cost / n
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        opt.step()
        opt_schedule.step()
        if step == 1 or step % 25 == 0:
            print(f"step {step} train {loss.item():.5f} time {time.monotonic() - then:.1f}s", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            score = evaluate(model, val, args.batch)
            print(f"step {step} validation {score:.5f}", flush=True)
            if score < best:
                best = score
                temp = args.out.with_suffix(".pending")
                torch.save(dict(weights=model.weights(), step=step, validation=score, seed=args.seed), temp)
                temp.replace(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--no-dropout", action="store_true",
                        help="关闭训练窗口历史 dropout（F3 消融）")
    train(parser.parse_args())
