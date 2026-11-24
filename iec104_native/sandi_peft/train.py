"""Fit the continuation adapter on the original SANDI v2 time/stream split."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import CONTEXT, OUT, Schema, batch, read, sequences, windows
from .model import Adapter
from iec104_native.sandi2.learn import ROOT


def loss_sum(logits, labels):
    return F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")


def losses(model, samples):
    ids, summary, stations, layout, gap, pos, keys, attrs, values = batch(samples, "cuda")
    hidden, _ = model.hidden(ids, summary, stations)
    output = model.next_layout(hidden)
    cond = model.conditioned(hidden, layout)
    values = values.masked_fill(keys == 0, -100)
    gap = gap.masked_fill(layout == -100, -100)
    return torch.stack((
        loss_sum(output.flatten(0, 1), layout.flatten()),
        loss_sum(model.next_gap(cond).flatten(0, 1), gap.flatten()),
        loss_sum(model.field_logits(cond, pos, keys, attrs), values),
    )), torch.stack(((layout != -100).sum(), (gap != -100).sum(), (values != -100).sum()))


@torch.inference_mode()
def validate(model, samples, batch_size):
    model.eval()
    total = torch.zeros(3, device="cuda")
    counts = torch.zeros_like(total)
    for start in range(0, len(samples), batch_size):
        cost, n = losses(model, samples[start:start + batch_size])
        total += cost
        counts += n
    model.train()
    return (total / counts.clamp_min(1)).tolist()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    start = time.monotonic()
    layouts, groups, _ = read()
    schema = Schema(layouts, groups[0])
    assert set(schema.types) == {1, 9, 13, 30, 34, 36, 100, 103}, schema.types
    train_rows = windows(sequences(schema, layouts, groups[0]), CONTEXT)
    val_rows = windows(sequences(schema, layouts, groups[1]), CONTEXT)
    print(json.dumps(dict(streams=list(map(len, groups)), train_types=schema.types,
                          train_events=sum(end - first for _, _, first, end in train_rows),
                          train_windows=len(train_rows), validation_windows=len(val_rows))), flush=True)
    model = Adapter(schema, args.model_path, rank=args.rank)
    params = [param for param in model.parameters() if param.requires_grad]
    print("Trainable parameters", sum(param.numel() for param in params), flush=True)
    optim = torch.optim.AdamW(params, lr=args.lr, fused=True)
    warmup = min(40, max(1, args.steps // 10))
    def lr_scale(i):
        if i < warmup:
            return (i + 1) / warmup
        ratio = (i - warmup) / max(1, args.steps - warmup)
        return .20 + .80 * (1 + math.cos(math.pi * ratio)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lr_scale)
    best = math.inf
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    rng.shuffle(train_rows)
    cursor = 0
    for step in range(1, args.steps + 1):
        if cursor + args.batch > len(train_rows):
            rng.shuffle(train_rows)
            cursor = 0
        cost, count = losses(model, train_rows[cursor:cursor + args.batch])
        cursor += args.batch
        means = cost / count.clamp_min(1)
        loss = means.sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training objective at step {step}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        optim.step()
        schedule.step()
        if step == 1 or step % 25 == 0:
            print(f"step {step} train {means.tolist()} seconds {time.monotonic() - start:.1f}", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            scores = validate(model, val_rows, args.batch)
            print(f"step {step} validation {scores}", flush=True)
            score = sum(scores)
            if score < best:
                best = score
                temp = path.with_suffix(".pending")
                torch.save(dict(schema=schema, weights=model.adapter_state(), rank=args.rank,
                                step=step, validation=scores, seed=args.seed), temp)
                temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--lr", type=float, default=0.0008)
    train(parser.parse_args())
