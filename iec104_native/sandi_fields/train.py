"""Train on separate field tokens from the original SANDI time/stream split."""
import argparse
import math
import random
import time
from bisect import bisect_right
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .events import CONTEXT, TYPES, VOCAB, read, runs
from .context import REPRESENTATIONS
from .model import MODEL_PATH, OUT, FieldModel, load


def windows(data, width):
    samples = []
    for tokens, boundaries in data:
        first = 0
        while first < len(boundaries) - 1:
            start = boundaries[first]
            last = bisect_right(boundaries, start + width, first + 1) - 1
            if last == first:
                last += 1
            end = boundaries[last]
            samples.append([tokens[0], *tokens[start:end]])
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
    layouts, groups, _ = read()
    train_runs, types = runs(layouts, groups[0], args.representation)
    valid_runs, _ = runs(layouts, groups[1], args.representation)
    assert types == set(TYPES), types
    all_train = windows(train_runs, CONTEXT)
    all_val = windows(valid_runs, CONTEXT)
    val = rng.sample(all_val, min(len(all_val), 128))
    print(dict(streams=list(map(len, groups)), train_windows=len(all_train), validation_windows=len(val),
               types=sorted(types), representation=args.representation), flush=True)
    model = load(args.init, args.model_path) if args.init else FieldModel(args.model_path)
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
                torch.save(dict(weights=model.weights(), step=step, validation=score, seed=args.seed,
                                representation=args.representation), temp)
                temp.replace(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="legacy")
    train(parser.parse_args())
