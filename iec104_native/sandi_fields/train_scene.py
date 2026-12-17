"""Jointly fine-tune the field model on normal + flood with a scene condition token.

The scene token (SCENE_NORMAL / SCENE_FLOOD) is prepended before the station token
so a single shared weight can sample both scenario direction/cot/gap/typeid
distributions from the same station vocabulary.
"""
import argparse
import gzip
import math
import pickle
import random
import time
from bisect import bisect_right
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .events import CONTEXT, VOCAB, runs
from .context import REPRESENTATIONS
from .training_windows import training_windows
from .model import MODEL_PATH, OUT, FieldModel

ROOT = Path(__file__).resolve().parents[2]
NORMAL_DATA = ROOT / "iec104_native/output/sandi2/sandi2.data.gz"
FLOOD_DATA = ROOT / "iec104_native/output/sandi_flood/flood.data.gz"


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
            samples.append([tokens[0], tokens[1], *tokens[start:end]])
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


def load_init(model, init_path):
    state = torch.load(init_path, map_location="cpu", weights_only=True)["weights"]
    old_vocab = state["input.weight"].shape[0]
    own = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(compatible, strict=False)  # loads LoRA; input/output handled below
    with torch.no_grad():
        model.input.weight[:old_vocab].copy_(state["input.weight"])
        model.output.weight[:old_vocab].copy_(state["output.weight"])
        model.output.bias[:old_vocab].copy_(state["output.bias"])
    return old_vocab


def train(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    then = time.monotonic()
    with gzip.open(NORMAL_DATA, "rb") as f:
        n_layouts, n_groups, _ = pickle.load(f)
    with gzip.open(FLOOD_DATA, "rb") as f:
        f_layouts, f_groups, _ = pickle.load(f)

    normal_runs, n_types = runs(n_layouts, n_groups[0], args.representation, scene=0)
    normal_val, _ = runs(n_layouts, n_groups[1], args.representation, scene=0)
    # Flood: hold out the last 2 train streams for in-distribution validation
    # (the time-based split puts type-1 single-point streams in val/test, which
    # is out-of-distribution for the type 13/34/36 cyclic telemetry we train on).
    f_train_group = f_groups[0][:-2]
    f_val_group = f_groups[0][-2:]
    flood_runs, f_types = runs(f_layouts, f_train_group, args.representation, scene=1)
    flood_val, _ = runs(f_layouts, f_val_group, args.representation, scene=1)

    normal_train = training_windows(n_layouts,n_groups[0],scene=0,representation=args.representation)
    flood_train = training_windows(f_layouts,f_train_group,scene=1,representation=args.representation)
    n_val = training_windows(n_layouts,n_groups[1],scene=0,representation=args.representation)
    f_val = training_windows(f_layouts,f_val_group,scene=1,representation=args.representation)
    val = rng.sample(n_val, min(len(n_val), 96)) + rng.sample(f_val, min(len(f_val), 96))
    print(dict(normal_streams=len(n_groups[0]), flood_streams=len(f_groups[0]),
               normal_windows=len(normal_train), flood_windows=len(flood_train),
               validation_windows=len(val), normal_types=sorted(n_types), flood_types=sorted(f_types),
               representation=args.representation), flush=True)

    model = FieldModel(args.model_path)
    old_vocab = load_init(model, args.init)
    print(f"init from {args.init} (old_vocab={old_vocab}, new_vocab={VOCAB})", flush=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    warmup = max(1, args.steps // 12)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 + s) / warmup if s < warmup else
        .25 + .75 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))) / 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = math.inf
    rng.shuffle(normal_train)
    rng.shuffle(flood_train)
    half = max(1, args.batch // 2)
    for step in range(1, args.steps + 1):
        npos = (step - 1) * half % len(normal_train)
        fpos = (step - 1) * half % len(flood_train)
        samples = normal_train[npos:npos + half] + flood_train[fpos:fpos + half]
        cost, n = objective(model, samples)
        loss = cost / n
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        opt.step()
        schedule.step()
        if step == 1 or step % 25 == 0:
            print(f"step {step} train {loss.item():.5f} time {time.monotonic() - then:.1f}s", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            score = evaluate(model, val, args.batch)
            n_score = evaluate(model, n_val[:64], args.batch) if n_val else float("nan")
            f_score = evaluate(model, f_val[:64], args.batch) if f_val else float("nan")
            print(f"step {step} val {score:.5f} (normal {n_score:.5f} / flood {f_score:.5f})", flush=True)
            if score < best:
                best = score
                temp = args.out.with_suffix(".pending")
                torch.save(dict(weights=model.weights(), step=step, validation=score, seed=args.seed,
                                representation=args.representation, scene_conditioned=True,
                                init=str(args.init)), temp)
                temp.replace(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "scene.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--init", type=Path, default=OUT / "v2/delta.pt")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="delta")
    train(parser.parse_args())
