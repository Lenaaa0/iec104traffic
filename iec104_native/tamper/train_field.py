"""Train the new condition-to-edit ChatGLM2 field model on tamper trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .field_model import MODEL_PATH, TamperFieldModel, load_scene_init, load_tamper_weights
from .schema import VOCAB

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory/tokenized"
OUT = ROOT / "iec104_native/output/tamper_v1/trajectory_model"


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def make_batches(rows: list[dict], batch: int, rng: random.Random, train: bool) -> list[list[int]]:
    order = list(range(len(rows)))
    if train:
        rng.shuffle(order)
    order.sort(key=lambda i: len(rows[i]["input_ids"]))
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    if train:
        rng.shuffle(batches)
    return batches


def tensor_batch(rows: list[dict], indices: list[int]):
    batch = [rows[i] for i in indices]
    width = max(len(row["input_ids"]) for row in batch)
    tokens = torch.zeros((len(batch), width), dtype=torch.long, device="cuda")
    labels = torch.full((len(batch), width), -100, dtype=torch.long, device="cuda")
    attention = torch.zeros((len(batch), width), dtype=torch.long, device="cuda")
    weights = torch.zeros((len(batch), width), dtype=torch.float32, device="cuda")
    for b, row in enumerate(batch):
        x = row["input_ids"]
        y = row["labels"]
        if len(x) != len(y):
            raise ValueError("input_ids and labels must have equal lengths")
        tokens[b, :len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
        labels[b, :len(y)] = torch.tensor(y, dtype=torch.long, device="cuda")
        attention[b, :len(x)] = 1
        if "label_weights" in row:
            w = row["label_weights"]
            if len(w) != len(y):
                raise ValueError("label_weights and labels must have equal lengths")
            weights[b, :len(w)] = torch.tensor(w, dtype=torch.float32, device="cuda")
        else:
            weights[b, :len(y)] = (torch.tensor(y, device="cuda") != -100).float()
    return tokens, labels, attention, weights


def objective(model: TamperFieldModel, rows: list[dict], indices: list[int]):
    tokens, labels, attention, weights = tensor_batch(rows, indices)
    logits, _ = model(tokens, attention_mask=attention)
    flat_logits = logits.reshape(-1, VOCAB)
    flat_labels = labels.reshape(-1)
    flat_weights = weights.reshape(-1)
    valid = flat_labels != -100
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        raise RuntimeError("batch has no target tokens")
    per_token = cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="none")
    denom = flat_weights.sum()
    if float(denom.item()) <= 0:
        raise RuntimeError("batch has no positive label weights")
    loss_sum = (per_token * flat_weights).sum()
    predictions = flat_logits.argmax(dim=-1)
    accuracy = float((predictions[valid] == flat_labels[valid]).float().mean().item())
    return loss_sum, float(denom.item()), accuracy


@torch.inference_mode()
def evaluate(model: TamperFieldModel, rows: list[dict], batch: int) -> tuple[float, float]:
    model.eval()
    total = 0.0
    count = 0
    correct = 0
    for indices in make_batches(rows, batch, random.Random(0), train=False):
        loss_sum, n, accuracy = objective(model, rows, indices)
        total += float(loss_sum.item())
        count += n
        correct += int(round(accuracy * n))
    model.train()
    if count == 0:
        raise RuntimeError("empty validation split")
    return total / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT / "tamper_field_v1.pt")
    parser.add_argument("--init", type=Path, default=ROOT / "iec104_native/output/sandi_fields/scene.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    parser.add_argument("--output-format", choices=("edit_list", "range", "full", "full_marked"), default="edit_list")
    parser.add_argument("--lora-layers", type=int, default=12)
    parser.add_argument("--pre-seq-len", type=int, default=0)
    parser.add_argument("--prefix-path", type=Path)
    parser.add_argument("--prefix-lr", type=float, default=None)
    parser.add_argument("--lora-mlp", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    train_rows = load_rows(args.data_dir / "train.jsonl", args.max_train or None)
    val_rows = load_rows(args.data_dir / "validation.jsonl", args.max_val or None)
    if not train_rows or not val_rows:
        raise RuntimeError("empty training or validation split")

    pre_seq_len = args.pre_seq_len or None
    model = TamperFieldModel(model_path=args.model_path, lora_layers=args.lora_layers,
                             pre_seq_len=pre_seq_len, prefix_path=args.prefix_path,
                             lora_mlp=args.lora_mlp)
    init_meta = None
    if args.resume:
        resume_meta = load_tamper_weights(model, args.resume)
        init_meta = {"resume": resume_meta}
    elif args.init and str(args.init).lower() not in ("none", "null", ""):
        init_meta = load_scene_init(model, args.init)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    prefix_params = [p for name, p in model.named_parameters()
                     if "prefix_encoder" in name and p.requires_grad]
    other_params = [p for name, p in model.named_parameters()
                    if "prefix_encoder" not in name and p.requires_grad]
    groups = [{"params": other_params, "lr": args.lr}]
    if prefix_params:
        groups.append({"params": prefix_params, "lr": args.prefix_lr if args.prefix_lr is not None else args.lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, fused=True)
    warmup = max(1, args.steps // 12)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (1 + s) / warmup if s < warmup else
        0.25 + 0.75 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))) / 2
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = math.inf
    last = args.out.with_name(args.out.stem + ".last.pt")
    metadata = {
        "token_schema": "tamper_v1", "seed": args.seed, "batch": args.batch, "lr": args.lr,
        "steps": args.steps, "init": init_meta, "train_examples": len(train_rows),
        "validation_examples": len(val_rows), "output_format": args.output_format,
        "lora_layers": args.lora_layers, "pre_seq_len": pre_seq_len, "lora_mlp": args.lora_mlp,
        "prefix_lr": args.prefix_lr,
        "prefix_init": str(args.prefix_path) if args.prefix_path else None,
        "train_sha256": hashlib.sha256((args.data_dir / "train.jsonl").read_bytes()).hexdigest(),
    }
    print({"train": len(train_rows), "validation": len(val_rows), "init": init_meta,
           "trainable_params": sum(p.numel() for p in params)}, flush=True)
    then = time.monotonic()
    epoch = 0
    batches: list[list[int]] = []
    batch_cursor = 0
    for step in range(1, args.steps + 1):
        if batch_cursor >= len(batches):
            epoch += 1
            batches = make_batches(train_rows, args.batch, rng, train=True)
            batch_cursor = 0
        indices = batches[batch_cursor]
        batch_cursor += 1
        loss_sum, n, accuracy = objective(model, train_rows, indices)
        loss = loss_sum / n
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 25 == 0:
            print(f"step {step} train {float(loss.item()):.5f} token_acc {accuracy:.4f} "
                  f"epoch {epoch} time {time.monotonic() - then:.1f}s", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            valid_loss, valid_acc = evaluate(model, val_rows, args.batch)
            print(f"step {step} val {valid_loss:.5f} token_acc {valid_acc:.4f}", flush=True)
            candidate = {
                "weights": model.weights(), "step": step, "validation": valid_loss,
                "validation_token_accuracy": valid_acc, "metadata": metadata,
                "token_schema": "tamper_v1", "seed": args.seed, "init": init_meta,
                "output_format": args.output_format, "lora_layers": args.lora_layers,
                "pre_seq_len": pre_seq_len, "lora_mlp": args.lora_mlp,
            }
            temp = args.out.with_suffix(args.out.suffix + ".pending")
            torch.save(candidate, temp)
            if valid_loss < best:
                best = valid_loss
                temp.replace(args.out)
            else:
                temp.unlink(missing_ok=True)
            last_temp = last.with_suffix(last.suffix + ".pending")
            torch.save(candidate, last_temp)
            last_temp.replace(last)
    print({"best_validation": best, "out": str(args.out), "last": str(last)}, flush=True)


if __name__ == "__main__":
    main()
