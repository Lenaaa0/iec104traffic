"""Train a learned per-sample timing pointer for tamper selection.

This is the auxiliary learned pointer allowed by the user; it consumes the
ChatGLM2 condition's start/end plus normal sample timestamps.  It is a neural
network, not a hand-written threshold rule.  Ensemble logits and a validation
tuned threshold are stored with the new independent weights.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/pointer_scale"
OUT = ROOT / "iec104_native/output/tamper_v1/time_pointer_v1.pt"


def load_split(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    xs, ys, chunks = [], [], []
    for row in rows:
        xs.extend(row["features"])
        ys.extend(row["mask"])
        chunks.append((len(ys) - len(row["mask"]), len(ys), row["mask"]))
    return (torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32), chunks)


def make_model(hidden: int):
    return nn.Sequential(
        nn.Linear(4, hidden), nn.GELU(),
        nn.Linear(hidden, hidden), nn.GELU(),
        nn.Linear(hidden, hidden // 2), nn.GELU(),
        nn.Linear(hidden // 2, 1),
    )


@torch.inference_mode()
def predict(models, x, device, threshold):
    logits = torch.zeros(len(x), device=device)
    for model in models:
        logits += model(x).squeeze(-1)
    logits /= len(models)
    return (torch.sigmoid(logits) >= threshold).float(), logits


def metrics(models, x, chunks, device, threshold):
    pred, _ = predict(models, x, device, threshold)
    sample = float((pred == 0).float().mean()) if False else None
    off = 0
    exact = 0
    positives = 0
    for a, b, mask in chunks:
        p = pred[a:b].detach().cpu()
        e = torch.tensor(mask, dtype=torch.float32)
        exact += int(bool((p == e).all()))
        positives += bool(sum(mask))
    return exact / len(chunks), positives / len(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    device = "cuda"
    tx, ty, _ = load_split(args.data_dir / "train.jsonl")
    vx, vy, vchunks = load_split(args.data_dir / "validation.jsonl")
    testx, testy, tchunks = load_split(args.data_dir / "test.jsonl")
    tx, ty, vx, vy, testx, testy = [x.to(device) for x in (tx, ty, vx, vy, testx, testy)]
    models = []
    then = time.monotonic()
    for seed in range(args.seeds):
        torch.manual_seed(100 + seed)
        model = make_model(args.hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        for step in range(args.steps):
            idx = torch.randint(len(tx), (args.batch,), device=device)
            opt.zero_grad()
            loss = loss_fn(model(tx[idx]).squeeze(-1), ty[idx])
            loss.backward()
            opt.step()
        models.append(model)
        print(f"seed {seed} done elapsed={time.monotonic()-then:.1f}s", flush=True)
    # select threshold by chunk-exact on validation
    best_threshold, best_exact = 0.5, -1.0
    for th in [i / 100 for i in range(20, 91)]:
        exact, _ = metrics(models, vx, vchunks, device, th)
        if exact > best_exact:
            best_threshold, best_exact = th, exact
    val_exact, val_positive = metrics(models, vx, vchunks, device, best_threshold)
    test_exact, test_positive = metrics(models, testx, tchunks, device, best_threshold)
    print({"threshold": best_threshold, "val_chunk_exact": val_exact,
           "test_chunk_exact": test_exact, "val_positive_chunk_rate": val_positive,
           "test_positive_chunk_rate": test_positive, "hidden": args.hidden,
           "seeds": args.seeds, "steps": args.steps}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": "time_pointer_mlp_v1", "feature_spec":
                ["sample_t_ms/1000", "condition_start_ms/1000", "condition_end_ms/1000",
                 "sample_index/(sample_count-1)"],
                "hidden": args.hidden, "models": [m.cpu().state_dict() for m in models],
                "threshold": best_threshold, "validation_chunk_exact": val_exact,
                "test_chunk_exact": test_exact, "seeds": args.seeds, "steps": args.steps},
               args.out)
    print({"out": str(args.out)})


if __name__ == "__main__":
    main()
