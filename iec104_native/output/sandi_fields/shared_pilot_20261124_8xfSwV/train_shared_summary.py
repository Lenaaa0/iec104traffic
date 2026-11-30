"""Joint normal-field and anonymized window-summary pilot. Run from repo root."""
import csv
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import traceback
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from iec104_native.sandi_fields.events import CONTEXT, START, read, runs
from iec104_native.sandi_fields.evaluate import cases, score
from iec104_native.sandi_fields.model import OUT, load
from iec104_native.sandi_fields.train import evaluate, objective, windows
from iec104_native.scripts.sandi_p0 import WIRESHARK, sources


INIT = OUT / "v2/delta.pt"
DEST = Path(sys.argv[1])
SEED = 927
STEPS = 160
SOURCES = ("site_normal", "lab_flood")
SPLITS = ("train", "validation", "test")


def save(name, data):
    path = DEST / name
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summaries(temp, normal_split):
    # Only an ASDU-presence flag per captured TCP frame enters each coarse bin.
    # Time and stream id are used only to partition the data.
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(WIRESHARK / "lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", "")
    dataset, manifest = {}, {}
    for source, path, origin in sources(temp):
        if source not in SOURCES:
            break
        cmd = [str(WIRESHARK / "bin/tshark"), "-nr", str(path), "-T", "fields",
               "-e", "frame.time_relative", "-e", "tcp.stream", "-e", "iec60870_asdu.typeid"]
        streams = defaultdict(bytearray)
        spans = {}
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as process:
            for time, stream, types in csv.reader(process.stdout, delimiter="\t"):
                end = float(time)
                if stream:
                    spans.setdefault(stream, [end, end])[1] = end
                    streams[stream].append(bool(types))
            if process.wait():
                raise RuntimeError("TShark exited unsuccessfully")
        parts = {split: [] for split in SPLITS}
        membership = {}
        for stream, flags in streams.items():
            if source == "site_normal":
                split = normal_split.get(stream)
            else:
                indices = [int(t >= .70 * end) + int(t >= .85 * end) for t in spans[stream]]
                split = SPLITS[indices[0]] if indices[0] == indices[1] else None
            membership[stream] = split
            if split is None:
                continue
            # Each example uses five disjoint 8-frame blocks from one stream.
            # Categories are 0%, 1-50%, 51-99%, 100% ASDU-bearing frames.
            for start in range(0, len(flags) - 39, 40):
                counts = [sum(flags[i:i+8]) for i in range(start, start+40, 8)]
                parts[split].append([int(n > 0) + int(n > 4) + int(n == 8) for n in counts])
        if not all(parts.values()):
            raise ValueError(f"Missing data in a {source} split")
        manifest[source] = dict(origin=origin, sha256=digest(path), stream_split=membership,
                                examples={k: len(v) for k, v in parts.items()})
        dataset[source] = parts
    save("split_manifest.json", manifest)
    return dataset


def summary_scores(model, batches, conditioned):
    inputs, targets = [], []
    for name, rows in batches:
        tag = 1 + SOURCES.index(name) if conditioned else 0
        for row in rows:
            inputs.append([START, START, tag, *row[:-1]])
            targets.append(row[-1])
    x = torch.tensor(inputs, device="cuda")
    y = torch.tensor(targets, device="cuda")
    logits, _ = model(x, last=True)
    # A four-category prediction. The normal field model shares all parameters.
    logits = logits[:, -1, :4]
    return F.cross_entropy(logits, y), (logits.argmax(1) == y).float().mean()


@torch.inference_mode()
def metrics(model, normal, summary, conditioned):
    result = {"normal_window_nll": evaluate(model, normal, 2)}
    model.eval()
    for source in SOURCES:
        rows = summary[source]
        loss, acc = summary_scores(model, [(source, rows)], conditioned)
        result[source] = dict(n=len(rows), summary_nll=loss.item(), accuracy=acc.item())
    model.train()
    return result


def main():
    init_hash = digest(INIT)
    if init_hash != "1b9b7c416fa426f151c57efc2e096ddeded72245dc1d152fde8ce191032c65d9":
        raise ValueError("Unexpected initial adapter hash")
    torch.set_float32_matmul_precision("high")
    layouts, groups, _ = read()
    normal_split = {str(stream): split for split, group in zip(SPLITS, groups) for stream, _, _ in group}
    with tempfile.TemporaryDirectory() as temp:
        summary = summaries(Path(temp), normal_split)
    validation = {}
    for name in SOURCES:
        pool = summary[name]["validation"]
        validation[name] = random.Random(819).sample(pool, min(64, len(pool)))
    normal_data, _ = runs(layouts, groups[0], "delta")
    train_rows = windows(normal_data, CONTEXT)
    valid_data, _ = runs(layouts, groups[1], "delta")
    valid_rows = windows(valid_data, CONTEXT)
    valid_rows = random.Random(819).sample(valid_rows, min(32, len(valid_rows)))
    test_data, _ = runs(layouts, groups[2], "delta")
    old_cases = cases(test_data, random.Random(819), 768)
    del normal_data, test_data, valid_data, layouts, groups
    gc.collect()
    settings = dict(initial_hash=init_hash, seed=SEED, steps_per_arm=STEPS, lr=0.00005,
                    normal_batch=2, summary_batch_per_source=8, summary_loss_weight=0.15,
                    summary_target="ASDU presence share bin in next disjoint 8-frame block",
                    selection="fixed final step; intermediate evaluations are descriptive")
    save("settings.json", settings)
    for arm, conditioned in [("B", False), ("C", True)]:
        rng = random.Random(SEED)
        torch.manual_seed(SEED)
        model = load(INIT)
        if arm == "B":
            original = score(model, old_cases, "ordered", 4)
            save("A_normal_baseline.json", original)
            print("A normal baseline", original, flush=True)
        report = [{"step": 0, **metrics(model, valid_rows, validation, conditioned)}]
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=settings["lr"])
        for step in range(1, STEPS+1):
            optimizer.zero_grad(set_to_none=True)
            normal_loss_sum, n = objective(model, rng.sample(train_rows, 2))
            normal_loss = normal_loss_sum / n
            normal_loss.backward()
            batches = [(name, rng.choices(summary[name]["train"], k=8)) for name in SOURCES]
            aux, _ = summary_scores(model, batches, conditioned)
            if not torch.isfinite(normal_loss + aux):
                raise ValueError("Non-finite loss")
            (settings["summary_loss_weight"] * aux).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                print(f"{arm} step={step}/{STEPS} normal_nll={normal_loss.item():.5f} summary_nll={aux.item():.5f}", flush=True)
                save("status.json", dict(phase="training", arm=arm, step=step, total=STEPS))
            if step % 40 == 0:
                report.append({"step": step, **metrics(model, valid_rows, validation, conditioned)})
                save(f"{arm}_validation.json", report)
                temp = DEST / f"{arm}.partial.pt"
                torch.save(dict(weights=model.weights(), representation="delta", step=step,
                                seed=SEED, summary_conditioned=conditioned), temp)
                temp.replace(DEST / f"{arm}.pt")
        del model, optimizer, normal_loss_sum, normal_loss, aux
        gc.collect()
        torch.cuda.empty_cache()
    save("status.json", dict(phase="finished", steps_per_arm=STEPS,
                             sha256={arm: digest(DEST/f"{arm}.pt") for arm in ("B", "C")}))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save("status.json", {"phase": "failed", "traceback": traceback.format_exc()})
        raise
