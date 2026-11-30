"""Fit a shared TrafficLLM adapter on two sources' independent field chains."""
import argparse
import bisect
import csv
import hashlib
import json
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from prepare_fields import FIELDS, START
from iec104_native.sandi_fields.model import OUT, load

SCENES = ("site_normal", "lab_flood")
SEED = 927
EPOCHS = 32
CHUNK = 24
INIT = OUT / "v2/delta.pt"
INIT_HASH = "1b9b7c416fa426f151c57efc2e096ddeded72245dc1d152fde8ce191032c65d9"


def table(counts, width):
    rows = sorted({x for x, y in counts})
    matrix = np.zeros((len(rows), width), dtype=np.int64)
    index = {x: i for i, x in enumerate(rows)}
    for (x, y), count in counts.items():
        matrix[index[x], y] = count
    return np.array(rows, dtype=np.int64), matrix


def log_probs(model, scene, field, previous):
    prefix = [START, 257 + SCENES.index(scene), 200 + list(FIELDS).index(field)]
    tokens = torch.tensor([prefix + [int(p)] for p in previous], device="cuda")
    logits, _ = model(tokens, last=True)
    return logits[:, -1, :FIELDS[field]].log_softmax(-1)


def field_loss(model, scene, field, data, factor, backward):
    prev, targets = data
    total = int(targets.sum())
    loss = 0
    for i in range(0, len(prev), CHUNK):
        logp = log_probs(model, scene, field, prev[i:i+CHUNK])
        count = torch.as_tensor(targets[i:i+CHUNK], device="cuda", dtype=torch.float32)
        part = -(logp * count).sum() / total
        if backward:
            (part * factor).backward()
        loss += part.detach().item()
    return loss


def partition(dataset, manifest):
    groups = {}
    for scene, chains in dataset.items():
        for (stream, field), counts in chains.items():
            split = manifest[scene]["stream_split"][stream]
            groups.setdefault((split, scene, field), Counter()).update(counts)
    return {key: table(counter, FIELDS[key[2]]) for key, counter in groups.items()}


def val_score(model, groups):
    model.eval()
    result = {}
    with torch.inference_mode():
        for scene in SCENES:
            losses = [field_loss(model, scene, field, data, 1, False)
                      for (split, s, field), data in groups.items() if split == "validation" and s == scene]
            result[scene] = float(np.mean(losses))
    return result


def train(model, groups, dest):
    rng = random.Random(SEED)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00008)
    best = float("inf")
    log, audit = [], []
    # Also measure each scene's isolated gradient on the identical shared parameter.
    probe = model.output.weight
    for epoch in range(1, EPOCHS + 1):
        model.train()
        fields = list(FIELDS)
        rng.shuffle(fields)
        for field in fields:
            examples = [(s, groups["train", s, field]) for s in SCENES if ("train", s, field) in groups]
            if not examples:
                continue
            optimizer.zero_grad(set_to_none=True)
            before = probe.detach().clone() if epoch == 1 else None
            for scene, data in examples:
                prev_grad = probe.grad.detach().clone() if epoch == 1 and probe.grad is not None else None
                nll = field_loss(model, scene, field, data, 1 / len(examples), True)
                if epoch == 1:
                    grad = probe.grad if prev_grad is None else probe.grad - prev_grad
                    audit.append(dict(scene=scene, field=field, targets=int(data[1].sum()),
                                      weighted_shared_head_grad_l2=grad.norm().item(), nll=nll))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                          error_if_nonfinite=True)
            optimizer.step()
            if epoch == 1:
                change = (probe.detach() - before).norm().item()
                for row in audit[-len(examples):]:
                    row["joint_head_update_l2"] = change
        if epoch == 1:
            save(dest / "gradient_audit.json", audit)
        if epoch == 1 or epoch % 4 == 0:
            scores = val_score(model, groups)
            score = float(np.mean(list(scores.values())))
            log.append(dict(epoch=epoch, scene_field_macro_nll=scores, mean=score))
            save(dest / "validation.json", log)
            print(epoch, scores, flush=True)
            if score < best:
                best = score
                state = dict(field_chain_weights=model.weights(), epoch=epoch, fields=FIELDS,
                             initial_sha256=INIT_HASH)
                tmp = dest / "joint.pt.partial"
                torch.save(state, tmp)
                tmp.replace(dest / "joint.pt")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate(cdf, n, seed):
    rand = random.Random(seed).random
    hist = np.zeros(len(cdf[0]), dtype=np.int64)
    prev = START
    for _ in range(n):
        prev = bisect.bisect_right(cdf[prev], rand())
        hist[prev] += 1
    return hist


def variation(first, second):
    return float(np.abs(first - second).sum() / 2)


@torch.inference_mode()
def test(model, groups, chains, manifest, dest):
    model.eval()
    rows, simulation = [], []
    for field, width in FIELDS.items():
        all_train = [groups["train", s, field][1].sum(0) for s in SCENES if ("train", s, field) in groups]
        if not all_train:
            continue
        pooled = np.mean([c / c.sum() for c in all_train], axis=0)
        for scene in SCENES:
            if ("train", scene, field) not in groups:
                continue
            prev, counts = groups["train", scene, field]
            freq = (counts.sum(0) + 0.5) / (counts.sum() + width * 0.5)
            empirical = np.tile(freq, (START+1, 1))
            empirical[prev] = (counts + freq) / (counts.sum(1, keepdims=True) + 1)
            contexts = list(range(width)) + [START]
            logp = np.zeros((START+1, width))
            for i in range(0, len(contexts), CHUNK):
                subset = contexts[i:i+CHUNK]
                logp[subset] = log_probs(model, scene, field, subset).double().cpu().numpy()
            probs = np.exp(logp)
            cdf = (probs / probs.sum(1, keepdims=True)).cumsum(1)
            cdf[:, -1] = 1
            cdf = cdf.tolist()
            for (stream, key), observations in chains[scene].items():
                if key != field or manifest[scene]["stream_split"][stream] != "test":
                    continue
                x, y = table(observations, width)
                n = int(y.sum())
                actual = y.sum(0) / n
                tvs = []
                for seed in (927, 928, 929):
                    draws = simulate(cdf, n, f"{seed}/{scene}/{stream}/{field}")
                    tvs.append(variation(draws / n, actual))
                    for v in np.flatnonzero(draws + y.sum(0)):
                        simulation.append(dict(scene=scene, stream=stream, field=field, seed=seed, bin=int(v),
                                               actual=int(y[:, v].sum()), simulated=int(draws[v])))
                rows.append(dict(scene=scene, stream=stream, field=field, n=n,
                                 nll=float(-(logp[x] * y).sum()/n),
                                 unigram_nll=float(-(np.log(freq)*y).sum()/n),
                                 markov_nll=float(-(np.log(empirical[x])*y).sum()/n),
                                 accuracy=float(y[np.arange(len(x)), logp[x].argmax(1)].sum()/n),
                                 sampled_tv=float(np.mean(tvs)), pooled_tv=variation(actual, pooled),
                                 scene_prior_tv=variation(actual, freq)))
    write_csv(dest / "test_by_flow_field.csv", rows)
    write_csv(dest / "sampled_field_histograms.csv", simulation)
    summary = {}
    keys = ("nll", "unigram_nll", "markov_nll", "accuracy", "sampled_tv", "pooled_tv", "scene_prior_tv")
    for scene in SCENES:
        sub = [r for r in rows if r["scene"] == scene]
        fields = sorted({r["field"] for r in sub})
        byfield = {f: {k: float(np.mean([r[k] for r in sub if r["field"] == f])) for k in keys} for f in fields}
        metrics = {k: float(np.mean([v[k] for v in byfield.values()])) for k in keys}
        summary[scene] = dict(test_streams=len({r["stream"] for r in sub}), targets=sum(r["n"] for r in sub),
                              tested_fields=fields, per_field=byfield, macro=metrics,
                              prediction_pass=metrics["nll"] < metrics["unigram_nll"],
                              simulation_pass=metrics["sampled_tv"] < metrics["pooled_tv"])
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    dest = args.out
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(INIT) == INIT_HASH
    torch.manual_seed(SEED)
    manifest = json.loads((dest / "manifest.json").read_text())
    with (dest / "counts.pkl").open("rb") as fp:
        dataset = pickle.load(fp)
    groups = partition(dataset, manifest)
    save(dest / "protocol.json", dict(seed=SEED, epochs=EPOCHS, lr=0.00008, fields=FIELDS, initial=INIT_HASH,
         loss="Per-field single-step empirical cross entropy. Both scenes equally weighted when the field exists in both.",
         selection="Minimum equal-scene mean of within-scene field macro validation NLL, epoch 1 and multiples of 4.",
         acceptance="Per-scene test macro NLL below scene train unigram; sampled TV below equal-scene pooled train marginal TV. Equal flows within field, equal fields. Also report scene-specific marginal and first-order baselines.",
         simulation="Three free-running field chains per stream-field with only the observed length supplied; only marginal histograms retained."))
    model = load(INIT)
    train(model, groups, dest)
    state = torch.load(dest / "joint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["field_chain_weights"], strict=False)
    results = test(model, groups, dataset, manifest, dest)
    save(dest / "results.json", dict(epoch=state["epoch"], sha256=digest(dest / "joint.pt"), scenes=results))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
