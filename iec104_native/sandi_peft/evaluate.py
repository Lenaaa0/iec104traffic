"""Evaluate paired forecasts on identical SANDI v2 held-out targets."""
import argparse
import gc
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from iec104_native.sandi2.continuation import distribution
from iec104_native.sandi2.generate import Generator as Baseline
from iec104_native.sandi2.learn import ROOT
from .data import ANALOG, CONTEXT, MEASUREMENT_INPUTS, OUT, History, read, sequences, values_in
from .model import load


def median_bins(logits):
    return (logits.softmax(-1).cumsum(-1) < .5).sum(-1).tolist()


def targets_for(cases, layouts, schema):
    result = []
    for _, run, idx in cases:
        cache = History(schema)
        for record in run[idx - CONTEXT:idx]:
            code, delay, values, _ = record[-1]
            cache.ingest(layouts[code], delay, values)
        code, delay, values, _ = run[idx][-1]
        keys = values_in(layouts[code])
        attrs, previous = cache.points(keys)
        result.append((code, delay, values, keys, attrs, previous))
    return result


@torch.inference_mode()
def peft_scores(checkpoint, cases, truth, schema, model_path, mode_order):
    net, _ = load(checkpoint, model_path)
    stats = defaultdict(list)
    for lo in range(0, len(cases), 32):
        chosen = cases[lo:lo + 32]
        station, ids, features, targets = [], [], [], []
        positions, point_ids, attributes, observations = [], [], [], []
        for j, (sid, run, idx) in enumerate(chosen):
            real_code, delay, values, keys, attrs, previous = truth[lo + j]
            station.append(sid)
            ids.append([e[0] for e in run[idx - CONTEXT:idx]])
            features.append([e[2] for e in run[idx - CONTEXT:idx]])
            targets.append(run[idx][0])
            for key, attr, value, old in zip(keys, attrs, values, previous):
                if key[2] in ANALOG and old is not None and attr[3] > math.log(5) / 4:
                    positions.append(j)
                    point_ids.append(schema.point_ids[key])
                    attributes.append(attr)
                    observations.append((key, value, old))
        stations = torch.tensor(station, device="cuda")
        ids = torch.tensor(ids, device="cuda")
        features = torch.from_numpy(np.asarray(features)).cuda()
        mask = torch.zeros((len(chosen), len(schema.layouts)), dtype=torch.bool, device="cuda")
        for i, sid in enumerate(station):
            mask[i, schema.allowed[schema.servers[sid]]] = True
        for mode in mode_order:
            ix = mode_order[mode]
            inputs = features[:, ix]
            if mode == "no_numeric":
                inputs[:, :, :MEASUREMENT_INPUTS] = 0
            elif mode == "no_transactions":
                inputs[:, :, MEASUREMENT_INPUTS:] = 0
            encoded, _ = net.hidden(ids[:, ix], inputs, stations)
            hidden = encoded[:, -1]
            logits = net.next_layout(hidden).masked_fill(~mask, -torch.inf)
            probs = logits.log_softmax(-1)
            ys = torch.tensor(targets, device="cuda")
            stats[f"layout_nll_{mode}"].extend((-probs[range(len(chosen)), ys]).tolist())
            stats[f"layout_acc_{mode}"].extend((logits.argmax(-1) == ys).tolist())
            if mode != "ordered":
                continue
            condition = net.conditioned(hidden, ys)
            delay_bins = median_bins(net.next_gap(condition))
            for gt, pred in zip(truth[lo:lo + 32], delay_bins):
                stats["gap_mae_ms"].append(abs(20 * math.expm1(pred / 10) - gt[1]) / 1000)
            if positions:
                logits = net.field_logits(condition, torch.tensor(positions, device="cuda"),
                                          torch.tensor(point_ids, device="cuda"),
                                          torch.tensor(attributes, device="cuda"))
                for token, (key, value, previous) in zip(median_bins(logits), observations):
                    error = abs(schema.decode(key, token, previous) - value)
                    stats["value_mae_normalized"].append(error / schema.norm(key)[1])
                    stats[f"type{key[2]}_value_mae"].append(error)
    return aggregate(stats)


def aggregate(stats):
    return {key: {"mean": float(np.mean(values)), "n": len(values)} for key, values in stats.items()}


@torch.inference_mode()
def baseline_scores(cases, truth, schema):
    base = Baseline()
    base.select("final")
    ranks = {code: i for i, code in enumerate(base.codes) if i}
    allow = {}
    for station, ids in schema.allowed.items():
        supported = {schema.layouts[j] for j in ids}
        allow[station] = torch.tensor([bool(i and base.layouts[c] in supported)
                                       for i, c in enumerate(base.codes)], device="cuda")
    stats = defaultdict(list)
    for lo in range(0, len(cases), 32):
        chosen = cases[lo:lo + 32]
        histories = [[ranks.get(e[-1][0], 0) for e in run[idx - CONTEXT:idx]] for _, run, idx in chosen]
        probs = base.head(base.bb.features(torch.tensor(histories, device="cuda"))[:, -1]).softmax(-1)
        for (station, _, _), history, prob, target in zip(chosen, histories, probs, truth[lo:lo + 32]):
            code, delay, values, keys, attrs, previous = target
            row = distribution(history, base.table)
            if row is not None:
                counts, n = row
                prob *= 1 - base.interpolation
                prob[list(counts)] += torch.tensor(list(counts.values()), device="cuda") * (base.interpolation / n)
            prob.masked_fill_(~allow[schema.servers[station]], 0)
            prob /= prob.sum()
            stats["layout_nll_ordered"].append(-math.log(max(1e-30, prob[ranks[code]].item())))
            stats["layout_acc_ordered"].append(prob.argmax().item() == ranks[code])
            stats["gap_mae_ms"].append(abs(np.median(base.fields["gaps"][code]) - delay) / 1000)
            for key, attr, value, old in zip(keys, attrs, values, previous):
                if key[2] not in ANALOG or old is None or attr[3] <= math.log(5) / 4:
                    continue
                quantiles, center, slope, noise, _ = base.fields["values"][key]
                pred = np.clip(center + slope * (old - center) + np.median(noise), quantiles[0], quantiles[-1])
                if key[2] in (9, 34):
                    pred = round(pred)
                error = abs(pred - value)
                stats["value_mae_normalized"].append(error / schema.norm(key)[1])
                stats[f"type{key[2]}_value_mae"].append(error)
    return aggregate(stats)


def run(args):
    layouts, groups, _ = read()
    schema = torch.load(args.adapter, map_location="cpu", weights_only=False)["schema"]
    data = sequences(schema, layouts, groups[2])
    pool = [(station, seq, i) for _, station, seq in data for i in range(CONTEXT, len(seq))]
    # Compare the same supported target vocabulary and report every excluded target.
    scoreable = [(s, seq, i) for s, seq, i in pool if seq[i][0] in schema.allowed[schema.servers[s]]]
    rng = random.Random(819)
    cases = rng.sample(scoreable, min(args.samples, len(scoreable)))
    truth = targets_for(cases, layouts, schema)
    order = {"ordered": list(range(CONTEXT)), "shuffled": rng.sample(range(CONTEXT - 1), CONTEXT - 1) + [CONTEXT - 1],
             "last4": list(range(CONTEXT - 4, CONTEXT)), "no_numeric": list(range(CONTEXT)),
             "no_transactions": list(range(CONTEXT))}
    report = {"heldout_streams": len(groups[2]), "eligible": len(pool), "scoreable": len(scoreable),
              "sampled": len(cases)}
    report["peft"] = peft_scores(args.adapter, cases, truth, schema, args.model_path, order)
    gc.collect()
    torch.cuda.empty_cache()
    report["sandi2"] = baseline_scores(cases, truth, schema)
    gc.collect()
    torch.cuda.empty_cache()
    if args.frozen:
        report["frozen"] = peft_scores(args.frozen, cases, truth, schema, args.model_path,
                                      {"ordered": order["ordered"]})
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "teacher.json")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    parser.add_argument("--samples", type=int, default=4096)
    run(parser.parse_args())
