"""Measure whether actual held-out field continuations benefit from ordered history."""
import argparse
import json
import random
from bisect import bisect_left
from pathlib import Path

from .events import CONTEXT, read, runs
from .model import OUT, load


def cases(data, rng, limit):
    candidates = [(tokens, bounds, i) for tokens, bounds in data for i in range(8, len(bounds) - 1)
                  if bounds[i + 1] - bounds[i] <= CONTEXT // 2]
    result = []
    for tokens, bounds, i in rng.sample(candidates, min(limit, len(candidates))):
        start = min(i - 1, bisect_left(bounds, bounds[i + 1] - CONTEXT, 0, i))
        if i - start < 4:
            continue
        history = [list(tokens[bounds[j]:bounds[j + 1]]) for j in range(start, i)]
        target = list(tokens[bounds[i]:bounds[i + 1]])
        unordered = rng.sample(history[:-1], len(history) - 1) + history[-1:]
        result.append((tokens[0], history, unordered, target))
    return result


def score(net, cases, mode, batch):
    import torch
    from torch.nn.functional import cross_entropy
    from .events import VOCAB

    net.eval()
    examples = []
    state_width = 0 if net.representation == "legacy" else 4
    for station, ordered, shuffled, target in cases:
        history = ordered if mode == "no_target_state" else {
            "ordered": ordered, "shuffled": shuffled, "last4": ordered[-4:]}[mode]
        prefix = [station, *(item for event in history for item in event)]
        if mode == "no_target_state":
            packet_prefix = [target[0], *([0] * state_width)]
        else:
            packet_prefix = target[:1 + state_width]
        fields = target[1 + state_width:]
        prefix.extend(packet_prefix)
        active = bool(state_width and target[1])
        examples.append((prefix + fields[:-1], [-100] * (len(prefix) - 1) + fields, active))
    total, n = 0., 0
    active_total, active_n = 0., 0
    with torch.inference_mode():
        for lo in range(0, len(examples), batch):
            group = examples[lo:lo + batch]
            width = max(len(x) for x, _, _ in group)
            x = torch.tensor([x + [0] * (width - len(x)) for x, _, _ in group], device="cuda")
            y = torch.tensor([y + [-100] * (width - len(y)) for _, y, _ in group], device="cuda")
            logits, _ = net(x)
            scores = cross_entropy(logits.reshape(-1, VOCAB), y.flatten(), reduction="none").view_as(y).sum(1)
            counts = (y != -100).sum(1)
            mask = torch.tensor([active for _, _, active in group], device="cuda")
            total += scores.sum().item()
            n += counts.sum().item()
            active_total += scores[mask].sum().item()
            active_n += counts[mask].sum().item()
    return {"events": len(cases), "target_tokens": n, "nll": total / n,
            "active_gi_tokens": active_n, "active_gi_nll": active_total / active_n if active_n else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--out", type=Path, default=OUT / "teacher.json")
    parser.add_argument("--samples", type=int, default=768)
    args = parser.parse_args()
    layouts, groups, _ = read()
    net = load(args.adapter)
    test, _ = runs(layouts, groups[2], net.representation)
    targets = cases(test, random.Random(819), args.samples)
    modes = ["ordered", "shuffled", "last4"]
    if net.representation != "legacy":
        modes.append("no_target_state")
    report = {mode: score(net, targets, mode, 8) for mode in modes}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
