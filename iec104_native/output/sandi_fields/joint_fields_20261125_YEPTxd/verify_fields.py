"""Check held-out denominators and score scene/field pairs with zero training support."""
import csv
import json
import pickle
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from joint_fields import CHUNK, FIELDS, INIT, SCENES, START, load, log_probs, save, simulate, table, variation


@torch.inference_mode()
def main(dest):
    results = json.loads((dest / "results.json").read_text())
    assert hashlib.sha256((dest / "joint.pt").read_bytes()).hexdigest() == results["sha256"]
    with (dest / "counts.pkl").open("rb") as fp:
        chains = pickle.load(fp)
    manifest = json.loads((dest / "manifest.json").read_text())
    rows = list(csv.DictReader((dest / "test_by_flow_field.csv").open()))
    observed = {(r["scene"], r["stream"], r["field"]): int(r["n"]) for r in rows}
    audit = {}
    missing = []
    for scene in SCENES:
        split = manifest[scene]["stream_split"]
        members = {part: {s for s in split if split[s] == part} for part in ("train", "validation", "test")}
        assert not (members["train"] & members["validation"] or members["train"] & members["test"]
                    or members["validation"] & members["test"])
        training_fields = {f for s, f in chains[scene] if s in members["train"]}
        audit[scene] = {}
        for part, streams in members.items():
            present = [(s, f, c) for (s, f), c in chains[scene].items() if s in streams]
            audit[scene][part] = dict(assigned_flows=len(streams), active_flows=len({s for s, f, c in present}),
                                       targets=sum(sum(c.values()) for s, f, c in present))
            if part != "test":
                continue
            for s, f, c in present:
                if f in training_fields:
                    assert observed.pop((scene, s, f)) == sum(c.values())
                else:
                    missing.append((scene, s, f, c))
    assert not observed
    model = load(INIT)
    state = torch.load(dest / "joint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["field_chain_weights"], strict=False)
    model.eval()
    supplemental = []
    for scene, stream, f, c in missing:
        width = FIELDS[f]
        logp = np.zeros((START+1, width))
        contexts = list(range(width)) + [START]
        for i in range(0, len(contexts), CHUNK):
            ctx = contexts[i:i+CHUNK]
            logp[ctx] = log_probs(model, scene, f, ctx).cpu().double().numpy()
        x, y = table(c, width)
        n = int(y.sum())
        probs = np.exp(logp)
        cdf = (probs / probs.sum(1, keepdims=True)).cumsum(1)
        cdf[:, -1] = 1
        distances = [variation(simulate(cdf.tolist(), n, f"{seed}/{scene}/{stream}/{f}") / n, y.sum(0)/n)
                     for seed in (927, 928, 929)]
        supplemental.append(dict(scene=scene, stream=stream, field=f, n=n, nll=float(-(logp[x]*y).sum()/n),
                                 sampled_tv=float(np.mean(distances)), scene_training_count=0))
    save(dest / "verification.json", dict(sha256=results["sha256"], counts=audit, zero_shot=supplemental))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
