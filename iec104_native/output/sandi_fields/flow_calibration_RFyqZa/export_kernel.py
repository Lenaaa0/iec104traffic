"""Export the frozen adapter's per-field probabilities for offline calibration."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
src, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
from joint_fields import SCENES, CHUNK, FIELDS, START, log_probs, load, INIT

expected = "3158f989bdd17878f57790566abcd5741268942c3d8a4b79e53d010ddeb48c7c"
assert hashlib.sha256((src/"joint.pt").read_bytes()).hexdigest() == expected
model = load(INIT)
state = torch.load(src/"joint.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state["field_chain_weights"], strict=False)
model.eval()
tables = {}
with torch.inference_mode():
    for scene in SCENES:
        for field, width in FIELDS.items():
            ctx = [*range(width), START]
            chunks = [log_probs(model, scene, field, ctx[i:i+CHUNK]).cpu().double().numpy()
                      for i in range(0,len(ctx),CHUNK)]
            prob = np.exp(np.concatenate(chunks))
            tables[scene+"_"+field] = prob / prob.sum(axis=1, keepdims=True)
np.savez_compressed(out/"kernels.npz", **tables)
