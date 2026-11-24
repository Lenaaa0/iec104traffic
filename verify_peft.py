#!/usr/bin/env python3
"""校验所有 PEFT 权重是否含 NaN/Inf。"""
import glob
import os

import torch

root = "models/chatglm2/peft"
bad = []
for ckpt in sorted(glob.glob(f"{root}/*/checkpoint*/pytorch_model.bin")):
    sd = torch.load(ckpt, map_location="cpu")
    has_nan = any(torch.isnan(v).any().item() for v in sd.values())
    has_inf = any(torch.isinf(v).any().item() for v in sd.values())
    v = list(sd.values())[0]
    name = ckpt.replace(f"{root}/", "").replace("/pytorch_model.bin", "")
    if has_nan or has_inf:
        bad.append(name)
        print(f"BAD  {name}: nan={has_nan} inf={has_inf} size={os.path.getsize(ckpt)}")
    else:
        print(f"OK   {name}: mean={v.float().mean():.5f} std={v.float().std():.5f} "
              f"min={v.min():.3f} max={v.max():.3f}")

print(f"\n{len(bad)} bad checkpoints: {bad}")
