#!/usr/bin/env python3
"""调试：检查 PEFT prefix_encoder 权重加载后的数值与生成行为。"""
import os

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

P = "models/chatglm2/chatglm2-6b"
CKPT = "models/chatglm2/peft/instruction/checkpoint-8000/pytorch_model.bin"

sd = torch.load(CKPT, map_location="cpu")
print("checkpoint keys:", list(sd.keys()))
for k, v in sd.items():
    print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    print(f"    min={v.min().item():.6f} max={v.max().item():.6f} "
          f"mean={v.float().mean().item():.6f} std={v.float().std().item():.6f}")
    print(f"    nan={torch.isnan(v).any().item()} inf={torch.isinf(v).any().item()}")

tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(P, trust_remote_code=True, pre_seq_len=128)
model = AutoModel.from_pretrained(P, config=cfg, trust_remote_code=True)

print("\n--- BEFORE PEFT load ---")
print("prefix embedding stats:",
      model.transformer.prefix_encoder.embedding.weight.min().item(),
      model.transformer.prefix_encoder.embedding.weight.max().item(),
      model.transformer.prefix_encoder.embedding.weight.std().item())

new_sd = {}
for k, v in sd.items():
    if k.startswith("transformer.prefix_encoder."):
        new_sd[k[len("transformer.prefix_encoder."):]] = v
ret = model.transformer.prefix_encoder.load_state_dict(new_sd)
print("load_state_dict:", ret)

pe = model.transformer.prefix_encoder.embedding.weight
print("AFTER PEFT load: min=%.6f max=%.6f mean=%.6f std=%.6f" % (
    pe.min().item(), pe.max().item(), pe.float().mean().item(), pe.float().std().item()))

model = model.half().cuda()
model.transformer.prefix_encoder.float()
model = model.eval()
print("\nprefix dtype after half()+float():", model.transformer.prefix_encoder.embedding.weight.dtype)
print("embed dtype:", model.transformer.embedding.weight.dtype)

for q in ["你好", "I have a copy of traffic that may be botnet traffic, but I don't know what type of network it belongs to. Can you give me some information?"]:
    resp, _ = model.chat(tok, q, history=[])
    print(f"\nQUERY: {q[:60]}...")
    print("RESP:", repr(resp[:200]))
