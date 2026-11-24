#!/usr/bin/env python
# coding=utf-8
"""按 TrafficLLM 原项目**原始**推理参数复跑生成链路，与贪心解码对照。

原项目 ``tutorials/generation.py`` 调用 ``model.chat(tokenizer, prompt, history=[])``，
而 ``modeling_chatglm.py::chat`` 的默认参数为::

    do_sample=True, top_p=0.8, temperature=0.8, max_length=8192, num_beams=1

本脚本用**同一套权重**跑两种解码策略，输出对照结果。

用法::

    python run_native_generation_decode_ablation.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from iec104_generation.trafficllm_backend import ChatGLM2Backend  # noqa: E402

MODEL_PATH = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"
PEFT_INSTRUCTION = f"{PEFT_ROOT}/instruction/checkpoint-8000"
PEFT_HEADER = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-header/checkpoint-10000"
PEFT_PAYLOAD = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-payload/checkpoint-10000"

OUTDIR = ROOT / "output" / "trafficllm_native_gen"

PROMPTS = [
    "Please generate a packet of Neris traffic.",
    "Please generate a packet of Zeus traffic.",
    "Please generate a packet of BitTorrent traffic.",
]


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    strategies = {
        "native_sample_tp0.8_t0.8": dict(do_sample=True, temperature=0.8, top_p=0.8),
        "greedy": dict(do_sample=False, temperature=1.0, top_p=1.0),
    }

    results = {}

    for name, params in strategies.items():
        print(f"\n{'='*70}\n### 解码策略: {name}  {params}\n{'='*70}")
        entries = []

        # Stage 1
        b = ChatGLM2Backend(
            model_path=MODEL_PATH, peft_path=PEFT_INSTRUCTION, device="cuda",
            dtype="float16", pre_seq_len=128, max_new_tokens=64, **params,
        )
        task = {}
        for p in PROMPTS:
            rec = b.generate_with_record(p)
            task[p] = rec.raw_output
            print(f"[Stage1] {p!r} -> {rec.raw_output!r} ({rec.generated_tokens} tok)")
        b.unload()

        # Stage 2a header
        b = ChatGLM2Backend(
            model_path=MODEL_PATH, peft_path=PEFT_HEADER, device="cuda",
            dtype="float16", pre_seq_len=128, max_new_tokens=256, **params,
        )
        headers = {}
        for p in PROMPTS:
            rec = b.generate_with_record(p)
            headers[p] = rec.raw_output
            print(f"[Header] {p!r}\n  -> {rec.raw_output[:200]!r} ({rec.generated_tokens} tok)")
        b.unload()

        # Stage 2b payload
        b = ChatGLM2Backend(
            model_path=MODEL_PATH, peft_path=PEFT_PAYLOAD, device="cuda",
            dtype="float16", pre_seq_len=128, max_new_tokens=512, **params,
        )
        for p in PROMPTS:
            rec = b.generate_with_record(p)
            entries.append({
                "prompt": p,
                "stage1_task": task[p],
                "stage2a_header": headers[p],
                "stage2b_payload": rec.raw_output,
                "payload_tokens": rec.generated_tokens,
                "latency_seconds": round(rec.latency_seconds, 3),
            })
            print(f"[Payload] {p!r}\n  -> {rec.raw_output[:200]!r} ({rec.generated_tokens} tok)")
        b.unload()

        results[name] = entries
        (OUTDIR / f"decode_ablation_{name}.json").write_text(
            json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"\nWrote ablation files to {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
