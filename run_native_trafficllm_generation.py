#!/usr/bin/env python
# coding=utf-8
"""实测 TrafficLLM 原项目的「流量生成」链路，产出真实生成物。

本脚本**不修改** TrafficLLM 任何原始文件，只复用其权重加载方式
（``tutorials/generation.py::load_model`` 的 prefix-tuning 提取逻辑），
并复用 ``iec104_generation.trafficllm_backend`` 的 transformers 4.5x 兼容垫片。

链路与原项目一致：
    Stage 1 : instruction PEFT  -> 判断任务（Malware Traffic Generation 等）
    Stage 2a: header PEFT       -> 生成五元组 header（Python dict 文本）
    Stage 2b: payload PEFT      -> 生成十六进制 payload（hex 字符串）

产物：
    output/trafficllm_native_gen/native_generation_samples.json
    output/trafficllm_native_gen/<label>_packet.hex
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

from iec104_generation.trafficllm_backend import (  # noqa: E402
    ChatGLM2Backend,
    load_prefix_tuning_weights,
    patch_chatglm_generation,
    patch_chatglm_tokenizer,
)

MODEL_PATH = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"
PEFT_INSTRUCTION = f"{PEFT_ROOT}/instruction/checkpoint-8000"
PEFT_HEADER = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-header/checkpoint-10000"
PEFT_PAYLOAD = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-payload/checkpoint-10000"

OUTDIR = ROOT / "output" / "trafficllm_native_gen"


def build_backend(peft_path: str, max_new_tokens: int = 512) -> ChatGLM2Backend:
    """构造一个后端实例（惰性加载）。"""
    return ChatGLM2Backend(
        model_path=MODEL_PATH,
        peft_path=peft_path,
        device="cuda",
        dtype="float16",
        pre_seq_len=128,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    prompts = [
        "Please generate a packet of Neris traffic.",
        "Please generate a packet of Zeus traffic.",
        "Please generate a packet of BitTorrent traffic.",
    ]

    samples = []

    # ---- Stage 1: 任务理解 -------------------------------------------------
    stage1 = build_backend(PEFT_INSTRUCTION, max_new_tokens=64)
    stage1_out = {}
    for p in prompts:
        t0 = time.perf_counter()
        rec = stage1.generate_with_record(p)
        stage1_out[p] = {
            "raw_output": rec.raw_output,
            "latency_seconds": round(time.perf_counter() - t0, 3),
            "generated_tokens": rec.generated_tokens,
        }
        print(f"[Stage1] {p!r} -> {rec.raw_output!r}")
    stage1.unload()

    # ---- Stage 2a: header -------------------------------------------------
    header_recs = {}
    stage2h = build_backend(PEFT_HEADER, max_new_tokens=256)
    for p in prompts:
        t0 = time.perf_counter()
        rec = stage2h.generate_with_record(p)
        header_recs[p] = {
            "raw_output": rec.raw_output,
            "latency_seconds": round(time.perf_counter() - t0, 3),
            "generated_tokens": rec.generated_tokens,
        }
        print(f"[Stage2-header] {p!r} -> {rec.raw_output!r}")
    stage2h.unload()

    # ---- Stage 2b: payload ------------------------------------------------
    stage2p = build_backend(PEFT_PAYLOAD, max_new_tokens=512)
    for p in prompts:
        t0 = time.perf_counter()
        rec = stage2p.generate_with_record(p)
        out = {
            "prompt": p,
            "stage1_task_understanding": stage1_out[p],
            "stage2a_header": header_recs[p],
            "stage2b_payload": {
                "raw_output": rec.raw_output,
                "latency_seconds": round(time.perf_counter() - t0, 3),
                "generated_tokens": rec.generated_tokens,
            },
        }
        samples.append(out)
        (OUTDIR / f"payload_{len(samples)}.hex").write_text(
            rec.raw_output.strip(), encoding="utf-8"
        )
        print(f"[Stage2-payload] {p!r} -> {rec.raw_output[:160]!r}")
    stage2p.unload()

    (OUTDIR / "native_generation_samples.json").write_text(
        json.dumps(
            {
                "sut": {
                    "model_name": "ChatGLM2-6B",
                    "model_path": MODEL_PATH,
                    "pre_seq_len": 128,
                    "dtype": "float16",
                    "device": "cuda",
                    "do_sample": False,
                    "peft_instruction": PEFT_INSTRUCTION,
                    "peft_header": PEFT_HEADER,
                    "peft_payload": PEFT_PAYLOAD,
                },
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {OUTDIR / 'native_generation_samples.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
