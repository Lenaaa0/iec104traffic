#!/usr/bin/env python
# coding=utf-8
"""IEC-104 原生生成模型 —— 推理与评估。

用训练好的 p-tuning v2 prefix encoder 直接生成 IEC-104 线路字节，
并用**与既有方案相同的解析器口径**评估（只读复用
``iec104_generation`` 的解析器，不做任何修复）。

用法::

    python iec104_native/scripts/infer_native.py \
        --model_name_or_path models/chatglm2/chatglm2-6b \
        --peft_checkpoint iec104_native/peft/iec104-native-generation \
        --test_file iec104_native/data/test.jsonl \
        --n 50 --out iec104_native/output/inference_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging  # noqa: E402
import torch  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402

from iec104_generation.trafficllm_backend import (  # noqa: E402
    patch_chatglm_generation,
    patch_chatglm_tokenizer,
)
from iec104_native.jsonl_data import load_jsonl_dataset  # noqa: E402
from iec104_native.metrics import (  # noqa: E402
    evaluate_native_predictions,
    extract_hex,
    extract_raw_field,
)
from iec104_native.prefix_init import init_prefix_encoder  # noqa: E402


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IEC-104 原生生成模型推理与评估"
    )
    parser.add_argument(
        "--model_name_or_path", type=str, default="models/chatglm2/chatglm2-6b"
    )
    parser.add_argument(
        "--peft_checkpoint",
        type=str,
        default=None,
        help="训练产出的 prefix encoder 目录（含 pytorch_model.bin）",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="iec104_native/data/test.jsonl",
    )
    parser.add_argument("--n", type=int, default=50, help="评估样本数")
    parser.add_argument(
        "--max_source_length", type=int, default=256
    )
    parser.add_argument(
        "--max_target_length", type=int, default=384
    )
    parser.add_argument(
        "--pre_seq_len", type=int, default=128
    )
    parser.add_argument(
        "--device", type=str, default="cuda"
    )
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "float32"]
    )
    parser.add_argument(
        "--do_sample", action="store_true", help="启用采样（论文生成用 top-p=0.7/temp=0.9）"
    )
    parser.add_argument("--top_p", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument(
        "--num_beams", type=int, default=1
    )
    parser.add_argument(
        "--out", type=str, default="iec104_native/output/inference_report.json"
    )
    return parser.parse_args()


def _load_prefix_state_dict(ckpt: Path) -> Dict[str, Any]:
    """读取 prefix encoder 权重，兼容 ``.bin`` 与 ``.safetensors`` 两种格式。

    ``transformers`` 的 ``save_pretrained`` 在较新版本里默认写
    ``model.safetensors``，而原始 TrafficLLM 的 p-tuning 保存逻辑写的是
    ``pytorch_model.bin``。两种都要能读。
    """
    candidates = [
        ckpt / "pytorch_model.bin",
        ckpt / "model.safetensors",
    ]
    for path in candidates:
        if not path.exists():
            continue
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file  # noqa: PLC0415

            return load_file(str(path))
        return torch.load(path, map_location="cpu")
    raise FileNotFoundError(
        f"prefix encoder 权重不存在，尝试过: "
        + ", ".join(str(c) for c in candidates)
    )


def _sanitize_prefix_embedding(model) -> None:
    """修复未初始化的 prefix encoder 参数。

    ChatGLM2 基座权重不含 ``prefix_encoder.*``，在新版 ``transformers`` 下
    这些张量会残留未初始化内存（``std = inf`` / ``0.0``），经 ``half()`` 后
    变成 ``inf`` / ``NaN``，导致推理输出无意义甚至崩溃。

    载入 ``--peft_checkpoint`` 时这些参数会被 checkpoint 覆盖；
    只有在**没有** PEFT 权重时才需要重置。
    """
    init_prefix_encoder(model, None, logging.getLogger("infer"))


def main() -> int:
    args = get_args()

    config = AutoConfig.from_pretrained(
        args.model_name_or_path, trust_remote_code=True
    )
    config.pre_seq_len = args.pre_seq_len
    config.prefix_projection = False
    if not hasattr(config, "num_hidden_layers"):
        config.num_hidden_layers = int(getattr(config, "num_layers", 28))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True
    )
    # 兼容垫片是**类级别**的，须在实例化之后用 type(instance) 调用。
    patch_chatglm_tokenizer(type(tokenizer))

    model = AutoModel.from_pretrained(
        args.model_name_or_path, config=config, trust_remote_code=True
    )
    patch_chatglm_generation(type(model))

    if args.peft_checkpoint:
        ckpt = Path(args.peft_checkpoint)
        state = _load_prefix_state_dict(ckpt)
        new_state = {
            k[len("transformer.prefix_encoder."):]: v
            for k, v in state.items()
            if k.startswith("transformer.prefix_encoder.")
        }
        if not new_state:
            # 有些情况下保存的 key 已是不带前缀的形式
            new_state = {
                k: v
                for k, v in state.items()
                if "prefix_encoder" in k
            }
        model.transformer.prefix_encoder.load_state_dict(new_state, strict=False)
        print(f"已载入 prefix encoder: {ckpt} ({len(new_state)} 个张量)")
    else:
        print("警告: 未指定 --peft_checkpoint，使用基座模型（无微调）")
        _sanitize_prefix_embedding(model)

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    model = model.to(dtype=dtype)
    model.transformer.prefix_encoder.float()
    model = model.to(args.device)
    model.eval()

    records = load_jsonl_dataset(args.test_file)[: args.n]
    if not records:
        raise ValueError(f"测试集为空: {args.test_file}")

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_target_length,
        "num_beams": args.num_beams,
        "do_sample": args.do_sample,
    }
    if args.do_sample:
        gen_kwargs["top_p"] = args.top_p
        gen_kwargs["temperature"] = args.temperature

    predictions: List[str] = []
    references: List[str] = []
    records_out: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for i, rec in enumerate(records):
        prompt = tokenizer.build_prompt(rec["instruction"], None)
        inputs = tokenizer(
            prompt,
            max_length=args.max_source_length,
            truncation=True,
            padding=False,
            return_tensors="pt",
        ).to(args.device)

        with torch.no_grad():
            generated = model.generate(**inputs, **gen_kwargs)
        text = tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        predictions.append(text)
        references.append(rec["output"])
        records_out.append(
            {
                "instruction": rec["instruction"],
                "prediction": text,
                "reference": rec["output"],
                "pred_raw_hex": (
                    extract_raw_field(text).hex()
                    if extract_raw_field(text)
                    else None
                ),
                "pred_hex_len": len(extract_hex(text)),
            }
        )
        if (i + 1) % 20 == 0:
            print(f"  已生成 {i + 1}/{len(records)}")
    elapsed = time.perf_counter() - t_start

    report = evaluate_native_predictions(predictions, references)
    report["sut"] = {
        "model_name_or_path": args.model_name_or_path,
        "peft_checkpoint": args.peft_checkpoint,
        "pre_seq_len": args.pre_seq_len,
        "dtype": args.dtype,
        "device": args.device,
        "do_sample": args.do_sample,
        "top_p": args.top_p if args.do_sample else None,
        "temperature": args.temperature if args.do_sample else None,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_target_length,
    }
    report["runtime"] = {
        "n_samples": len(records),
        "total_seconds": round(elapsed, 2),
        "seconds_per_sample": round(elapsed / max(len(records), 1), 3),
    }
    report["records"] = records_out

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== IEC-104 原生生成评估摘要 ===")
    for k, v in report["summary"].items():
        print(f"  {k}: {v}")
    print(f"\n报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
