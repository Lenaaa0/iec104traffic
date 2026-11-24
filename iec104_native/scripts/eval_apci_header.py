#!/usr/bin/env python
# coding=utf-8
"""IEC-104 **APCI 头生成**评估脚本（v3 架构）。

与 :mod:`iec104_native.scripts.infer_native`（v1/v2）的区别
==========================================================

v1/v2 评估的是「模型输出的 ``raw:`` 字段能否直接解析」。
v3 的模型只输出 **6 字节 APCI 头**，因此评估必须走**完整拼接链路**：

.. code-block:: text

    模型输出文本
        ↓ extract_model_apci()
    6 字节 APCI 头（模型生成）
        ↓ + 规则随机生成的 ASDU
        ↓ assemble_apdu()  ← 长度字段在这里回填
    完整 APDU
        ↓ parse_apdu()
    判定

**核心指标** ``apci_valid_rate``：首字节 == 0x68 且长度字段 ∈ [4,253]。
这是「能被识别为 IEC-104」的最小充分条件。

用法::

    python3 iec104_native/scripts/eval_apci_header.py \
        --peft_checkpoint iec104_native/peft/native_v3 \
        --test_file iec104_native/data_v3/test.jsonl \
        --n 200 --out iec104_native/output/eval_apci_header.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: E402

from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402
from iec104_generation.constants import ApduType  # noqa: E402
from iec104_generation.trafficllm_backend import (  # noqa: E402
    patch_chatglm_generation,
    patch_chatglm_tokenizer,
)
from iec104_native.apdu_assembler import (  # noqa: E402
    assemble_apdu,
    extract_model_apci,
    infer_frame_type,
)
from iec104_native.corpus_builder_v3 import generate_random_asdu  # noqa: E402
from iec104_native.jsonl_data import load_jsonl_dataset  # noqa: E402
from iec104_native.prefix_init import init_prefix_encoder  # noqa: E402


logger = logging.getLogger("eval_apci")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IEC-104 APCI 头生成评估（v3）"
    )
    parser.add_argument(
        "--model_name_or_path", type=str, default="models/chatglm2/chatglm2-6b"
    )
    parser.add_argument(
        "--peft_checkpoint",
        type=str,
        default=None,
        help="训练产出的 prefix encoder 目录（含 model.safetensors / pytorch_model.bin）",
    )
    parser.add_argument(
        "--test_file", type=str, default="iec104_native/data_v3/test.jsonl"
    )
    parser.add_argument("--n", type=int, default=200, help="评估样本数")
    parser.add_argument("--max_source_length", type=int, default=256)
    parser.add_argument("--max_target_length", type=int, default=128)
    parser.add_argument("--pre_seq_len", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "float32"]
    )
    parser.add_argument(
        "--do_sample", action="store_true", help="启用采样（论文生成用 top-p=0.7/temp=0.9）"
    )
    parser.add_argument("--top_p", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument(
        "--out", type=str, default="iec104_native/output/eval_apci_header.json"
    )
    return parser.parse_args()


def _load_prefix_state_dict(ckpt: Path) -> Dict[str, Any]:
    """读取 prefix encoder 权重，兼容 ``.bin`` 与 ``.safetensors``。

    原 TrafficLLM 的 p-tuning 写 ``pytorch_model.bin``；新版 transformers
    默认写 ``model.safetensors``。两种都要能读。
    """
    for path in (ckpt / "pytorch_model.bin", ckpt / "model.safetensors"):
        if not path.exists():
            continue
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file  # noqa: PLC0415

            return load_file(str(path))
        return torch.load(path, map_location="cpu")
    raise FileNotFoundError(
        f"prefix encoder 权重不存在于 {ckpt}（尝试过 pytorch_model.bin / model.safetensors）"
    )


def main() -> int:
    args = get_args()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    random.seed(args.seed)

    # CPU 推理时放开线程，否则 torch 默认只用一个核，慢得离谱。
    if args.device == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 8))

    # ---- 模型 ----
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
    patch_chatglm_tokenizer(type(tokenizer))

    model = AutoModel.from_pretrained(
        args.model_name_or_path,
        config=config,
        trust_remote_code=True,
        # **必须**显式指定 device_map=None：否则新版 transformers 会用
        # accelerate 把模型自动放到 GPU 上，即使后面 ``.to("cpu")`` 也已经
        # 占住了显存（实测：--device cpu 却占了 12.6 GB GPU 显存，
        # 把并发训练从 1.8 s/it 拖到 3.3 s/it）。
        device_map=None,
        low_cpu_mem_usage=False,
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
            new_state = {k: v for k, v in state.items() if "prefix_encoder" in k}
        model.transformer.prefix_encoder.load_state_dict(new_state, strict=False)
        print(f"已载入 prefix encoder: {ckpt} ({len(new_state)} 个张量)")
    else:
        print("警告: 未指定 --peft_checkpoint，使用基座模型（无微调）")
        init_prefix_encoder(model, None, logger)

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    model = model.to(dtype=dtype)
    model.transformer.prefix_encoder.float()
    model = model.to(args.device)
    model.eval()

    # ---- 数据 ----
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

    # ---- 逐条生成 + 拼接 + 判定 ----
    stats = {
        "n": 0,
        "apci_extracted": 0,
        "first_byte_68": 0,
        "model_length_valid": 0,
        "assembled_ok": 0,
        "apci_valid": 0,
        "apdu_parseable": 0,
        "length_match_model": 0,
    }
    per_sample: List[Dict[str, Any]] = []
    asdu_rng = random.Random(args.seed)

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

        stats["n"] += 1
        model_apci = extract_model_apci(text)
        if model_apci:
            stats["apci_extracted"] += 1

        row: Dict[str, Any] = {
            "instruction": rec["instruction"],
            "prediction": text[:600],
            "reference": rec["output"][:400],
            "model_apci": model_apci.hex() if model_apci else None,
        }

        if model_apci and model_apci[0] == 0x68:
            stats["first_byte_68"] += 1
            # 模型输出的长度字段是否合法（仅作诊断，不用于生成字节）
            if len(model_apci) > 1 and 4 <= model_apci[1] <= 253:
                stats["model_length_valid"] += 1

            # ---- 规则层：按帧类型决定要不要带 ASDU，再拼接 ----
            #
            # 关键：模型**经常省略 frame_type 字段**（实测 68%），
            # 此时必须用**长度字段**反推帧类型 ——
            #   length == 4      → S/U 帧（无 ASDU）
            #   length >= 10     → I 帧（带 ASDU）
            #
            # 另外模型有时写出互相矛盾的 frame_type 与长度字段
            # （实测约 15%）。此时以**长度字段**为准 ——
            # 与 assemble_apdu 的校正逻辑保持一致。
            frame_type = infer_frame_type(model_apci)
            try:
                if frame_type == ApduType.I:
                    asdu = generate_random_asdu(asdu_rng)
                    asdu_bytes = asdu.asdu_bytes
                else:
                    asdu_bytes = b""
                row["inferred_frame_type"] = frame_type.name if frame_type else None

                assembled = assemble_apdu(model_apci, asdu_bytes)
                stats["assembled_ok"] += 1
                row["assembled_apdu"] = assembled.apdu_bytes.hex()
                row["backfilled_length"] = assembled.declared_length

                if assembled.declared_length == assembled.model_length_field:
                    stats["length_match_model"] += 1

                # ---- 判定 ----
                apdu_bytes = assembled.apdu_bytes
                if apdu_bytes[0] == 0x68 and 4 <= apdu_bytes[1] <= 253:
                    stats["apci_valid"] += 1
                try:
                    parse_apdu(apdu_bytes)
                    stats["apdu_parseable"] += 1
                    row["parse_ok"] = True
                except Exception as exc:
                    row["parse_ok"] = False
                    row["parse_error"] = str(exc)[:200]
            except Exception as exc:
                row["assemble_error"] = str(exc)[:200]

        per_sample.append(row)
        if (i + 1) % 20 == 0:
            print(f"  已生成 {i + 1}/{len(records)}")

    elapsed = time.perf_counter() - t_start
    n = max(stats["n"], 1)

    summary = {
        "n_samples": float(stats["n"]),
        "apci_extracted_rate": round(stats["apci_extracted"] / n, 4),
        "first_byte_68_rate": round(stats["first_byte_68"] / n, 4),
        "model_length_valid_rate": round(stats["model_length_valid"] / n, 4),
        "assembled_ok_rate": round(stats["assembled_ok"] / n, 4),
        "apci_valid_rate": round(stats["apci_valid"] / n, 4),
        "apdu_parseable_rate": round(stats["apdu_parseable"] / n, 4),
        "model_length_match_rate": round(stats["length_match_model"] / n, 4),
    }

    report = {
        "summary": summary,
        "acceptance": {
            "primary_metric": "apci_valid_rate",
            "target": 0.95,
            "passed": summary["apci_valid_rate"] >= 0.95,
        },
        "layer_definitions": {
            "apci_extracted": "能从模型输出提取出 6 字节 APCI 头",
            "first_byte_68": "模型输出的 APCI 首字节 == 0x68（IEC-104 签名）",
            "model_length_valid": "模型输出的长度字段 ∈ [4,253]（诊断用，不用于生成）",
            "assembled_ok": "拼接器成功组装出 APDU",
            "apci_valid": "★ 拼接后首字节==0x68 且长度字段∈[4,253]（硬指标）",
            "apdu_parseable": "拼接后能被既有 parse_apdu 解析",
            "model_length_match": "模型长度字段 == 回填后的长度（诊断用）",
        },
        "sut": {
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
            "test_file": args.test_file,
        },
        "runtime": {
            "n_samples": len(records),
            "total_seconds": round(elapsed, 2),
            "seconds_per_sample": round(elapsed / max(len(records), 1), 3),
        },
        "samples": per_sample,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== IEC-104 APCI 头生成评估摘要（v3）===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    verdict = "通过 ✅" if report["acceptance"]["passed"] else "未通过 ❌"
    print(f"\n  硬指标 apci_valid_rate >= 0.95 : {verdict}")
    print(f"\n报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
