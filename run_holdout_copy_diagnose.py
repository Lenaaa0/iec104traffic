"""诊断探针：模型在留出集输入上「照抄示例」是否为输入构造问题。

**目的**：区分两种可能

* (A) **输入构造缺陷** —— 我们给模型的输入本身有问题
  （键名不匹配、数值被截断、模板占位符泄漏……）；
* (B) **真实的模型能力边界** —— 输入完全正常，
  但 base 模型确实会把示例里的数字照抄过来。

诊断方法（**不改动 Prompt 模板本身**，只换输入）：

1. 同一 Prompt 模板 + 不同 IOA/VALUE 组合；
2. 与冻结基线 **完全相同** 的 IOA/VALUE 组合（控制组）；
3. 只改 IOA 不改 VALUE、只改 VALUE 不改 IOA（单变量）。

若 (2) 复现「照抄示例」，说明是**数值本身**触发的模型行为；
若 (2) 正常而 (1) 异常，说明是我们构造的输入有差异。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def generate(backend: ChatGLM2Backend, prompt: str, max_new_tokens: int = 200):
    """跑一次推理。"""
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    latency = time.perf_counter() - start
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return model.process_response(decoded), latency


def main() -> int:
    """运行诊断。"""
    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=200,
        do_sample=False,
    )
    backend._load()
    patch_chatglm_generation(type(backend._model))

    probes: List[Dict[str, Any]] = [
        # --- 控制组：冻结基线 normal_01 的原样输入 ---
        {"tag": "baseline_normal_01", "ioa": 10001, "value": 230.5},
        # --- 留出集前 6 例的实际输入 ---
        {"tag": "holdout_normal_01", "ioa": 40000, "value": 12.375},
        {"tag": "holdout_normal_02", "ioa": 40001, "value": 230.5},
        {"tag": "holdout_normal_03", "ioa": 40002, "value": 0.82},
        {"tag": "holdout_normal_04", "ioa": 40003, "value": -0.42},
        {"tag": "holdout_normal_05", "ioa": 40004, "value": 0.125},
        {"tag": "holdout_normal_06", "ioa": 40005, "value": -0.001},
        # --- 单变量：固定 IOA=40000，换 VALUE ---
        {"tag": "fixed_ioa_val_baseline", "ioa": 40000, "value": 230.5},
        {"tag": "fixed_ioa_val_10001", "ioa": 40000, "value": 100.0},
        # --- 单变量：固定 VALUE=230.5，换 IOA ---
        {"tag": "fixed_val_ioa_40000", "ioa": 40000, "value": 230.5},
        {"tag": "fixed_val_ioa_10002", "ioa": 10002, "value": 230.5},
        # --- 边界：负数 / 小数位多 ---
        {"tag": "neg_value", "ioa": 40010, "value": -18.6},
        {"tag": "many_decimals", "ioa": 40011, "value": 720.5625},
    ]

    results: List[Dict[str, Any]] = []
    for probe in probes:
        prompt = build_event_plan_v2_prompt_v21(
            "normal",
            [f"数据点1: IOA={probe['ioa']}|VALUE={probe['value']}"],
            expected_line_count=1,
            variant="single_point",
        )
        raw, latency = generate(backend, prompt)
        copied = "77777" in raw and "1.5" in raw
        placeholder = "<目标IOA>" in raw or "<测量值>" in raw
        correct = f"IOA={probe['ioa']}" in raw and str(probe["value"]) in raw
        results.append(
            {
                **probe,
                "raw": raw,
                "copied_example": copied,
                "emitted_placeholder": placeholder,
                "correct": correct,
                "latency": round(latency, 4),
            }
        )
        print(
            f"{probe['tag']:<28} ioa={probe['ioa']:<6} value={probe['value']:<10} "
            f"correct={correct!s:<5} copied_example={copied!s:<5} "
            f"placeholder={placeholder!s:<5} raw={raw!r}"
        )

    out = ROOT / "output" / "iec104_integration" / "_probe_copy_diagnose.json"
    with out.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
