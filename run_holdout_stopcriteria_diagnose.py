"""诊断探针 II：区分「模型真实说错」与「停止准则提前截断」。

.. important::
   探针 I 发现：同一套 Prompt 构造下

   * ``IOA=10001`` -> 模型输出正确；
   * ``IOA=40000`` -> 模型输出 ``IOA=<目标IOA>|VALUE=<测量值>``（回显模板）；
   * ``IOA=40001..40005`` -> 模型输出 ``IOA=77777|VALUE=1.5``（照抄示例）。

   必须排除「**我们的停止准则提前截断了本来正确的输出**」这一可能，
   否则会把工程缺陷误判成模型能力边界。

方法：同一 Prompt 分别用

* A —— 既有停止准则（``build_v2_stopping_criteria``）；
* B —— **不使用**任何停止准则（纯 ``max_new_tokens`` 截断）

跑一遍，对比两者的原始 token 序列。

另外重复同一 Prompt 3 次，验证**确定性**（greedy 解码应完全一致）。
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


def _run(backend: ChatGLM2Backend, prompt: str, use_criteria: bool,
         max_new_tokens: int = 200):
    """跑一次推理，可选是否启用停止准则。"""
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    params: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
    }
    if use_criteria:
        params["stopping_criteria"] = StoppingCriteriaList(
            build_v2_stopping_criteria(
                tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
            )
        )
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, **params)
    latency = time.perf_counter() - start
    generated = int(outputs.shape[1]) - prompt_tokens
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return {
        "raw": model.process_response(decoded),
        "decoded": decoded,
        "generated_tokens": generated,
        "latency": round(latency, 4),
    }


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

    cases = [
        ("baseline_normal_01", 10001, 230.5),
        ("holdout_normal_01", 40000, 12.375),
        ("holdout_normal_02", 40001, 230.5),
        ("holdout_normal_05", 40004, 0.125),
        ("control_40010", 40010, -18.6),
        ("control_10002", 10002, 230.5),
    ]

    results: List[Dict[str, Any]] = []
    for tag, ioa, value in cases:
        prompt = build_event_plan_v2_prompt_v21(
            "normal",
            [f"数据点1: IOA={ioa}|VALUE={value}"],
            expected_line_count=1,
            variant="single_point",
        )
        with_criteria = _run(backend, prompt, use_criteria=True)
        without_criteria = _run(backend, prompt, use_criteria=False)
        # 确定性：同一 Prompt 再跑 2 次（有停止准则）
        repeats = [
            _run(backend, prompt, use_criteria=True)["raw"] for _ in range(2)
        ]
        deterministic = all(r == with_criteria["raw"] for r in repeats)

        entry = {
            "tag": tag,
            "ioa": ioa,
            "value": value,
            "with_criteria": with_criteria,
            "without_criteria": without_criteria,
            "deterministic_over_3_runs": deterministic,
        }
        results.append(entry)
        print("=" * 96)
        print(f"{tag}  ioa={ioa} value={value}")
        print(f"  WITH criteria   : {with_criteria['raw']!r}")
        print(f"                   tokens={with_criteria['generated_tokens']}")
        print(f"  WITHOUT criteria: {without_criteria['raw']!r}")
        print(f"                   tokens={without_criteria['generated_tokens']}")
        print(f"  deterministic(3 runs): {deterministic}")

    out = ROOT / "output" / "iec104_integration" / "_probe_stopcriteria.json"
    with out.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
