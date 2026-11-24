"""DSL V2 —— **占位符照抄失败模式的定位脚本**（开发集，不触碰冻结基线）。

问题：某些输入下模型原样输出 ``EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>``，
把「本次输出格式」里的模板行抄了出来。

本脚本做**受控对照**：只改变 IOA / VALUE 的具体数值，观察失败是否复现，
从而判断根因是「数值形态」还是「Prompt 结构」。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    build_event_plan_v2_prompt,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def _generate(
    backend: ChatGLM2Backend, prompt: str, max_new_tokens: int
) -> Dict[str, Any]:
    """跑一次生成。"""
    model = backend._model
    tokenizer = backend._tokenizer
    assert model is not None and tokenizer is not None
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(tokenizer, prompt_len=prompt_tokens)
    )
    params: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
        "stopping_criteria": criteria,
    }
    with torch.inference_mode():
        outputs = model.generate(**inputs, **params)
    generated = int(outputs.shape[1]) - prompt_tokens
    decoded = tokenizer.decode(outputs[0][prompt_tokens:], skip_special_tokens=True)
    return {
        "raw": model.process_response(decoded),
        "tokens": generated,
        "prompt_tokens": prompt_tokens,
    }


#: 受控对照矩阵：(IOA, VALUE)
PROBE_MATRIX = [
    (10001, 230.5),
    (30001, 512.75),
    (10001, 512.75),
    (30001, 230.5),
    (30002, 128.5),
    (30003, 7.25),
    (30004, 0.91),
    (10009, 110.25),
    (10010, 22.5),
    (10011, 0.93),
]


def main() -> int:
    """跑受控对照。"""
    parser = argparse.ArgumentParser(description="占位符照抄根因定位")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    backend._load()
    assert backend._model is not None and backend._tokenizer is not None
    patch_chatglm_generation(type(backend._model))

    for ioa, value in PROBE_MATRIX:
        lines = [f"数据点1: IOA={ioa}|VALUE={value}"]
        prompt = build_event_plan_v2_prompt(
            "normal", lines, expected_line_count=1
        )
        out = _generate(backend, prompt, args.max_new_tokens)
        parsed = parse_event_plan_v2(out["raw"])
        placeholder = "<" in out["raw"]
        print(
            f"IOA={ioa:<7} VALUE={value:<8} tok={out['tokens']:3d} "
            f"placeholder={placeholder!s:<5} events={len(parsed.events)} "
            f"got={parsed.events[0].ioa if parsed.events else None}/"
            f"{parsed.events[0].value if parsed.events else None}"
        )
        print(f"    RAW: {out['raw']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
