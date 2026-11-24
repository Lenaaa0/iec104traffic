"""孤立复现探针：在**全新进程**里只跑指定 IOA。

用于检验「跨调用状态污染」假设 —— 若某个 IOA 在孤立运行时输出正确，
但在序列中运行时输出错误，则污染成立。

用法::

    python run_holdout_isolated_repro.py 50002 230.5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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


def main() -> int:
    """在全新进程里只跑一个 IOA。"""
    ioa = int(sys.argv[1]) if len(sys.argv) > 1 else 50002
    value = float(sys.argv[2]) if len(sys.argv) > 2 else 230.5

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

    model = backend._model
    tokenizer = backend._tokenizer
    prompt = build_event_plan_v2_prompt_v21(
        "normal",
        [f"数据点1: IOA={ioa}|VALUE={value}"],
        expected_line_count=1,
        variant="single_point",
    )
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    raw = model.process_response(decoded)
    print(json.dumps(
        {"ioa": ioa, "value": value, "raw": raw,
         "correct": f"IOA={ioa}" in raw},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
