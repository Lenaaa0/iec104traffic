"""DSL V2 —— **停止守卫在真实推理中的逐 token 追踪**。

目的：确认为什么 ``_LineGuard`` 没有在生成 ``请`` 时截断。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer, StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


class _Tracer:
    """记录每次停止条件调用时看到的生成文本。"""

    def __init__(self, inner: Any, tokenizer: Any, prompt_len: int) -> None:
        self.inner = inner
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.calls = 0

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        """记录并转发。"""
        self.calls += 1
        generated = input_ids[0][self.prompt_len:]
        text = self.tokenizer.decode(
            generated[-200:].tolist(), skip_special_tokens=True, errors="ignore"
        )
        result = self.inner(input_ids, scores, **kwargs)
        if self.calls >= 30:
            print(
                f"  call#{self.calls} len={generated.shape[0]} "
                f"tail={text[-60:]!r} -> {bool(result[0])}"
            )
        return result


def main() -> int:
    """跑一次 Replay 案例并追踪守卫。"""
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
    assert backend._model is not None and backend._tokenizer is not None
    patch_chatglm_generation(type(backend._model))
    model = backend._model
    tokenizer = backend._tokenizer

    prompt = build_event_plan_v2_prompt_v21(
        "replay",
        ["历史记录1: IOA=10041|REC_ID=HIST-10041-01", "ROUNDS=3"],
        expected_line_count=1,
    )
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_len = int(inputs["input_ids"].shape[1])
    print(f"prompt_len={prompt_len}")

    raw_criteria = build_v2_stopping_criteria(tokenizer, prompt_len=prompt_len)
    traced = [_Tracer(c, tokenizer, prompt_len) for c in raw_criteria]
    criteria = StoppingCriteriaList(traced)

    params: Dict[str, Any] = {
        "max_new_tokens": 200,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
        "stopping_criteria": criteria,
    }
    with torch.inference_mode():
        outputs = model.generate(**inputs, **params)
    generated = int(outputs.shape[1]) - prompt_len
    decoded = tokenizer.decode(
        outputs[0][prompt_len:], skip_special_tokens=True
    )
    raw = model.process_response(decoded)
    print(f"\ngenerated_tokens={generated}")
    print(f"RAW={raw!r}")
    print(f"call#1 tail events:")
    print(f"  criteria classes: {[type(c.inner).__name__ for c in traced]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
