"""DSL V2 —— **IOA 数值区间敏感性探针**（开发集，不触碰冻结基线）。

发现：模型在某些 IOA 取值下会原样抄写「本次输出格式」里的占位符模板
（``EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>``），
而在另一些取值下能正确照抄真实数值。

本脚本在**同一 Prompt 结构**下只改变 IOA，定位规律。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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

#: 探针 IOA 列表（覆盖不同位数与不同前缀）。
PROBE_IOAS = [
    10001, 10009, 10011, 10043, 10061, 10070,
    11001, 12001, 15001, 18001, 19001, 19999,
    20001, 20010, 21001, 25001, 28001, 29001,
    30001, 30011, 30021, 30031, 31001, 32001,
    40001, 50001, 60001, 70001, 90001,
    999, 9999, 12345, 54321,
]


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


def main() -> int:
    """跑 IOA 探针。"""
    parser = argparse.ArgumentParser(description="IOA 区间敏感性探针")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--value", default="230.5")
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

    ok_list: List[int] = []
    bad_list: List[int] = []
    for ioa in PROBE_IOAS:
        lines = [f"数据点1: IOA={ioa}|VALUE={args.value}"]
        prompt = build_event_plan_v2_prompt(
            "normal", lines, expected_line_count=1
        )
        out = _generate(backend, prompt, args.max_new_tokens)
        parsed = parse_event_plan_v2(out["raw"])
        copied = "<" in out["raw"]
        got = parsed.events[0].ioa if parsed.events else None
        ok = (not copied) and got == ioa
        (ok_list if ok else bad_list).append(ioa)
        print(
            f"IOA={ioa:<7} tok={out['tokens']:3d} copied={copied!s:<5} "
            f"got={got!s:<7} {'OK' if ok else 'FAIL'}  {out['raw']!r}"
        )

    print("\n" + "=" * 80)
    print(f"成功 IOA: {ok_list}")
    print(f"失败 IOA: {bad_list}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
