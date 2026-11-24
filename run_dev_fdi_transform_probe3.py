"""DSL V2 —— **FDI 变换策略示例块消融（第三轮）**（开发集，不触碰冻结基线）。

第二轮结论：把「变换策略」放进示例块（``E1`` / ``E2``）会让模型**整体退化**
（输出 ``EVENT\\n动作``）—— 示例块结构被复杂化，反而破坏了格式锚点。
``E3``（可解析变换指令）让模型输出 ``TARGET_VALUE=6`` —— 仍然照抄示例数字。

第三轮的核心问题：**能否让模型不去照抄示例里的 TARGET_VALUE？**

候选：

* ``F0`` —— 当前实现（示例含孤立数字 TARGET_VALUE）；
* ``F1`` —— **变换策略变体专用示例**：示例里**只给 ORIGINAL_VALUE 与策略**，
  **不给 TARGET_VALUE**（模板行里的 TARGET_VALUE 用占位说明）——
  即「模型必须自己算」的信号在示例里就体现出来；
* ``F2`` —— ``F1`` + 在输入块里**显式追加**一行
  ``TARGET_VALUE=按变换策略计算``（把「要算什么」写进输入）。

运行：

.. code-block:: bash

   python run_dev_fdi_transform_probe3.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import build_v2_case_input
from iec104_generation.event_plan_v2_prompt import (
    V2_CORE_PROMPT_V21,
    V2_FINAL_NOTE_V21,
    build_v21_typed_spec,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"

DUMMY_IOA = 77777

#: 变换策略变体专用的模板行（``TARGET_VALUE`` 用占位说明而非具体数字）。
PH_TRANSFORM_TEMPLATE = (
    f"EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<按策略算出的结果>"
    f"|ORIGINAL_VALUE=<原始数值>"
)


def _typed_spec(
    attack_type: str, variant: str
) -> str:
    """按变体选择规格。"""
    spec = build_v21_typed_spec(attack_type)
    if variant == "transform_policy":
        spec = spec.replace(
            f"EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>"
            f"|ORIGINAL_VALUE=<原始数值>",
            PH_TRANSFORM_TEMPLATE,
        )
    return spec


def _shot_block(variant: str, attack_type: str) -> str:
    """按候选构造示例块。"""
    if variant == "F0":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5"
            f"|ORIGINAL_VALUE=2.5\n"
            "END\n"
        )
    if variant == "F1":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=<按策略算出的结果>"
            f"|ORIGINAL_VALUE=2.5\n"
            "END\n"
        )
    if variant == "F2":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=<按策略算出的结果>"
            f"|ORIGINAL_VALUE=2.5\n"
            "END\n"
        )
    raise ValueError(f"未知候选: {variant}")


def build_prompt(
    variant: str,
    attack_type: str,
    attack_variant: str,
    input_lines: List[str],
) -> str:
    """按候选构造 Prompt。"""
    lines = list(input_lines)
    if variant == "F2" and attack_variant == "transform_policy":
        lines.append("TARGET_VALUE=按变换策略对 ORIGINAL_VALUE 计算的结果")
    parts = [
        V2_CORE_PROMPT_V21,
        _typed_spec(attack_type, attack_variant),
        _shot_block(variant, attack_type),
        "本次输入:\n" + "\n".join(lines),
        "本次共需输出 1 行事件。\n",
        V2_FINAL_NOTE_V21,
    ]
    return "\n".join(parts)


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
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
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
    return {"raw": model.process_response(decoded), "tokens": generated}


def main() -> int:
    """跑第三轮消融。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略示例块消融 3")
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

    cases = [
        c
        for c in all_dev_cases()
        if c.attack_type == "fdi" and c.variant == "transform_policy"
    ]
    variants = ["F0", "F1", "F2"]
    stats: Dict[str, Dict[str, int]] = {key: {"ok": 0, "n": 0} for key in variants}

    for case in cases:
        case_input = build_v2_case_input(case)
        print("=" * 90)
        print(f"[{case.case_id}] expect_values={case_input.expected_values}")
        for line in case_input.input_lines:
            print("   ", line)
        for variant in variants:
            prompt = build_prompt(
                variant,
                case_input.attack_type,
                case_input.variant,
                case_input.input_lines,
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            parsed = parse_event_plan_v2(out["raw"])
            got = parsed.events[0].target_value if parsed.events else None
            exp = case_input.expected_values[0]
            ok = got is not None and abs(float(got) - exp) <= max(
                1e-4, abs(exp) * 1e-6
            )
            stats[variant]["n"] += 1
            stats[variant]["ok"] += int(ok)
            print(
                f"  {variant}: got={got!s:<10} exp={exp:<10} "
                f"{'OK' if ok else 'FAIL'}  {out['raw']!r}"
            )

    print("\n" + "=" * 90)
    for variant, s in stats.items():
        print(f"  {variant}: {s['ok']}/{s['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
