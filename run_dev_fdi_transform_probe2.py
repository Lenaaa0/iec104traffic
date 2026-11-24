"""DSL V2 —— **FDI 变换策略示例块消融（第二轮）**（开发集，不触碰冻结基线）。

**已定位的机制**：变换策略变体的输入块里**没有** ``TARGET_VALUE``，
模型因此退化为**照抄示例里的 TARGET_VALUE**（实测 ``1.5`` / ``6``）。
显式目标值变体不受影响 —— 因为输入里有 ``TARGET_VALUE``，模型优先照抄输入。

本轮候选：

* ``E0`` —— 当前实现（示例含孤立数字 TARGET_VALUE）；
* ``E1`` —— 示例块里**同时给出变换策略**，展示「策略 → 结果」的关系；
* ``E2`` —— ``E1`` + 明确文字要求「按变换策略算出 TARGET_VALUE」；
* ``E3`` —— 示例块用**可解析的变换指令**（``TRANSFORM=MUL:3``）展示关系。

运行：

.. code-block:: bash

   python run_dev_fdi_transform_probe2.py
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


def _shot_block(variant: str) -> str:
    """按候选构造示例块。"""
    if variant == "E0":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5"
            f"|ORIGINAL_VALUE=2.5\n"
            "END\n"
        )
    if variant == "E1":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            "变换策略: 原值乘以 3\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6"
            f"|ORIGINAL_VALUE=2\n"
            "END\n"
        )
    if variant == "E2":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            "变换策略: 原值乘以 3\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6"
            f"|ORIGINAL_VALUE=2\n"
            "END\n"
            "注意：TARGET_VALUE 必须按「变换策略」对 ORIGINAL_VALUE "
            "计算得到，不能照抄示例里的数字，也不能直接抄 ORIGINAL_VALUE。\n"
        )
    if variant == "E3":
        return (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
            "变换指令: TRANSFORM=MUL:3\n"
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6"
            f"|ORIGINAL_VALUE=2\n"
            "END\n"
            "注意：TARGET_VALUE 必须按「变换指令」对 ORIGINAL_VALUE "
            "计算得到，不能照抄示例里的数字，也不能直接抄 ORIGINAL_VALUE。\n"
        )
    raise ValueError(f"未知候选: {variant}")


def build_prompt(
    variant: str, attack_type: str, input_lines: List[str]
) -> str:
    """按候选构造 Prompt。"""
    parts = [
        V2_CORE_PROMPT_V21,
        build_v21_typed_spec(attack_type),
        _shot_block(variant),
        "本次输入:\n" + "\n".join(input_lines),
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
    """跑第二轮消融。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略示例块消融 2")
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
    variants = ["E0", "E1", "E2", "E3"]
    stats: Dict[str, Dict[str, int]] = {key: {"ok": 0, "n": 0} for key in variants}

    for case in cases:
        case_input = build_v2_case_input(case)
        print("=" * 90)
        print(f"[{case.case_id}] expect_values={case_input.expected_values}")
        for line in case_input.input_lines:
            print("   ", line)
        for variant in variants:
            prompt = build_prompt(
                variant, case_input.attack_type, case_input.input_lines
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
