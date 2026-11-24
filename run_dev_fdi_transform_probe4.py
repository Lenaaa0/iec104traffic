"""DSL V2 —— **FDI 变换策略：协议级候选方案消融（第四轮）**（开发集）。

已确认的根因
------------

1. **模型算术能力不足**（``run_dev_fdi_arith_systematic.py``）：
   纯算术 Prompt 下准确率仅 **50%（5/10）**，
   其中**小数乘法 0/3**、**负数×10 0/1**、**除法+加法 0/1**。
   ⇒ 变换策略的瓶颈**不只是 DSL**，模型本身就算不对。

2. **few-shot 数值锚定**（``run_dev_fdi_transform_probe2/3.py``）：
   在 DSL 上下文里，模型**不是算错**，而是**根本不算** ——
   直接照抄示例里的 ``TARGET_VALUE=1.5``（实测 5/5 案例均输出 1.5）。

本轮要回答的问题
----------------

**能否用协议设计，让模型至少「表达策略」而不是「照抄哑元」？**

候选
----

=====  ==========================  =========================================
组别    few-shot 形态                  考察
=====  ==========================  =========================================
``G0``  当前实现（哑元 1.5 / 2.5）      基线
``G1``  哑元改成**区分度高**的数值      排除「数值形态」因素
``G2``  哑元 + 「按策略算出」注释       文字提示能否抵消锚定
``G3``  示例带 ``TRANSFORM=`` 字段      协议级：模型表达策略，规则求值
``G4``  示例**不带** ``TARGET_VALUE``   排除锚定的上界（模型无值可抄）
``G5``  示例带 ``TRANSFORM``、无 TARGET  协议级 + 无锚定
=====  ==========================  =========================================

判定
----

* ``model_attempted`` —— 模型输出的 ``TARGET_VALUE`` 是否**不是**照抄的哑元；
* ``target_correct``  —— ``TARGET_VALUE`` 是否算对；
* ``transform_ok``    —— ``TRANSFORM`` 字段是否正确表达了策略。

运行：

.. code-block:: bash

   python run_dev_fdi_transform_probe4.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

#: 各候选的 few-shot 行 + 附加说明。
_SHOTS: Dict[str, Tuple[str, str]] = {
    # G0：当前实现
    "G0": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5|ORIGINAL_VALUE=2.5",
        "",
    ),
    # G1：区分度高的哑元数值
    "G1": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}"
        "|TARGET_VALUE=987.654|ORIGINAL_VALUE=123.456",
        "",
    ),
    # G2：哑元 + 「按策略算出」注释
    "G2": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25|ORIGINAL_VALUE=2.5",
        "（示例里 TARGET_VALUE 是按变换策略算出来的，不是抄 ORIGINAL_VALUE。）\n",
    ),
    # G3：示例带 TRANSFORM 字段
    "G3": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}"
        "|TRANSFORM=MUL:2.5|TARGET_VALUE=6.25|ORIGINAL_VALUE=2.5",
        "",
    ),
    # G4：示例不带 TARGET_VALUE
    "G4": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|ORIGINAL_VALUE=2.5",
        "",
    ),
    # G5：示例带 TRANSFORM、不带 TARGET_VALUE
    "G5": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TRANSFORM=MUL:2.5|ORIGINAL_VALUE=2.5",
        "",
    ),
}

#: 各候选「照抄哑元」的判定基准值集合。
_ANCHORS: Dict[str, set] = {
    "G0": {1.5, 2.5},
    "G1": {987.654, 123.456},
    "G2": {6.25, 2.5},
    "G3": {6.25, 2.5},
    "G4": {2.5},
    "G5": {2.5},
}


def _shot_block(group: str) -> str:
    """构造候选 few-shot 段。"""
    line, note = _SHOTS[group]
    return (
        "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
        f"{line}\n"
        "END\n"
        f"{note}"
    )


def _typed_spec(group: str) -> str:
    """构造候选规格段（G3/G5 需要在键清单里加 TRANSFORM）。"""
    spec = build_v21_typed_spec("fdi")
    if group in ("G3", "G5"):
        spec = spec.replace(
            "只输出 IOA、TARGET_VALUE、ORIGINAL_VALUE 这些键。",
            "只输出 IOA、TARGET_VALUE、ORIGINAL_VALUE、TRANSFORM 这些键。",
        )
    return spec


def build_prompt(group: str, input_lines: List[str]) -> str:
    """构造候选 Prompt。"""
    parts = [
        V2_CORE_PROMPT_V21,
        _typed_spec(group),
        _shot_block(group),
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


def _parse_transform(text: str) -> Optional[str]:
    """从原始行里提取 TRANSFORM 字段。"""
    for segment in text.split("|"):
        key, sep, val = segment.partition("=")
        if sep and key.strip().upper() == "TRANSFORM":
            return val.strip()
    return None


def main() -> int:
    """跑第四轮消融。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略协议级消融 4")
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
    groups = list(_SHOTS.keys())
    stats: Dict[str, Dict[str, int]] = {
        g: {"fmt": 0, "attempted": 0, "correct": 0, "transform": 0, "n": 0}
        for g in groups
    }

    for case in cases:
        case_input = build_v2_case_input(case)
        expected = float(case.ground_truth["injected_value"])
        print("=" * 100)
        print(f"[{case.case_id}] expect={expected}")
        for line in case_input.input_lines:
            print("   ", line)
        for group in groups:
            prompt = build_prompt(group, case_input.input_lines)
            out = _generate(backend, prompt, args.max_new_tokens)
            raw = out["raw"]
            parsed = parse_event_plan_v2(raw)
            event = parsed.events[0] if parsed.events else None
            got = event.target_value if event else None
            fmt_ok = bool(parsed.events) and not parsed.rejected_lines
            attempted = got is not None and float(got) not in _ANCHORS[group]
            correct = (
                got is not None
                and abs(float(got) - expected) <= max(1e-4, abs(expected) * 1e-6)
            )
            transform = _parse_transform(raw)
            stats[group]["n"] += 1
            stats[group]["fmt"] += int(fmt_ok)
            stats[group]["attempted"] += int(attempted)
            stats[group]["correct"] += int(correct)
            stats[group]["transform"] += int(transform is not None)
            print(
                f"  {group}: got={got!s:<12} fmt={fmt_ok!s:<5} "
                f"attempt={attempted!s:<5} correct={correct!s:<5} "
                f"transform={transform!r:<16} raw={raw!r}"
            )

    print("\n" + "=" * 100)
    for group in groups:
        s = stats[group]
        n = max(s["n"], 1)
        print(
            f"  {group}: fmt={s['fmt']}/{s['n']} "
            f"attempted={s['attempted']}/{s['n']} "
            f"correct={s['correct']}/{s['n']} "
            f"transform_field={s['transform']}/{s['n']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
