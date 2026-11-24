"""DSL V2 —— **FDI 变换策略：TRANSFORM 协议字段实证验证**（开发集）。

背景
----

已用两个独立实验确认两条根因：

1. **模型算术能力不足** —— ``run_dev_fdi_arith_systematic.py``：
   纯算术 Prompt 下准确率仅 **50%（5/10）**，
   小数乘法 **0/3**、负数×10 **0/1**、除法+加法 **0/1**。
2. **few-shot 数值锚定** —— ``run_dev_fdi_transform_probe4.py``：
   哑元含 ``TARGET_VALUE=1.5`` 时模型 100% 照抄 ``1.5``；
   换成高区分度哑元（``987.654``）仍然 100% 照抄。

因此 DSL V2 引入 **``TRANSFORM`` 字段**：
模型**表达策略**，规则引擎**确定性求值**。

本脚本验证三件事
----------------

1. 模型能否在 DSL 上下文里正确输出 ``TRANSFORM=`` 字段；
2. 模型输出的 ``TRANSFORM`` 是否**语义正确**（求值后等于期望值）；
3. 模型自己的 ``TARGET_VALUE`` 是否算对（作为**独立**指标统计）。

候选
----

=====  ==================================  =================================
组别    few-shot                            考察
=====  ==================================  =================================
``H0``  当前实现（哑元 ``1.5``，无 TRANSFORM）  基线
``H1``  哑元 + ``TRANSFORM=MUL:2.5``（有结果）  策略→结果关系可见
``H2``  哑元 + ``TRANSFORM``，**无 TARGET_VALUE**  模型无值可抄
``H3``  ``TRANSFORM`` + 中文策略文本            测试中文策略直出
=====  ==================================  =================================

运行：

.. code-block:: bash

   python run_dev_fdi_transform_validate.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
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

#: 各候选的 (few-shot 行, 规格段替换项)。
_SHOTS: Dict[str, str] = {
    "H0": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5|ORIGINAL_VALUE=2.5"
    ),
    "H1": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5|TRANSFORM=MUL:2.5"
    ),
    "H2": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|ORIGINAL_VALUE=2.5|TRANSFORM=MUL:2.5"
    ),
    "H3": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5|TRANSFORM=原值乘以 2.5"
    ),
}

#: 各候选的规格段（键清单 + 规则）。
_SPECS: Dict[str, str] = {
    "H0": build_v21_typed_spec("fdi"),
    "H1": build_v21_typed_spec("fdi", "transform_policy"),
    "H2": build_v21_typed_spec("fdi", "transform_policy"),
    "H3": build_v21_typed_spec("fdi", "transform_policy"),
}


def build_prompt(group: str, input_lines: List[str]) -> str:
    """构造候选 Prompt。"""
    parts = [
        V2_CORE_PROMPT_V21,
        _SPECS[group],
        "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
        f"{_SHOTS[group]}\n"
        "END\n",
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
    """跑 TRANSFORM 字段验证。"""
    parser = argparse.ArgumentParser(description="FDI TRANSFORM 字段验证")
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
        g: {"fmt": 0, "transform": 0, "transform_ok": 0, "target_ok": 0, "n": 0}
        for g in groups
    }

    for case in cases:
        case_input = build_v2_case_input(case)
        expected = float(case.ground_truth["injected_value"])
        original = float(case.ground_truth["original_value"])
        print("=" * 100)
        print(f"[{case.case_id}] original={original} expect={expected}")
        for group in groups:
            prompt = build_prompt(group, case_input.input_lines)
            out = _generate(backend, prompt, args.max_new_tokens)
            raw = out["raw"]
            parsed = parse_event_plan_v2(raw)
            event = parsed.events[0] if parsed.events else None
            fmt_ok = bool(parsed.events) and not parsed.rejected_lines
            transform = event.transform if event else None
            got = event.target_value if event else None
            # 策略语义正确性：把模型给的策略求值后是否等于期望值
            evaluated = (
                EventPlanTranslatorV2.evaluate_transform(transform, original)
                if transform
                else None
            )
            transform_ok = (
                evaluated is not None
                and abs(evaluated - expected) <= max(1e-4, abs(expected) * 1e-6)
            )
            target_ok = (
                got is not None
                and abs(float(got) - expected) <= max(1e-4, abs(expected) * 1e-6)
            )
            stats[group]["n"] += 1
            stats[group]["fmt"] += int(fmt_ok)
            stats[group]["transform"] += int(transform is not None)
            stats[group]["transform_ok"] += int(transform_ok)
            stats[group]["target_ok"] += int(target_ok)
            print(
                f"  {group}: fmt={fmt_ok!s:<5} transform={transform!r:<24} "
                f"evaluated={evaluated!s:<12} transform_ok={transform_ok!s:<5} "
                f"target={got!s:<10} target_ok={target_ok!s:<5}"
            )
            print(f"      raw={raw!r}")

    print("\n" + "=" * 100)
    for group in groups:
        s = stats[group]
        print(
            f"  {group}: fmt={s['fmt']}/{s['n']} "
            f"transform_field={s['transform']}/{s['n']} "
            f"transform_semantic_ok={s['transform_ok']}/{s['n']} "
            f"model_target_ok={s['target_ok']}/{s['n']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
