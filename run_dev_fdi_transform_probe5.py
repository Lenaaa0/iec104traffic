"""DSL V2 —— **FDI 变换策略：TRANSFORM 示例形态消融（第五轮）**（开发集）。

上一轮结论
----------

* ``H1/H2/H3`` 都让模型**正确输出了 TRANSFORM 字段**
  （``MUL:3.5`` ⇒ 求值 105.0 = 期望值，语义正确）；
* 但 ``H1/H2``（简写式 TRANSFORM）**把哑元 IOA 77777 照抄进输出** ——
  示例行与期望行**结构完全一致** ⇒ 模型整行模式匹配；
* ``H3``（中文策略文本）IOA 正确，但 ``TARGET_VALUE`` 照抄哑元 6.25、
  ``ORIGINAL_VALUE`` 抄成系数 3.5。

本轮要解决的问题
----------------

**在保留「TRANSFORM 策略可表达」的同时，把 IOA 照抄率压回 0。**

候选
----

=====  ==========================================  ==========================
组别    few-shot 形态                                 考察
=====  ==========================================  ==========================
``I0``  中文 TRANSFORM + 有 TARGET_VALUE（H3）            基线
``I1``  中文 TRANSFORM + **无** TARGET_VALUE              模型无值可抄
``I2``  中文 TRANSFORM + **TRANSFORM 放在最前**           打散字段位置
``I3``  中文 TRANSFORM + 策略写在**独立说明行**           不进 EVENT 行
``I4``  中文 TRANSFORM + 哑元 ORIGINAL 取区分度值         排除数值锚定
``I5``  **两行**示例（普通行 + 策略行）                    多行示例结构
=====  ==========================================  ==========================

判定
----

* ``ioa_ok`` —— IOA 是否等于输入里的真实 IOA；
* ``transform_ok`` —— TRANSFORM 策略求值后是否等于期望值；
* ``target_ok`` —— 模型自己的 TARGET_VALUE 是否算对；
* ``original_ok`` —— ORIGINAL_VALUE 是否抄对。

运行：

.. code-block:: bash

   python run_dev_fdi_transform_probe5.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

#: 各候选的 (few-shot 段文本, 规格段)。
_SHOTS: Dict[str, str] = {
    # I0：H3 基线
    "I0": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5|TRANSFORM=原值乘以 2.5\n"
        "END\n"
    ),
    # I1：中文 TRANSFORM，无 TARGET_VALUE
    "I1": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}"
        f"|ORIGINAL_VALUE=2.5|TRANSFORM=原值乘以 2.5\n"
        "END\n"
    ),
    # I2：TRANSFORM 放在最前
    "I2": (
        f"EVENT|MEASURE|IN|TRANSFORM=原值乘以 2.5|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5|IOA={DUMMY_IOA}\n"
        "END\n"
    ),
    # I3：策略写在独立说明行（不进 EVENT 行）
    "I3": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5\n"
        "（上面那行的变换策略是：原值乘以 2.5）\n"
        "END\n"
    ),
    # I4：区分度高的哑元 ORIGINAL_VALUE
    "I4": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=987.654"
        f"|ORIGINAL_VALUE=123.456|TRANSFORM=原值乘以 8\n"
        "END\n"
    ),
    # I5：两行示例（普通行 + 策略行）
    "I5": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6.25"
        f"|ORIGINAL_VALUE=2.5\n"
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|ORIGINAL_VALUE=7.5"
        f"|TRANSFORM=原值乘以 1.5\n"
        "END\n"
    ),
}

_SPECS: Dict[str, str] = {
    key: build_v21_typed_spec("fdi", "transform_policy")
    for key in _SHOTS
}


def build_prompt(group: str, input_lines: List[str]) -> str:
    """构造候选 Prompt。"""
    parts = [
        V2_CORE_PROMPT_V21,
        _SPECS[group],
        "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
        f"{_SHOTS[group]}",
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
    """跑第五轮消融。"""
    parser = argparse.ArgumentParser(description="FDI TRANSFORM 示例形态消融 5")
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
        g: {"fmt": 0, "ioa": 0, "transform": 0, "transform_ok": 0,
            "target": 0, "original": 0, "n": 0}
        for g in groups
    }

    for case in cases:
        case_input = build_v2_case_input(case)
        expected = float(case.ground_truth["injected_value"])
        original = float(case.ground_truth["original_value"])
        exp_ioa = int(case_input.expected_ioas[0])
        print("=" * 100)
        print(f"[{case.case_id}] ioa={exp_ioa} original={original} expect={expected}")
        for group in groups:
            prompt = build_prompt(group, case_input.input_lines)
            out = _generate(backend, prompt, args.max_new_tokens)
            raw = out["raw"]
            parsed = parse_event_plan_v2(raw)
            event = parsed.events[0] if parsed.events else None
            fmt_ok = bool(parsed.events) and not parsed.rejected_lines
            ioa_ok = event is not None and event.ioa == exp_ioa
            transform = event.transform if event else None
            evaluated = (
                EventPlanTranslatorV2.evaluate_transform(transform, original)
                if transform
                else None
            )
            transform_ok = (
                evaluated is not None
                and abs(evaluated - expected) <= max(1e-4, abs(expected) * 1e-6)
            )
            got = event.target_value if event else None
            target_ok = (
                got is not None
                and abs(float(got) - expected) <= max(1e-4, abs(expected) * 1e-6)
            )
            got_orig = event.original_value if event else None
            original_ok = (
                got_orig is not None
                and abs(float(got_orig) - original) <= max(1e-4, abs(original) * 1e-6)
            )
            stats[group]["n"] += 1
            stats[group]["fmt"] += int(fmt_ok)
            stats[group]["ioa"] += int(ioa_ok)
            stats[group]["transform"] += int(transform is not None)
            stats[group]["transform_ok"] += int(transform_ok)
            stats[group]["target"] += int(target_ok)
            stats[group]["original"] += int(original_ok)
            print(
                f"  {group}: fmt={fmt_ok!s:<5} ioa={ioa_ok!s:<5} "
                f"transform_ok={transform_ok!s:<5} target_ok={target_ok!s:<5} "
                f"orig_ok={original_ok!s:<5} raw={raw!r}"
            )

    print("\n" + "=" * 100)
    for group in groups:
        s = stats[group]
        print(
            f"  {group}: fmt={s['fmt']}/{s['n']} ioa={s['ioa']}/{s['n']} "
            f"transform_field={s['transform']}/{s['n']} "
            f"transform_ok={s['transform_ok']}/{s['n']} "
            f"target_ok={s['target']}/{s['n']} orig_ok={s['original']}/{s['n']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
