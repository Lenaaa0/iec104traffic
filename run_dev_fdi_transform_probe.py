"""DSL V2 —— **FDI 变换策略哑元示例消融**（开发集，不触碰冻结基线）。

问题：模型在变换策略变体里**照抄哑元示例的 TARGET_VALUE**（实测 ``1.5``）。

假设：哑元示例若展示「``TARGET_VALUE`` 是由 ``ORIGINAL_VALUE`` **推导**出来的」
关系（而不是一个孤立的数字），模型会更倾向于自己去算。

哑元示例候选：

* ``D0`` —— 当前实现（孤立数字 ``TARGET_VALUE=1.5`` / ``ORIGINAL_VALUE=2.5``）；
* ``D1`` —— **可推导关系**（``ORIGINAL_VALUE=2`` → ``TARGET_VALUE=6``，即 ×3）；
* ``D2`` —— 可推导关系 + 显式文字说明「示例里 TARGET_VALUE = ORIGINAL_VALUE × 3」。

运行：

.. code-block:: bash

   python run_dev_fdi_transform_probe.py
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

#: 各候选的哑元示例行 + 说明。
DUMMY_VARIANTS: Dict[str, Dict[str, str]] = {
    "D0": {
        "shot": (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5"
            f"|ORIGINAL_VALUE=2.5"
        ),
        "note": "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：",
    },
    "D1": {
        "shot": (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6"
            f"|ORIGINAL_VALUE=2"
        ),
        "note": "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：",
    },
    "D2": {
        "shot": (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=6"
            f"|ORIGINAL_VALUE=2"
        ),
        "note": (
            "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）。"
            "注意示例里 TARGET_VALUE 是根据 ORIGINAL_VALUE 算出来的，"
            "不是照抄 ORIGINAL_VALUE："
        ),
    },
}


def build_prompt(
    variant: str, attack_type: str, input_lines: List[str]
) -> str:
    """按候选构造 Prompt。"""
    dummy = DUMMY_VARIANTS[variant]
    parts = [
        V2_CORE_PROMPT_V21,
        build_v21_typed_spec(attack_type),
        dummy["note"] + "\n" + dummy["shot"] + "\nEND\n",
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
    """跑 FDI 变换策略消融。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略哑元示例消融")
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
    stats: Dict[str, Dict[str, int]] = {
        key: {"ok": 0, "n": 0} for key in DUMMY_VARIANTS
    }

    for case in cases:
        case_input = build_v2_case_input(case)
        print("=" * 90)
        print(f"[{case.case_id}] expect_values={case_input.expected_values}")
        for line in case_input.input_lines:
            print("   ", line)
        for variant in DUMMY_VARIANTS:
            prompt = build_prompt(
                variant, case_input.attack_type, case_input.input_lines
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            parsed = parse_event_plan_v2(out["raw"])
            got = (
                parsed.events[0].target_value if parsed.events else None
            )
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
