"""DSL V2 —— **FDI 变换策略：规则求值覆盖失败的逐例诊断**。

用途
----

50 案例基准里 ``fdi_06`` 出现「模型没给 TARGET_VALUE ⇒ 规则求值也拿不到原值
⇒ 最终 Scenario 里的遥测值为 None ⇒ 编码器报错」。

本脚本**逐例**打印：

* 模型原始输出；
* 解析出的 ``TARGET_VALUE`` / ``ORIGINAL_VALUE`` / ``TRANSFORM``；
* 规则求值尝试与结果；
* 最终 Scenario 的业务值。

定位失败环节（模型没给？给了但错？策略没抄对？原值没抄对？）。

运行：

.. code-block:: bash

   python run_dev_fdi_diagnose.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.benchmarks import all_benchmark_cases
from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import build_v2_case_input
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
    """逐例诊断。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略逐例诊断")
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
        for c in all_benchmark_cases()
        if c.attack_type == "fdi" and c.variant == "transform_policy"
    ]
    for case in cases:
        case_input = build_v2_case_input(case)
        expected = float(case.ground_truth["injected_value"])
        original = float(case.ground_truth["original_value"])
        prompt = build_event_plan_v2_prompt_v21(
            case_input.attack_type,
            case_input.input_lines,
            expected_line_count=1,
            variant=case_input.variant,
        )
        out = _generate(backend, prompt, args.max_new_tokens)
        raw = out["raw"]
        parsed = parse_event_plan_v2(raw)
        event = parsed.events[0] if parsed.events else None
        print("=" * 100)
        print(f"[{case.case_id}] expect={expected} original={original}")
        print(f"  raw        = {raw!r}")
        print(f"  parsed.ok  = {parsed.ok}  error={parsed.error!r}")
        print(f"  rejected   = {parsed.rejected_lines}")
        print(f"  noise      = {parsed.noise_lines}")
        print(f"  terminator = {parsed.terminator_lines}")
        if event is not None:
            print(
                f"  ioa={event.ioa} target={event.target_value} "
                f"original={event.original_value} transform={event.transform!r}"
            )
            evaluated = EventPlanTranslatorV2.evaluate_transform(
                event.transform, event.original_value
            )
            print(f"  rule_eval(original from model) = {evaluated}")
            evaluated2 = EventPlanTranslatorV2.evaluate_transform(
                event.transform, original
            )
            print(f"  rule_eval(original from GT)    = {evaluated2}")
        else:
            print("  （无事件）")

        translator = EventPlanTranslatorV2(ca=case.ca, interval=0.01)
        translation = translator.translate_plan(
            parsed.events,
            name=case.name,
            attack_type="fdi",
            variant="transform_policy",
        )
        print(
            f"  translation.ok={translation.ok} "
            f"rule_evaluated={translation.rule_evaluated_fields} "
            f"fallback={list(translation.rule_fallback.keys())} "
            f"overridden={translation.model_value_overridden}"
        )
        if translation.ok and translation.scenario is not None:
            values = [
                e.asdu.value
                for e in translation.scenario.events
                if e.asdu is not None
            ]
            print(f"  scenario values = {values}")


if __name__ == "__main__":
    sys.exit(main())
