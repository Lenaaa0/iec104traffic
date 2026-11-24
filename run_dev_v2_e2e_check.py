"""DSL V2 —— **开发集端到端验证**（TRANSFORM 字段接入后的回归确认）。

在跑 50 案例冻结基线之前，先用**独立开发集**确认：

* 新 Prompt（``variant=transform_policy``）在 DSL 上下文里行为正确；
* ``TRANSFORM`` 字段被正确解析；
* 规则求值接入后 provenance 不串味（规则求值不计入模型参数）；
* 非 FDI 案例的行为**没有**因为本次改动而退化。

运行：

.. code-block:: bash

   python run_dev_v2_e2e_check.py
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

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
    split_v2_input_groups,
)
from iec104_generation.event_plan_v2_eval import (
    aggregate_v2_evaluations,
    evaluate_v2_case,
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
    return {
        "raw": model.process_response(decoded),
        "tokens": generated,
        "prompt_tokens": prompt_tokens,
    }


def main() -> int:
    """跑开发集端到端验证。"""
    parser = argparse.ArgumentParser(description="开发集端到端验证")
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

    evaluations = []
    for case in all_dev_cases():
        case_input = build_v2_case_input(case)
        groups = split_v2_input_groups(case_input.input_lines)
        raws: List[str] = []
        prompts: List[str] = []
        total_tokens = 0
        for group in groups:
            prompt = build_event_plan_v2_prompt_v21(
                case_input.attack_type,
                group,
                expected_line_count=1,
                variant=case_input.variant,
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            raws.append(out["raw"])
            prompts.append(prompt)
            total_tokens += out["tokens"]
        raw = "\n".join(raws)

        parse_result = parse_event_plan_v2(raw)
        translator = EventPlanTranslatorV2(
            ca=case.ca,
            interval=0.01,
            replay_records=case_input.replay_records,
        )
        translation = translator.translate_plan(
            parse_result.events,
            name=case.name,
            attack_type=case_input.attack_type,
            variant=case_input.variant,
        )
        evaluation = evaluate_v2_case(
            case_id=case.case_id,
            attack_type=case_input.attack_type,
            variant=case_input.variant,
            raw_output=raw,
            parse_result=parse_result,
            translation=translation if translation.ok else None,
            expected_ioas=case_input.expected_ioas,
            expected_values=case_input.expected_values,
            prompt=prompts[0] if prompts else "",
            generated_tokens=total_tokens,
            prompt_tokens=sum(
                _generate.__defaults__[0] if False else 0 for _ in []
            ) or 0,
        )
        evaluations.append(evaluation)
        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant}: "
            f"fmt={evaluation.format_valid} ioa={evaluation.ioa_set_exact} "
            f"val={evaluation.value_exact} "
            f"transform={evaluation.transform_expression!r} "
            f"tf_ok={evaluation.transform_semantic_ok} "
            f"fallback={list(evaluation.rule_fallback.keys())} "
            f"rule_eval={len(translation.rule_evaluated_fields)} "
            f"raw={raw!r}",
            flush=True,
        )

    summary = aggregate_v2_evaluations(evaluations)
    print("\n" + "=" * 90)
    import json

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
