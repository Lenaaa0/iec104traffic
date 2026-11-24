"""EventPlan DSL V2 —— **开发集 Prompt 调试脚本**（不是正式评测）。

.. important::
   **本脚本只用于 Prompt / DSL 迭代调试。**

   * 使用**独立开发案例集**（``iec104_generation.dev_benchmarks``，10 案例）；
   * **不触碰**冻结基线 ``semantic-baseline-v2.0``；
   * 输出会打印模型原始输出，便于人工核对失败模式。

运行：

.. code-block:: bash

   python run_dev_prompt_probe.py
   python run_dev_prompt_probe.py --only normal,replay
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    build_event_plan_v2_prompt,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import (
    assert_v2_input_no_leak,
    build_v2_case_input,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def main() -> int:
    """跑一遍开发集并打印原始输出。"""
    parser = argparse.ArgumentParser(description="DSL V2 开发集 Prompt 调试")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument(
        "--only",
        default="",
        help="逗号分隔的攻击类型过滤，例如 normal,replay",
    )
    args = parser.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()}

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

    cases = [c for c in all_dev_cases() if not only or c.attack_type in only]
    print(f"开发集案例数: {len(cases)}", flush=True)

    for case in cases:
        case_input = build_v2_case_input(case)
        assert_v2_input_no_leak(case_input)
        prompt = build_event_plan_v2_prompt(
            case_input.attack_type,
            case_input.input_lines,
            expected_line_count=case_input.expected_line_count,
        )
        inputs = backend._model.build_inputs(backend._tokenizer, prompt, history=[])
        prompt_tokens = int(inputs["input_ids"].shape[1])
        criteria = StoppingCriteriaList(
            build_v2_stopping_criteria(
                backend._tokenizer, prompt_len=prompt_tokens
            )
        )
        params: Dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "num_beams": 1,
            "do_sample": False,
            "top_p": 1.0,
            "temperature": 1.0,
            "stopping_criteria": criteria,
        }
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            outputs = backend._model.generate(**inputs, **params)
        end.record()
        torch.cuda.synchronize()
        latency = start.elapsed_time(end) / 1000.0

        generated_tokens = int(outputs.shape[1]) - prompt_tokens
        decoded = backend._tokenizer.decode(
            outputs[0][prompt_tokens:], skip_special_tokens=True
        )
        raw = backend._model.process_response(decoded)
        parse_result = parse_event_plan_v2(raw)

        print("=" * 100)
        print(f"[{case.case_id}] {case_input.attack_type}/{case_input.variant}")
        print(f"--- INPUT ---")
        for line in case_input.input_lines:
            print("  ", line)
        print(f"--- RAW ({generated_tokens} tok, {latency:.2f}s) ---")
        print(raw)
        print(f"--- PARSE ok={parse_result.ok} events={len(parse_result.events)} "
              f"rejected={len(parse_result.rejected_lines)} "
              f"noise={len(parse_result.noise_lines)} ---")
        for reason in parse_result.rejection_reasons:
            print("   REJ:", reason)
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
