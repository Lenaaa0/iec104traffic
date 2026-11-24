"""DSL V2 —— **单案例 Prompt 逐字节探针**（定位短输出与停止条件问题）。

用法：

.. code-block:: bash

   python run_single_case_probe.py --case dev_unauthorized_01 --design A2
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
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

sys.path.insert(0, str(ROOT))
from run_dev_prompt_candidates import _build_prompt, split_groups

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def main() -> int:
    """跑单案例并打印 Prompt 全文 + 原始输出。"""
    parser = argparse.ArgumentParser(description="单案例 Prompt 探针")
    parser.add_argument("--case", required=True)
    parser.add_argument("--design", default="A2")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--no-guard", action="store_true")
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

    case = next(c for c in all_dev_cases() if c.case_id == args.case)
    case_input = build_v2_case_input(case)
    prompt = _build_prompt(
        args.design,
        case_input.attack_type,
        case_input.input_lines,
        case_input.expected_line_count,
    )
    print("=" * 100)
    print(f"[{case.case_id}] design={args.design}")
    print("--- INPUT ---")
    for line in case_input.input_lines:
        print("  ", line)
    print("--- PROMPT ---")
    print(prompt)
    print("--- END PROMPT ---")

    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    params: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
    }
    if not args.no_guard:
        params["stopping_criteria"] = StoppingCriteriaList(
            build_v2_stopping_criteria(tokenizer, prompt_len=prompt_tokens)
        )

    with torch.inference_mode():
        outputs = model.generate(**inputs, **params)
    generated = int(outputs.shape[1]) - prompt_tokens
    decoded = tokenizer.decode(outputs[0][prompt_tokens:], skip_special_tokens=True)
    raw = model.process_response(decoded)
    print(f"--- RAW ({generated} tok) ---")
    print(repr(raw))
    print(f"--- RAW (printable) ---")
    print(raw)
    parsed = parse_event_plan_v2(raw)
    print(
        f"--- PARSE ok={parsed.ok} events={len(parsed.events)} "
        f"rej={len(parsed.rejected_lines)} noise={len(parsed.noise_lines)} ---"
    )
    for reason in parsed.rejection_reasons:
        print("   REJ:", reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
