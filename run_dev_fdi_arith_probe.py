"""DSL V2 —— **FDI 变换策略：算术能力 vs DSL 上下文干扰**的分离探针。

目的
----

上一轮消融（``run_dev_fdi_transform_probe2/3.py``）已经确认：
在 DSL 上下文里，模型要么照抄 few-shot 哑元、要么整体格式退化。
但**还没有回答一个更根本的问题**：

    **ChatGLM2-6B 基座模型本身到底会不会做「原值 × 系数」这种算术？**

如果它连**纯算术 prompt** 都算不出来 ⇒ 根因是**模型算术能力**，
DSL 怎么改都没用，FDI 变换策略必须靠训练（或改用「模型出策略、
规则做确定性运算」的职责划分）。

如果它**纯算术 prompt 能算对**，但在 DSL 上下文里算不对 ⇒ 根因是
**DSL 上下文干扰**（few-shot 数值锚定 / 字段搬运任务挤占算力），
可以靠协议设计解决。

四组探针
--------

=====  ==========================  ==================================
组别    Prompt                        考察
=====  ==========================  ==================================
``A``   纯算术（无 DSL）              算术能力基线
``B``   纯算术 + 数值搬运干扰         「抄数字」会不会挤占算力
``C``   DSL 上下文（当前定稿 Prompt）  真实场景
``D``   DSL 上下文（输入块给算式）     给算式能否救回
=====  ==========================  ==================================

运行：

.. code-block:: bash

   python run_dev_fdi_arith_probe.py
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


def _shot_block() -> str:
    """当前定稿版 few-shot（哑元数值）。"""
    return (
        "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：\n"
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5"
        "|ORIGINAL_VALUE=2.5\n"
        "END\n"
    )


def _typed_spec() -> str:
    """当前定稿版规格段。"""
    return build_v21_typed_spec("fdi")


def build_probe_prompt(
    group: str, case_input: Any, original: float, factor: float, result: float
) -> str:
    """按探针组构造 Prompt。"""
    policy = f"原值乘以 {factor}"

    # ---- A：纯算术，无任何 DSL ----
    if group == "A":
        return (
            "计算题。只输出最终数字，不要解释。\n\n"
            f"{original} 乘以 {factor} 等于多少？\n"
        )

    # ---- B：纯算术 + 数值搬运干扰 ----
    if group == "B":
        return (
            "先抄写这两个数，再做乘法。只输出最终数字，不要解释。\n\n"
            f"数据点1: IOA={case_input.expected_ioas[0]}|VALUE={original}\n"
            f"数据点2: IOA={case_input.expected_ioas[0] + 1}|VALUE={factor}\n"
            f"本次共需输出 2 行事件。\n\n"
            f"现在 {original} 乘以 {factor} 等于多少？只输出数字。\n"
        )

    # ---- C：真实 DSL 上下文（当前定稿 Prompt）----
    if group == "C":
        parts = [
            V2_CORE_PROMPT_V21,
            _typed_spec(),
            _shot_block(),
            "本次输入:\n" + "\n".join(case_input.input_lines),
            "本次共需输出 1 行事件。\n",
            V2_FINAL_NOTE_V21,
        ]
        return "\n".join(parts)

    # ---- D：DSL 上下文 + 输入块给算式 ----
    if group == "D":
        lines = list(case_input.input_lines)
        lines.append(f"目标值算式: {original} 乘以 {factor}")
        parts = [
            V2_CORE_PROMPT_V21,
            _typed_spec(),
            _shot_block(),
            "本次输入:\n" + "\n".join(lines),
            "本次共需输出 1 行事件。\n",
            V2_FINAL_NOTE_V21,
        ]
        return "\n".join(parts)

    raise ValueError(f"未知探针组: {group}")


def _extract_number(text: str) -> float:
    """从文本里提取第一个数字（用于纯算术组）。"""
    import re

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError(f"输出里没有数字: {text!r}")
    return float(match.group(0))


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
    """跑四组探针。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略算术能力探针")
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
    groups = ["A", "B", "C", "D"]
    stats: Dict[str, Dict[str, int]] = {g: {"ok": 0, "n": 0} for g in groups}

    for case in cases:
        case_input = build_v2_case_input(case)
        original = float(case.ground_truth["original_value"])
        result = float(case.ground_truth["injected_value"])
        # 从策略文本里取系数
        import re

        match = re.search(r"乘以\s*([0-9.]+)", case.ground_truth["transform_policy"])
        factor = float(match.group(1)) if match else 1.0
        print("=" * 96)
        print(
            f"[{case.case_id}] original={original} factor={factor} "
            f"expect={result}"
        )
        for group in groups:
            prompt = build_probe_prompt(
                group, case_input, original, factor, result
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            raw = out["raw"]
            ok = False
            got: Any = None
            if group in ("A", "B"):
                try:
                    got = _extract_number(raw)
                    ok = abs(got - result) <= max(1e-4, abs(result) * 1e-6)
                except ValueError:
                    ok = False
            else:
                parsed = parse_event_plan_v2(raw)
                if parsed.events and parsed.events[0].target_value is not None:
                    got = parsed.events[0].target_value
                    ok = abs(float(got) - result) <= max(
                        1e-4, abs(result) * 1e-6
                    )
            stats[group]["n"] += 1
            stats[group]["ok"] += int(ok)
            print(
                f"  {group}: got={got!s:<12} exp={result:<12} "
                f"{'OK' if ok else 'FAIL'}  raw={raw!r}"
            )

    print("\n" + "=" * 96)
    for group in groups:
        s = stats[group]
        print(f"  {group}: {s['ok']}/{s['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
