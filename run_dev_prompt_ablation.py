"""EventPlan DSL V2 —— **Prompt 变体消融实验**（开发集，不触碰冻结基线）。

比较 4 种 Prompt 策略在**同一批真实模型推理**下的表现：

* ``baseline``   —— 当前实现（2 行固定 few-shot）；
* ``one_shot``   —— few-shot 只有 1 行；
* ``count_fs``   —— few-shot 行数 = 期望事件行数；
* ``per_event``  —— **每个事件一次独立推理**（Prompt 只含 1 个数据点）。

运行：

.. code-block:: bash

   python run_dev_prompt_ablation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    V2_CORE_PROMPT,
    V2_FINAL_NOTE,
    V2_MULTI_NOTE,
    V2_PLACEHOLDER_FEWSHOT,
    V2_TYPED_SPECS,
    build_event_plan_v2_prompt,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import build_v2_case_input
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


# ---------------------------------------------------------------------------
# 变体
# ---------------------------------------------------------------------------

def _variant_one_shot(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    expected_line_count: Optional[int] = None,
) -> str:
    """few-shot 只有 1 行。"""
    shots = V2_PLACEHOLDER_FEWSHOT.get(attack_type, "")
    lines = shots.splitlines()
    # 保留到第一个 END 之后（只留 1 个示例）
    cut: List[str] = []
    seen_end = False
    for line in lines:
        cut.append(line)
        if line.strip() == "END":
            seen_end = True
            break
    if seen_end:
        cut = cut[: cut.index("END") + 1]
    parts = [
        V2_CORE_PROMPT,
        V2_TYPED_SPECS.get(attack_type, V2_TYPED_SPECS["normal"]) + V2_MULTI_NOTE,
        "\n".join(cut),
        "本次输入:\n" + "\n".join(input_lines),
    ]
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append(V2_FINAL_NOTE)
    return "\n".join(parts)


def _variant_count_fs(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    expected_line_count: Optional[int] = None,
) -> str:
    """few-shot 行数 = 期望事件行数（重复同一模板 N 次）。"""
    template = {
        "normal": "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>",
        "fdi": (
            "EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>"
            "|ORIGINAL_VALUE=<原始数值>"
        ),
        "replay": (
            "EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>"
            "|ROUNDS=<重放轮数>"
        ),
        "flood": (
            "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>"
            "|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>"
        ),
        "unauthorized": (
            "EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>"
            "|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE"
        ),
    }.get(attack_type, "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>")
    count = expected_line_count or 1
    shots_lines = ["示例"]
    for _ in range(count):
        shots_lines.append(template)
        shots_lines.append("END")
        shots_lines.append("")
    parts = [
        V2_CORE_PROMPT,
        V2_TYPED_SPECS.get(attack_type, V2_TYPED_SPECS["normal"]) + V2_MULTI_NOTE,
        "\n".join(shots_lines),
        "本次输入:\n" + "\n".join(input_lines),
        f"本次共需输出 {count} 行事件。\n",
        V2_FINAL_NOTE,
    ]
    return "\n".join(parts)


def _variant_per_event(
    attack_type: str,
    input_lines: Sequence[str],
    *,
    expected_line_count: Optional[int] = None,
) -> str:
    """单事件 Prompt（只有一个数据点 / 一条历史记录）。"""
    return build_event_plan_v2_prompt(
        attack_type, input_lines, expected_line_count=1
    )


# ---------------------------------------------------------------------------
# 分组
# ---------------------------------------------------------------------------

def split_groups(case_input) -> List[List[str]]:
    """把输入块拆成「每行事件一组」。"""
    groups: List[List[str]] = []
    for line in case_input.input_lines:
        if line.startswith("数据点") or line.startswith("历史记录"):
            groups.append([line])
    if not groups:
        groups = [list(case_input.input_lines)]
    else:
        # ROUNDS 等全局参数附加到每一组
        extra = [
            line
            for line in case_input.input_lines
            if not (line.startswith("数据点") or line.startswith("历史记录"))
        ]
        groups = [g + extra for g in groups]
    return groups


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _generate(
    backend: ChatGLM2Backend,
    prompt: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """跑一次生成，返回原始输出与 token 数。"""
    model = backend._model
    tokenizer = backend._tokenizer
    assert model is not None and tokenizer is not None
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(tokenizer, prompt_len=prompt_tokens)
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
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return {
        "raw": model.process_response(decoded),
        "tokens": generated,
        "prompt_tokens": prompt_tokens,
    }


def main() -> int:
    """跑消融实验。"""
    parser = argparse.ArgumentParser(description="DSL V2 Prompt 消融")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--show", action="store_true", help="打印原始输出")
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

    variants = {
        "baseline": build_event_plan_v2_prompt,
        "one_shot": _variant_one_shot,
        "count_fs": _variant_count_fs,
    }

    cases = all_dev_cases()
    stats: Dict[str, Dict[str, int]] = {
        name: {"ioa_ok": 0, "val_ok": 0, "fmt_ok": 0, "n": 0}
        for name in list(variants) + ["per_event"]
    }

    for case in cases:
        case_input = build_v2_case_input(case)
        print("=" * 100)
        print(f"[{case.case_id}] {case_input.attack_type}/{case_input.variant} "
              f"expect_ioas={case_input.expected_ioas}")

        for name, builder in variants.items():
            prompt = builder(
                case_input.attack_type,
                case_input.input_lines,
                expected_line_count=case_input.expected_line_count,
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            parsed = parse_event_plan_v2(out["raw"])
            got_ioas = [e.ioa for e in parsed.events if e.ioa is not None]
            ioa_ok = set(got_ioas) == set(case_input.expected_ioas)
            fmt_ok = (
                len(parsed.events) > 0
                and not parsed.rejected_lines
                and not parsed.noise_lines
            )
            stats[name]["n"] += 1
            stats[name]["ioa_ok"] += int(ioa_ok)
            stats[name]["fmt_ok"] += int(fmt_ok)
            print(f"  {name:10s} tok={out['tokens']:3d} ioa_ok={ioa_ok} "
                  f"fmt_ok={fmt_ok} events={len(parsed.events)} "
                  f"rej={len(parsed.rejected_lines)} noise={len(parsed.noise_lines)}")
            if args.show:
                print("    RAW:", repr(out["raw"]))

        # per_event 变体
        groups = split_groups(case_input)
        all_events = []
        all_rej = 0
        all_noise = 0
        total_tokens = 0
        for group in groups:
            prompt = _variant_per_event(
                case_input.attack_type, group, expected_line_count=1
            )
            out = _generate(backend, prompt, args.max_new_tokens)
            total_tokens += out["tokens"]
            parsed = parse_event_plan_v2(out["raw"])
            all_events.extend(parsed.events)
            all_rej += len(parsed.rejected_lines)
            all_noise += len(parsed.noise_lines)
            if args.show:
                print(f"    [per_event] {out['raw']!r}")
        got_ioas = [e.ioa for e in all_events if e.ioa is not None]
        ioa_ok = set(got_ioas) == set(case_input.expected_ioas)
        fmt_ok = len(all_events) > 0 and all_rej == 0 and all_noise == 0
        stats["per_event"]["n"] += 1
        stats["per_event"]["ioa_ok"] += int(ioa_ok)
        stats["per_event"]["fmt_ok"] += int(fmt_ok)
        print(f"  {'per_event':10s} tok={total_tokens:3d} ioa_ok={ioa_ok} "
              f"fmt_ok={fmt_ok} events={len(all_events)} "
              f"rej={all_rej} noise={all_noise}")

    print("\n" + "=" * 100)
    print("消融汇总 (开发集 10 案例):")
    for name, s in stats.items():
        n = max(s["n"], 1)
        print(f"  {name:10s} ioa_set_exact={s['ioa_ok']}/{s['n']} "
              f"({s['ioa_ok']/n:.0%})  format_valid={s['fmt_ok']}/{s['n']} "
              f"({s['fmt_ok']/n:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
