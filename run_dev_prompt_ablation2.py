"""EventPlan DSL V2 —— **Prompt 结构 × 调用粒度消融**（开发集，不触碰冻结基线）。

要回答的问题：

1. **Prompt 结构**：占位符模板 ``IOA=<目标IOA>`` 是否是「照抄占位符」的诱因？
   变体：

   * ``S0`` —— 当前实现（占位符模板 + 2 行占位符 few-shot）；
   * ``S1`` —— **键清单式**规格（不出现任何示例行），保留 1 行占位符 few-shot；
   * ``S2`` —— **填值模板**规格（示例行用本次输入的真实值），1 行占位符 few-shot；
   * ``S3`` —— 键清单式规格，**无 few-shot**。

2. **调用粒度**：一次推理产出全部事件行 vs **每个事件一次推理**。

运行：

.. code-block:: bash

   python run_dev_prompt_ablation2.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.event_plan_v2 import (
    V2_CORE_PROMPT,
    V2_FINAL_NOTE,
    V2_PLACEHOLDER_FEWSHOT,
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
# 各攻击类型的键清单（不泄露数值）
# ---------------------------------------------------------------------------

KEY_LISTS: Dict[str, str] = {
    "normal": "IOA、VALUE",
    "fdi": "IOA、TARGET_VALUE、ORIGINAL_VALUE",
    "replay": "IOA、REC_ID、ROUNDS",
    "flood": "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS",
    "unauthorized": "IOA、VALUE、ORIGINATOR、CONTROL_OP",
}

ACTION_DIRECTION: Dict[str, str] = {
    "normal": "MEASURE、IN",
    "fdi": "MEASURE、IN",
    "replay": "MEASURE、IN",
    "flood": "MEASURE、IN",
    "unauthorized": "COMMAND、OUT",
}

EXTRA_RULES: Dict[str, str] = {
    "normal": "",
    "fdi": (
        "- TARGET_VALUE 填篡改后的目标数值。如果输入直接给了 TARGET_VALUE 就照抄；"
        "如果输入只给了 ORIGINAL_VALUE 和一个变换策略，"
        "TARGET_VALUE 填你按该策略算出的结果。\n"
        "- ORIGINAL_VALUE 照抄输入里的原始值。\n"
        "- 绝不能把原始值当成 TARGET_VALUE 输出。\n"
    ),
    "replay": (
        "- REC_ID 照抄输入里的历史记录编号。\n"
        "- ROUNDS 照抄输入里的重放轮数。\n"
        "- 不要输出 VALUE 键，重放的数值由确定性模块从历史记录读取。\n"
    ),
    "flood": (
        "- IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。\n"
        "- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。\n"
    ),
    "unauthorized": (
        "- ORIGINATOR 照抄输入里的发起者地址。\n"
        "- CONTROL_OP 固定填 SINGLE。\n"
        "- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。\n"
    ),
}


def _key_list_spec(attack_type: str) -> str:
    """键清单式规格（不含任何示例行）。"""
    return (
        f"本次输出的每一行格式：\n"
        f"EVENT|{ACTION_DIRECTION[attack_type]}|键=值|键=值\n"
        f"\n"
        f"键名只用这 {len(KEY_LISTS[attack_type].split('、'))} 个："
        f"{KEY_LISTS[attack_type]}。\n"
        f"每个键的值都从下面的「本次输入」里原样抄写，"
        f"值必须紧跟在等号后面。\n"
        f"{EXTRA_RULES[attack_type]}"
    )


def _filled_spec(attack_type: str, input_lines: Sequence[str]) -> str:
    """填值模板规格（示例行用本次输入的真实值）。"""
    first = ""
    for line in input_lines:
        if "IOA=" in line:
            first = line.split("IOA=", 1)[1].split("|", 1)[0]
            break
    templates = {
        "normal": f"EVENT|MEASURE|IN|IOA={first}|VALUE=<测量值>",
        "fdi": (
            f"EVENT|MEASURE|IN|IOA={first}|TARGET_VALUE=<篡改后的目标数值>"
            f"|ORIGINAL_VALUE=<原始数值>"
        ),
        "replay": (
            f"EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>"
            f"|ROUNDS=<重放轮数>"
        ),
        "flood": (
            f"EVENT|MEASURE|IN|IOA={first}|VALUE=<测量值>|GAP_MS=<间隔毫秒>"
            f"|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>"
        ),
        "unauthorized": (
            f"EVENT|COMMAND|OUT|IOA={first}|VALUE=<控制数值>"
            f"|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE"
        ),
    }
    return (
        f"本次输出的每一行格式：\n"
        f"{templates[attack_type]}\n"
        f"\n"
        f"键名只用这些：{KEY_LISTS[attack_type]}。\n"
        f"每个键的值都从下面的「本次输入」里原样抄写。\n"
        f"{EXTRA_RULES[attack_type]}"
    )


def _one_shot_fewshot(attack_type: str) -> str:
    """只有 1 行示例的 few-shot。"""
    shots = V2_PLACEHOLDER_FEWSHOT.get(attack_type, "")
    lines = shots.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "END":
            return "\n".join(lines[: index + 1])
    return shots


def _build_prompt(
    structure: str,
    attack_type: str,
    input_lines: Sequence[str],
    expected_line_count: Optional[int],
) -> str:
    """按结构变体构造 Prompt。"""
    if structure == "S0":
        spec = (
            f"本次输出格式（输入里每个数据点对应输出一行）：\n"
            f"{_filled_spec(attack_type, input_lines).splitlines()[1]}\n\n"
            f"只输出 {KEY_LISTS[attack_type]} 这些键。\n"
            f"如果输入里有多个数据点或多条历史记录，"
            f"请每个单独输出一行，顺序与输入一致。\n"
        )
        parts = [
            V2_CORE_PROMPT,
            spec,
            V2_PLACEHOLDER_FEWSHOT.get(attack_type, ""),
            "本次输入:\n" + "\n".join(input_lines),
        ]
    elif structure == "S1":
        parts = [
            V2_CORE_PROMPT,
            _key_list_spec(attack_type),
            _one_shot_fewshot(attack_type),
            "本次输入:\n" + "\n".join(input_lines),
        ]
    elif structure == "S2":
        parts = [
            V2_CORE_PROMPT,
            _filled_spec(attack_type, input_lines),
            _one_shot_fewshot(attack_type),
            "本次输入:\n" + "\n".join(input_lines),
        ]
    elif structure == "S3":
        parts = [
            V2_CORE_PROMPT,
            _key_list_spec(attack_type),
            "本次输入:\n" + "\n".join(input_lines),
        ]
    else:
        raise ValueError(f"未知结构变体: {structure}")

    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append(V2_FINAL_NOTE)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 分组
# ---------------------------------------------------------------------------

def split_groups(case_input) -> List[List[str]]:
    """把输入块拆成「每行事件一组」。"""
    groups: List[List[str]] = []
    extras: List[str] = []
    for line in case_input.input_lines:
        if line.startswith("数据点") or line.startswith("历史记录"):
            groups.append([line])
        else:
            extras.append(line)
    if not groups:
        return [list(case_input.input_lines)]
    return [g + extras for g in groups]


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------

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
    decoded = tokenizer.decode(outputs[0][prompt_tokens:], skip_special_tokens=True)
    return {
        "raw": model.process_response(decoded),
        "tokens": generated,
        "prompt_tokens": prompt_tokens,
    }


def main() -> int:
    """跑结构 × 粒度消融。"""
    parser = argparse.ArgumentParser(description="DSL V2 Prompt 结构消融")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--show", action="store_true")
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

    structures = ["S0", "S1", "S2", "S3"]
    combos = [(s, m) for s in structures for m in ("M1", "M2")]
    stats: Dict[Tuple[str, str], Dict[str, int]] = {
        combo: {"ioa_ok": 0, "fmt_ok": 0, "val_ok": 0, "n": 0, "tok": 0}
        for combo in combos
    }

    for case in all_dev_cases():
        case_input = build_v2_case_input(case)
        print("=" * 100)
        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant} "
            f"expect_ioas={case_input.expected_ioas} "
            f"expect_values={case_input.expected_values}"
        )
        groups = split_groups(case_input)

        for structure in structures:
            for mode in ("M1", "M2"):
                events = []
                rej = 0
                noise = 0
                tokens = 0
                if mode == "M1":
                    prompt = _build_prompt(
                        structure,
                        case_input.attack_type,
                        case_input.input_lines,
                        case_input.expected_line_count,
                    )
                    out = _generate(backend, prompt, args.max_new_tokens)
                    tokens += out["tokens"]
                    parsed = parse_event_plan_v2(out["raw"])
                    events.extend(parsed.events)
                    rej += len(parsed.rejected_lines)
                    noise += len(parsed.noise_lines)
                    raw_all = out["raw"]
                else:
                    raw_all = []
                    for group in groups:
                        prompt = _build_prompt(
                            structure, case_input.attack_type, group, 1
                        )
                        out = _generate(backend, prompt, args.max_new_tokens)
                        tokens += out["tokens"]
                        parsed = parse_event_plan_v2(out["raw"])
                        events.extend(parsed.events)
                        rej += len(parsed.rejected_lines)
                        noise += len(parsed.noise_lines)
                        raw_all.append(out["raw"])

                got_ioas = [e.ioa for e in events if e.ioa is not None]
                ioa_ok = set(got_ioas) == set(case_input.expected_ioas)
                fmt_ok = len(events) > 0 and rej == 0 and noise == 0
                # 数值：Replay 不适用
                got_values = []
                for e in events:
                    if e.target_value is not None:
                        got_values.append(float(e.target_value))
                    elif e.value is not None:
                        got_values.append(float(e.value))
                val_ok = True
                if case_input.attack_type != "replay" and case_input.expected_values:
                    val_ok = (
                        len(got_values) == len(case_input.expected_values)
                        and all(
                            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
                            for a, b in zip(case_input.expected_values, got_values)
                        )
                    )
                combo = (structure, mode)
                stats[combo]["n"] += 1
                stats[combo]["ioa_ok"] += int(ioa_ok)
                stats[combo]["fmt_ok"] += int(fmt_ok)
                stats[combo]["val_ok"] += int(val_ok)
                stats[combo]["tok"] += tokens
                flag = "" if (ioa_ok and fmt_ok and val_ok) else "  <<<"
                print(
                    f"  {structure}/{mode} tok={tokens:3d} ioa_ok={ioa_ok!s:<5} "
                    f"fmt_ok={fmt_ok!s:<5} val_ok={val_ok!s:<5} "
                    f"ev={len(events)} rej={rej} noise={noise}{flag}"
                )
                if args.show and not (ioa_ok and fmt_ok and val_ok):
                    print(f"      RAW: {raw_all!r}")

    print("\n" + "=" * 100)
    print("消融汇总 (开发集 10 案例):")
    for combo in combos:
        s = stats[combo]
        n = max(s["n"], 1)
        print(
            f"  {combo[0]}/{combo[1]}  ioa={s['ioa_ok']}/{s['n']} "
            f"fmt={s['fmt_ok']}/{s['n']} val={s['val_ok']}/{s['n']} "
            f"all_ok={sum(1 for _ in [0])and ''}"
            f"avg_tok={s['tok']/n:.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
