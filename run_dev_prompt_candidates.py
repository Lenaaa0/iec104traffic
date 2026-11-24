"""EventPlan DSL V2 —— **Prompt 设计候选对比**（开发集，不触碰冻结基线）。

候选设计（每种都做「单次推理」与「每事件一次推理」两种粒度）：

* ``A0`` —— 当前实现：占位符模板行 + 2 行占位符 few-shot；
* ``A1`` —— **去掉占位符模板行**，改用「动作 + 方向 + 键清单」文字规格，
  few-shot 仍用占位符；
* ``A2`` —— 去掉占位符模板行，few-shot 用**固定的示例数值**（明显不等于本次输入，
  避免模型照抄示例数值），用来检验「示例数值会被照抄」这一担心；
* ``A3`` —— ``A1`` 的规格 + few-shot 完全去掉（纯键清单）。

粒度：

* ``M1`` —— 一次推理产出全部事件行；
* ``M2`` —— 每个事件独立推理一次。

运行：

.. code-block:: bash

   python run_dev_prompt_candidates.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import build_v2_case_input
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"

#: 各攻击类型的「动作|方向」。
ACTION_DIRECTION: Dict[str, str] = {
    "normal": "MEASURE|IN",
    "fdi": "MEASURE|IN",
    "replay": "MEASURE|IN",
    "flood": "MEASURE|IN",
    "unauthorized": "COMMAND|OUT",
}

#: 各攻击类型的键清单。
KEY_LISTS: Dict[str, str] = {
    "normal": "IOA、VALUE",
    "fdi": "IOA、TARGET_VALUE、ORIGINAL_VALUE",
    "replay": "IOA、REC_ID、ROUNDS",
    "flood": "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS",
    "unauthorized": "IOA、VALUE、ORIGINATOR、CONTROL_OP",
}

#: 各攻击类型的补充规则。
EXTRA_RULES: Dict[str, str] = {
    "normal": "",
    "fdi": (
        "TARGET_VALUE 填篡改后的目标数值；如果输入直接给了 TARGET_VALUE 就照抄；"
        "如果输入只给了 ORIGINAL_VALUE 和一个变换策略，"
        "TARGET_VALUE 填你按该策略算出的结果。"
        "ORIGINAL_VALUE 照抄输入里的原始值。"
        "绝不能把原始值当成 TARGET_VALUE 输出。"
    ),
    "replay": (
        "REC_ID 照抄输入里的历史记录编号。"
        "ROUNDS 照抄输入里的重放轮数。"
        "不要输出 VALUE 键，重放的数值由确定性模块从历史记录读取。"
    ),
    "flood": (
        "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。"
        "不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。"
    ),
    "unauthorized": (
        "ORIGINATOR 照抄输入里的发起者地址。"
        "CONTROL_OP 固定填 SINGLE。"
        "不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。"
    ),
}

#: ``A2`` 用的固定示例数值（明显不等于任何真实案例的取值）。
FIXED_EXAMPLE: Dict[str, str] = {
    "normal": "EVENT|MEASURE|IN|IOA=77777|VALUE=1.5",
    "fdi": "EVENT|MEASURE|IN|IOA=77777|TARGET_VALUE=1.5|ORIGINAL_VALUE=2.5",
    "replay": "EVENT|MEASURE|IN|IOA=77777|REC_ID=HIST-77777-99|ROUNDS=2",
    "flood": (
        "EVENT|MEASURE|IN|IOA=77777|VALUE=1.5|GAP_MS=10|EVENT_COUNT=20"
        "|DURATION_MS=200"
    ),
    "unauthorized": (
        "EVENT|COMMAND|OUT|IOA=77777|VALUE=1|ORIGINATOR=9|CONTROL_OP=SINGLE"
    ),
}


def _text_spec(attack_type: str) -> str:
    """纯文字规格（不含任何示例行）。"""
    action_direction = ACTION_DIRECTION[attack_type]
    action, direction = action_direction.split("|")
    return (
        f"输出的每一行有 4 段以上，用竖线 | 分隔：\n"
        f"第 1 段写 EVENT，第 2 段写 {action}，第 3 段写 {direction}，"
        f"第 4 段起写若干个「键=值」。\n"
        f"键名只用这些：{KEY_LISTS[attack_type]}。\n"
        f"每个键的值都从下面的「本次输入」里原样抄写。\n"
        f"{EXTRA_RULES[attack_type]}\n"
    )


def _one_shot_placeholder(attack_type: str) -> str:
    """1 行占位符 few-shot。"""
    shots = V2_PLACEHOLDER_FEWSHOT.get(attack_type, "")
    lines = shots.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "END":
            return "\n".join(lines[: index + 1])
    return shots


def _build_prompt(
    design: str,
    attack_type: str,
    input_lines: Sequence[str],
    expected_line_count: Optional[int],
) -> str:
    """按候选设计构造 Prompt。"""
    parts: List[str] = [V2_CORE_PROMPT]

    if design == "A0":
        parts.append(
            V2_PLACEHOLDER_FEWSHOT.get(attack_type, "")
            + V2_MULTI_NOTE
        )
        parts.append(
            "本次输出格式（输入里每个数据点对应输出一行）：\n"
            + _typed_spec_template(attack_type)
            + "\n"
            + _one_shot_placeholder(attack_type)
        )
    elif design == "A1":
        parts.append(_text_spec(attack_type) + V2_MULTI_NOTE)
        parts.append(_one_shot_placeholder(attack_type))
    elif design == "A2":
        parts.append(_text_spec(attack_type) + V2_MULTI_NOTE)
        parts.append(
            f"示例（下面的数字只是格式示范，与本次输入无关）：\n"
            f"{FIXED_EXAMPLE[attack_type]}\n"
            f"END\n"
        )
    elif design == "A3":
        parts.append(_text_spec(attack_type) + V2_MULTI_NOTE)
    else:
        raise ValueError(f"未知设计: {design}")

    parts.append("本次输入:\n" + "\n".join(input_lines))
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append(V2_FINAL_NOTE)
    return "\n".join(parts)


def _typed_spec_template(attack_type: str) -> str:
    """``A0`` 用的占位符模板行。"""
    templates = {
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
    }
    return templates[attack_type]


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
    """跑候选设计对比。"""
    parser = argparse.ArgumentParser(description="DSL V2 Prompt 候选设计对比")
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

    designs = ["A0", "A1", "A2", "A3"]
    combos = [(d, m) for d in designs for m in ("M1", "M2")]
    stats: Dict[Tuple[str, str], Dict[str, int]] = {
        combo: {"ioa_ok": 0, "fmt_ok": 0, "val_ok": 0, "n": 0, "tok": 0}
        for combo in combos
    }

    for case in all_dev_cases():
        case_input = build_v2_case_input(case)
        print("=" * 100)
        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant} "
            f"expect_ioas={case_input.expected_ioas}"
        )
        groups = split_groups(case_input)

        for design in designs:
            for mode in ("M1", "M2"):
                events = []
                rej = 0
                noise = 0
                tokens = 0
                raws: List[str] = []
                if mode == "M1":
                    prompt = _build_prompt(
                        design,
                        case_input.attack_type,
                        case_input.input_lines,
                        case_input.expected_line_count,
                    )
                    out = _generate(backend, prompt, args.max_new_tokens)
                    tokens += out["tokens"]
                    raws.append(out["raw"])
                    parsed = parse_event_plan_v2(out["raw"])
                    events.extend(parsed.events)
                    rej += len(parsed.rejected_lines)
                    noise += len(parsed.noise_lines)
                else:
                    for group in groups:
                        prompt = _build_prompt(
                            design, case_input.attack_type, group, 1
                        )
                        out = _generate(backend, prompt, args.max_new_tokens)
                        tokens += out["tokens"]
                        raws.append(out["raw"])
                        parsed = parse_event_plan_v2(out["raw"])
                        events.extend(parsed.events)
                        rej += len(parsed.rejected_lines)
                        noise += len(parsed.noise_lines)

                got_ioas = [e.ioa for e in events if e.ioa is not None]
                ioa_ok = set(got_ioas) == set(case_input.expected_ioas)
                fmt_ok = len(events) > 0 and rej == 0 and noise == 0
                got_values = []
                for e in events:
                    if e.target_value is not None:
                        got_values.append(float(e.target_value))
                    elif e.value is not None:
                        got_values.append(float(e.value))
                val_ok = True
                if (
                    case_input.attack_type != "replay"
                    and case_input.expected_values
                ):
                    val_ok = (
                        len(got_values) == len(case_input.expected_values)
                        and all(
                            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
                            for a, b in zip(
                                case_input.expected_values, got_values
                            )
                        )
                    )
                combo = (design, mode)
                stats[combo]["n"] += 1
                stats[combo]["ioa_ok"] += int(ioa_ok)
                stats[combo]["fmt_ok"] += int(fmt_ok)
                stats[combo]["val_ok"] += int(val_ok)
                stats[combo]["tok"] += tokens
                flag = "" if (ioa_ok and fmt_ok and val_ok) else "  <<<"
                print(
                    f"  {design}/{mode} tok={tokens:3d} ioa={ioa_ok!s:<5} "
                    f"fmt={fmt_ok!s:<5} val={val_ok!s:<5} "
                    f"ev={len(events)} rej={rej} noise={noise}{flag}"
                )
                if args.show and not (ioa_ok and fmt_ok and val_ok):
                    print(f"      RAW: {raws!r}")

    print("\n" + "=" * 100)
    print("候选设计汇总 (开发集 10 案例):")
    for combo in combos:
        s = stats[combo]
        n = max(s["n"], 1)
        print(
            f"  {combo[0]}/{combo[1]}  ioa={s['ioa_ok']}/{s['n']} "
            f"fmt={s['fmt_ok']}/{s['n']} val={s['val_ok']}/{s['n']} "
            f"avg_tok={s['tok']/n:.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
