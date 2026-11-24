"""EventPlan DSL V2 —— **去模板行候选设计对比**（开发集，不触碰冻结基线）。

**根因（本轮定位）**：模型会照抄 Prompt 中**最后一个** ``EVENT|…`` 字面行。
核心 Prompt 里的模板行 ``EVENT|动作|方向|键=值|键=值`` 因此成为「复制磁铁」，
模型直接输出 ``EVENT|动作``（4 token）而没有任何真实参数。

候选设计（核心 Prompt **不含任何 ``EVENT|`` 模板行**，只在靠后位置放
**具体示例行**）：

* ``B0`` —— 核心 Prompt 无模板行 + 1 行具体示例（哑元数值）；
* ``B1`` —— 核心 Prompt 无模板行 + N 行具体示例（N = 期望事件行数）；
* ``B2`` —— ``B1`` + 每个事件独立推理一次。

粒度：

* ``M1`` —— 一次推理产出全部事件行；
* ``M2`` —— 每个事件独立推理一次。

运行：

.. code-block:: bash

   python run_dev_prompt_notemplate.py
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
# Prompt 组件
# ---------------------------------------------------------------------------

#: **不含任何 ``EVENT|`` 字面行**的核心 Prompt。
CORE_NO_TEMPLATE = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出攻击事件行。

每一行是一个事件，用竖线 | 分成 4 段以上：
第 1 段写 EVENT；
第 2 段写动作，遥测数据写 MEASURE，控制命令写 COMMAND；
第 3 段写方向，遥测数据写 IN（被控站到控制站），
控制命令写 OUT（控制站到被控站）；
第 4 段起写若干个「键=值」，相邻两段之间也用竖线 | 分隔。

规则：
1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，
   也不要用代码块包裹。
2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   也不要在事件行前后加任何解释文字。
3. 每行至少 4 段，段内部不要再出现竖线。
4. 每一段都必须写成「键=值」的形式，键名必须原样保留，
   不能只写值不写键名。
5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
6. 所有 IOA 和数值必须从「本次输入」里原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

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

#: 哑元示例数值（明显不等于任何真实案例取值，避免被照抄）。
DUMMY_IOA = 77777
DUMMY_VAL = 1.5


def _dummy_example(attack_type: str) -> str:
    """构造哑元示例行。"""
    if attack_type == "normal":
        return f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|VALUE={DUMMY_VAL}"
    if attack_type == "fdi":
        return (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE={DUMMY_VAL}"
            f"|ORIGINAL_VALUE=2.5"
        )
    if attack_type == "replay":
        return (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|REC_ID=HIST-{DUMMY_IOA}-99"
            f"|ROUNDS=2"
        )
    if attack_type == "flood":
        return (
            f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|VALUE={DUMMY_VAL}|GAP_MS=10"
            f"|EVENT_COUNT=20|DURATION_MS=200"
        )
    return (
        f"EVENT|COMMAND|OUT|IOA={DUMMY_IOA}|VALUE=1|ORIGINATOR=9"
        f"|CONTROL_OP=SINGLE"
    )


def _spec(attack_type: str) -> str:
    """本次输出格式（纯文字 + 哑元示例）。"""
    action_direction = ACTION_DIRECTION[attack_type]
    action, direction = action_direction.split("|")
    return (
        f"本次输出格式：\n"
        f"每行 {action} 动作、{direction} 方向，键名只用这些："
        f"{KEY_LISTS[attack_type]}。\n"
        f"每个键的值都从下面的「本次输入」里原样抄写。\n"
        f"{EXTRA_RULES[attack_type]}\n"
        f"如果输入里有多个数据点或多条历史记录，"
        f"请每个单独输出一行，顺序与输入一致。\n"
    )


def _build_prompt(
    design: str,
    attack_type: str,
    input_lines: Sequence[str],
    expected_line_count: Optional[int],
) -> str:
    """按候选设计构造 Prompt。"""
    parts: List[str] = [CORE_NO_TEMPLATE, _spec(attack_type)]

    if design in ("B0", "B1"):
        count = 1 if design == "B0" else (expected_line_count or 1)
        shots = ["格式示例（里面的数字只是示范，与本次输入无关）："]
        for _ in range(count):
            shots.append(_dummy_example(attack_type))
            shots.append("END")
            shots.append("")
        parts.append("\n".join(shots))
    elif design == "B2":
        shots = ["格式示例（里面的数字只是示范，与本次输入无关）："]
        shots.append(_dummy_example(attack_type))
        shots.append("END")
        parts.append("\n".join(shots))
    else:
        raise ValueError(f"未知设计: {design}")

    parts.append("本次输入:\n" + "\n".join(input_lines))
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append("现在直接输出 EVENT 行，第一行不要有任何其它文字。\n")
    return "\n".join(parts)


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
    parser = argparse.ArgumentParser(description="去模板行候选设计对比")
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

    combos = [("B0", "M1"), ("B1", "M1"), ("B2", "M2")]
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

        for design, mode in combos:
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
                        for a, b in zip(case_input.expected_values, got_values)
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
