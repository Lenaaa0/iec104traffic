"""EventPlan DSL V2 —— **可组合 Prompt 设计全因子消融**（开发集，不触碰冻结基线）。

本轮定位到的两个根因：

1. **模板复制磁铁** —— 核心 Prompt 里的字面模板行 ``EVENT|动作|方向|键=值|键=值``
   会被模型原样抄成 ``EVENT|动作``（4 token）；
2. **示例复制磁铁** —— few-shot 示例行里的数值（``77777``）会被模型当成
   「应该输出的值」照抄。

设计因子（可组合）：

* ``core``   —— ``tpl``（含模板行） / ``no_tpl``（不含任何 ``EVENT|`` 字面行）
* ``spec``   —— ``ph``（占位符模板行） / ``prose``（纯文字键清单）
* ``shot``   —— ``ph``（占位符示例） / ``dummy``（哑元数值示例） / ``none``
* ``mode``   —— ``M1``（一次推理产出全部行） / ``M2``（每事件独立推理）

运行：

.. code-block:: bash

   python run_dev_prompt_factorial.py
   python run_dev_prompt_factorial.py --filter M2
"""

from __future__ import annotations

import argparse
import itertools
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
# 核心 Prompt（两个版本）
# ---------------------------------------------------------------------------

CORE_TPL = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出攻击事件行。

输出格式（严格遵守，一行一个事件）：
EVENT|动作|方向|键=值|键=值

第 1 段固定写 EVENT。
第 2 段写动作，只能是 MEASURE（遥测数据）或 COMMAND（控制命令）。
第 3 段写方向，只能是 IN（被控站到控制站，用于遥测）
或 OUT（控制站到被控站，用于控制命令）。
第 4 段起写若干个「键=值」，各个键值之间用竖线 | 分隔。

规则：
1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，
   也不要用代码块包裹。
2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   也不要在事件行前后加任何解释文字。
3. 每行至少 4 段，段与段之间用竖线 | 隔开，段内部不要再出现竖线。
4. 每一段都必须写成「键=值」的形式，键名必须原样保留，不能只写值不写键名。
5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
6. 所有 IOA 和数值必须从「本次输入」里原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

CORE_NO_TPL = """你是 IEC 60870-5-104 攻击事件规划器。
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
4. 每一段都必须写成「键=值」的形式，键名必须原样保留，不能只写值不写键名。
5. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
6. 所有 IOA 和数值必须从「本次输入」里原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

CORES = {"tpl": CORE_TPL, "no_tpl": CORE_NO_TPL}

# ---------------------------------------------------------------------------
# 各攻击类型的规格
# ---------------------------------------------------------------------------

ACTION_DIRECTION: Dict[str, str] = {
    "normal": ("MEASURE", "IN"),
    "fdi": ("MEASURE", "IN"),
    "replay": ("MEASURE", "IN"),
    "flood": ("MEASURE", "IN"),
    "unauthorized": ("COMMAND", "OUT"),
}

KEY_LISTS: Dict[str, str] = {
    "normal": "IOA、VALUE",
    "fdi": "IOA、TARGET_VALUE、ORIGINAL_VALUE",
    "replay": "IOA、REC_ID、ROUNDS",
    "flood": "IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS",
    "unauthorized": "IOA、VALUE、ORIGINATOR、CONTROL_OP",
}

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

#: 占位符模板行（``spec=ph``）。
PH_TEMPLATE: Dict[str, str] = {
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

#: 占位符示例（``shot=ph``）。
PH_SHOT: Dict[str, str] = {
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

#: 哑元示例（``shot=dummy``）—— 数值明显不等于任何真实案例取值。
DUMMY_IOA = 77777
DUMMY_SHOT: Dict[str, str] = {
    "normal": f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|VALUE=1.5",
    "fdi": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|TARGET_VALUE=1.5|ORIGINAL_VALUE=2.5"
    ),
    "replay": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|REC_ID=HIST-{DUMMY_IOA}-99|ROUNDS=2"
    ),
    "flood": (
        f"EVENT|MEASURE|IN|IOA={DUMMY_IOA}|VALUE=1.5|GAP_MS=10|EVENT_COUNT=20"
        f"|DURATION_MS=200"
    ),
    "unauthorized": (
        f"EVENT|COMMAND|OUT|IOA={DUMMY_IOA}|VALUE=1|ORIGINATOR=9"
        f"|CONTROL_OP=SINGLE"
    ),
}


def _spec(attack_type: str, kind: str) -> str:
    """本次输出格式段。"""
    action, direction = ACTION_DIRECTION[attack_type]
    if kind == "ph":
        return (
            f"本次输出格式（输入里每个数据点对应输出一行）：\n"
            f"{PH_TEMPLATE[attack_type]}\n\n"
            f"只输出 {KEY_LISTS[attack_type]} 这些键。\n"
            f"如果输入里有多个数据点或多条历史记录，"
            f"请每个单独输出一行，顺序与输入一致。\n"
        )
    return (
        f"本次输出格式：\n"
        f"每行 {action} 动作、{direction} 方向，"
        f"键名只用这些：{KEY_LISTS[attack_type]}。\n"
        f"每个键的值都从下面的「本次输入」里原样抄写。\n"
        f"{EXTRA_RULES[attack_type]}\n"
        f"如果输入里有多个数据点或多条历史记录，"
        f"请每个单独输出一行，顺序与输入一致。\n"
    )


def _shots(attack_type: str, kind: str, count: int) -> str:
    """示例段。"""
    if kind == "none":
        return ""
    template = PH_SHOT[attack_type] if kind == "ph" else DUMMY_SHOT[attack_type]
    label = (
        "示例（尖括号里的文字是占位说明，必须替换成本次输入里的真实值）："
        if kind == "ph"
        else "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）："
    )
    lines = [label]
    for _ in range(count):
        lines.append(template)
        lines.append("END")
        lines.append("")
    return "\n".join(lines)


def build_prompt(
    core: str,
    spec: str,
    shot: str,
    attack_type: str,
    input_lines: Sequence[str],
    expected_line_count: Optional[int],
) -> str:
    """按因子组合构造 Prompt。"""
    parts: List[str] = [CORES[core], _spec(attack_type, spec)]
    shot_text = _shots(attack_type, shot, expected_line_count or 1)
    if shot_text:
        parts.append(shot_text)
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
    """跑全因子消融。"""
    parser = argparse.ArgumentParser(description="全因子 Prompt 消融")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--filter", default="", help="只跑包含该子串的组合")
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

    combos = [
        (core, spec, shot, mode)
        for core in ("tpl", "no_tpl")
        for spec in ("ph", "prose")
        for shot in ("ph", "dummy", "none")
        for mode in ("M1", "M2")
    ]
    if args.filter:
        combos = [c for c in combos if args.filter in "/".join(c)]

    stats: Dict[Tuple[str, str, str, str], Dict[str, int]] = {
        combo: {"ioa": 0, "fmt": 0, "val": 0, "all": 0, "n": 0, "tok": 0}
        for combo in combos
    }

    cases = all_dev_cases()
    for combo in combos:
        core, spec, shot, mode = combo
        label = f"{core}/{spec}/{shot}/{mode}"
        for case in cases:
            case_input = build_v2_case_input(case)
            groups = split_groups(case_input)
            events = []
            rej = 0
            noise = 0
            tokens = 0
            raws: List[str] = []
            if mode == "M1":
                prompt = build_prompt(
                    core,
                    spec,
                    shot,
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
                    prompt = build_prompt(
                        core, spec, shot, case_input.attack_type, group, 1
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
            stats[combo]["n"] += 1
            stats[combo]["ioa"] += int(ioa_ok)
            stats[combo]["fmt"] += int(fmt_ok)
            stats[combo]["val"] += int(val_ok)
            stats[combo]["all"] += int(ioa_ok and fmt_ok and val_ok)
            stats[combo]["tok"] += tokens
            if args.show and not (ioa_ok and fmt_ok and val_ok):
                print(f"    [{label}] {case.case_id}: {raws!r}")

    print("\n" + "=" * 100)
    print("全因子消融汇总 (开发集 10 案例):")
    rows = []
    for combo, s in stats.items():
        n = max(s["n"], 1)
        rows.append(
            (
                s["all"] / n,
                s["ioa"] / n,
                s["fmt"] / n,
                s["val"] / n,
                s["tok"] / n,
                "/".join(combo),
                s,
            )
        )
    rows.sort(reverse=True)
    for allr, ior, fmtr, valr, tokr, label, s in rows:
        print(
            f"  {label:26s} all={s['all']:2d}/{s['n']} ({allr:5.0%})  "
            f"ioa={s['ioa']:2d} fmt={s['fmt']:2d} val={s['val']:2d}  "
            f"avg_tok={tokr:.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
