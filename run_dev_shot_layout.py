"""DSL V2 —— **示例段布局消融**（开发集，不触碰冻结基线）。

要回答的问题：**示例段里 ``END`` 放在哪里？**

基座模型会把 few-shot 当成「对话历史」来续写。如果每个示例行后面都紧跟
``END``，模型会学到「写完一行就写 END」—— 这正是多行输出退化的根因。

布局候选：

* ``L0`` —— 每个示例行后紧跟 ``END``（当前实现）；
* ``L1`` —— 所有示例行写完后，最后才写一个 ``END``（块状）；
* ``L2`` —— 所有示例行写完后写 ``END``，且**不写** ``END`` 前的空行；
* ``L3`` —— 无 ``END`` 示例行（只在 Prompt 末尾要求写 END）。

粒度：``M1``（一次推理） / ``M2``（每事件独立推理）。

运行：

.. code-block:: bash

   python run_dev_shot_layout.py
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
from iec104_generation.event_plan_v2_prompt import (
    V2_CORE_PROMPT_V21,
    V2_DUMMY_SHOT,
    V2_FINAL_NOTE_V21,
    build_v21_typed_spec,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def _shot_block(
    layout: str, attack_type: str, count: int
) -> str:
    """按布局构造示例段。"""
    template = V2_DUMMY_SHOT[attack_type]
    label = "格式示例（下面的数字只是示范，与本次输入无关，不要照抄）："
    if layout == "L0":
        lines = [label]
        for _ in range(count):
            lines.append(template)
            lines.append("END")
            lines.append("")
        return "\n".join(lines)
    if layout == "L1":
        lines = [label]
        for _ in range(count):
            lines.append(template)
        lines.append("END")
        lines.append("")
        return "\n".join(lines)
    if layout == "L2":
        lines = [label]
        for _ in range(count):
            lines.append(template)
        lines.append("END")
        return "\n".join(lines)
    if layout == "L3":
        return label + "\n" + template
    raise ValueError(f"未知布局: {layout}")


def build_prompt(
    layout: str,
    attack_type: str,
    input_lines: Sequence[str],
    expected_line_count: Optional[int],
) -> str:
    """按布局构造 Prompt。"""
    count = expected_line_count or 1
    parts = [
        V2_CORE_PROMPT_V21,
        build_v21_typed_spec(attack_type),
        _shot_block(layout, attack_type, count),
        "本次输入:\n" + "\n".join(input_lines),
    ]
    if expected_line_count is not None:
        parts.append(f"本次共需输出 {expected_line_count} 行事件。\n")
    parts.append(V2_FINAL_NOTE_V21)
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
    """跑布局消融。"""
    parser = argparse.ArgumentParser(description="示例段布局消融")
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

    layouts = ["L0", "L1", "L2", "L3"]
    combos = [(lay, mode) for lay in layouts for mode in ("M1", "M2")]
    stats: Dict[Tuple[str, str], Dict[str, int]] = {
        combo: {"ioa": 0, "fmt": 0, "val": 0, "all": 0, "n": 0, "tok": 0}
        for combo in combos
    }

    for case in all_dev_cases():
        case_input = build_v2_case_input(case)
        print("=" * 100)
        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant} "
            f"expect_ioas={case_input.expected_ioas} "
            f"n_lines={case_input.expected_line_count}"
        )
        groups = split_groups(case_input)

        for layout, mode in combos:
            events = []
            rej = 0
            noise = 0
            tokens = 0
            raws: List[str] = []
            if mode == "M1":
                prompt = build_prompt(
                    layout,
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
                        layout, case_input.attack_type, group, 1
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
            combo = (layout, mode)
            stats[combo]["n"] += 1
            stats[combo]["ioa"] += int(ioa_ok)
            stats[combo]["fmt"] += int(fmt_ok)
            stats[combo]["val"] += int(val_ok)
            stats[combo]["all"] += int(ioa_ok and fmt_ok and val_ok)
            stats[combo]["tok"] += tokens
            flag = "" if (ioa_ok and fmt_ok and val_ok) else "  <<<"
            print(
                f"  {layout}/{mode} tok={tokens:3d} ioa={ioa_ok!s:<5} "
                f"fmt={fmt_ok!s:<5} val={val_ok!s:<5} "
                f"ev={len(events)} rej={rej} noise={noise}{flag}"
            )
            if args.show and not (ioa_ok and fmt_ok and val_ok):
                print(f"      RAW: {raws!r}")

    print("\n" + "=" * 100)
    print("布局消融汇总:")
    rows = []
    for combo, s in stats.items():
        n = max(s["n"], 1)
        rows.append((s["all"] / n, "/".join(combo), s, n))
    rows.sort(reverse=True)
    for allr, label, s, n in rows:
        print(
            f"  {label:8s} all={s['all']:2d}/{s['n']} ({allr:5.0%})  "
            f"ioa={s['ioa']:2d} fmt={s['fmt']:2d} val={s['val']:2d}  "
            f"avg_tok={s['tok']/n:.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
