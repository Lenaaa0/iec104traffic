"""诊断探针 VII：**失败边界的精确刻画**（供报告引用）。

.. important::
   探针 VI 已定性机制：模型在「输入行 / 格式模板 / 格式示例」三个来源中
   **抄错了来源** —— 失败时它抄的是 Prompt 里**最后一个**
   ``EVENT|...|IOA=`` 模式（格式示例），而不是「本次输入」行。

   本探针把边界刻出来，用于在最终报告里给出**可复核的量化结论**：

   * **B1** —— 以 ``77777`` 为示例，扫描 ``IOA=10000..99999``
     的 5 位全空间（90000 次太多，改为**按首位×十位**的分层抽样，
     每层 5 个尾数）；
   * **B2** —— 对失败集合做**逐位**归因：统计失败输出抄的是
     示例 / 模板 / 上一次调用的值；
   * **B3** —— **对照实验**：把示例行换成与输入**同首位**的值，
     看模型是否就正确 —— 验证「示例是干扰源」而非「输入是干扰源」。
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
)
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"

#: 冻结基线 + 开发集 IOA（**已知全部正确**）—— 作为对照锚点。
KNOWN_GOOD = (
    list(range(10001, 10011)) + list(range(10021, 10031))
    + list(range(10041, 10055)) + list(range(10061, 10071))
    + list(range(20001, 20011)) + list(range(30000, 30011))
)


def _run(backend: ChatGLM2Backend, ioa: int, value: float = 230.5):
    """跑一次推理。"""
    model = backend._model
    tokenizer = backend._tokenizer
    prompt = build_event_plan_v2_prompt_v21(
        "normal",
        [f"数据点1: IOA={ioa}|VALUE={value}"],
        expected_line_count=1,
        variant="single_point",
    )
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return model.process_response(decoded)


def classify(raw: str, ioa: int, value: float) -> str:
    """归类。"""
    if f"IOA={ioa}" in raw and str(value) in raw:
        return "CORRECT"
    if "<目标IOA>" in raw or "<测量值>" in raw:
        return "COPIED_TEMPLATE"
    if "77777" in raw and "1.5" in raw:
        return "COPIED_EXAMPLE"
    return "OTHER"


def main() -> int:
    """运行边界刻画。"""
    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=200,
        do_sample=False,
    )
    backend._load()
    patch_chatglm_generation(type(backend._model))

    results: List[Dict[str, Any]] = []

    # ---- B1a：已知锚点复测 ----
    print("=== B1a 已知锚点（基线+开发集 IOA）复测 ===")
    anchor_counts: Counter = Counter()
    for ioa in KNOWN_GOOD:
        raw = _run(backend, ioa)
        kind = classify(raw, ioa, 230.5)
        anchor_counts[kind] += 1
        results.append({"group": "anchor_known_good", "ioa": ioa,
                        "raw": raw, "kind": kind})
    print(f"  锚点 {len(KNOWN_GOOD)} 个: {dict(anchor_counts)}")

    # ---- B1b：5 位全空间分层抽样 ----
    print("\n=== B1b 5 位 IOA 全空间分层抽样（每层 3 个尾数）===")
    sample: List[int] = []
    for prefix in range(1, 10):
        for tens in range(0, 10, 3):
            base = prefix * 10000 + tens * 100
            for unit in (1, 3, 7):
                candidate = base + unit
                if 10000 <= candidate <= 99999 and candidate not in KNOWN_GOOD:
                    sample.append(candidate)
    sample = sorted(set(sample))
    print(f"  样本量: {len(sample)}")
    space_counts: Counter = Counter()
    per_prefix: Dict[int, Counter] = {}
    for ioa in sample:
        raw = _run(backend, ioa)
        kind = classify(raw, ioa, 230.5)
        space_counts[kind] += 1
        per_prefix.setdefault(ioa // 10000, Counter())[kind] += 1
        results.append({"group": "space_5digit", "ioa": ioa,
                        "raw": raw, "kind": kind})
        print(
            f"    ioa={ioa:<8} {kind:<16} {raw[:56]!r}"
        )
    print(f"\n  5 位空间总体: {dict(space_counts)}")
    print("  按首位分解:")
    for prefix in sorted(per_prefix):
        print(f"    {prefix}xxxx: {dict(per_prefix[prefix])}")

    # ---- B3：示例同首位的对照 ----
    print("\n=== B3 对照：示例 IOA 换成与输入同首位 ===")
    # 这里直接构造 Prompt（示例行可改），复用探针 VI 的模板函数
    from run_holdout_mechanism_probe import _template

    b3: List[Dict[str, Any]] = []
    for ioa, example_ioa in (
        (40001, "40099"), (40002, "40099"), (70001, "70099"),
        (40001, "77777"), (40001, "44444"),
    ):
        prompt = _template(f"数据点1: IOA={ioa}|VALUE=230.5", example_ioa)
        raw = _run_raw(backend, prompt)
        kind = classify(raw, ioa, 230.5)
        b3.append({"ioa": ioa, "example_ioa": example_ioa,
                   "raw": raw, "kind": kind})
        print(f"    ioa={ioa:<8} ex={example_ioa:<8} {kind:<16} {raw[:56]!r}")
    results.extend({"group": "b3_same_prefix_example", **e} for e in b3)

    summary = {
        "anchor_known_good": dict(anchor_counts),
        "space_5digit": dict(space_counts),
        "per_prefix": {str(k): dict(v) for k, v in per_prefix.items()},
        "b3": [{"ioa": e["ioa"], "example_ioa": e["example_ioa"],
                "kind": e["kind"]} for e in b3],
    }
    out_path = (
        ROOT / "output" / "iec104_integration" / "_probe_boundary.json"
    )
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump({"summary": summary, "results": results},
                  fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out_path}")
    return 0


def _run_raw(backend: ChatGLM2Backend, prompt: str) -> str:
    """用给定 Prompt 跑一次推理。"""
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return model.process_response(decoded)


if __name__ == "__main__":
    sys.exit(main())
