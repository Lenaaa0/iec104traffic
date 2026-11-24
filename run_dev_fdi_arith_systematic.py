"""DSL V2 —— **FDI 变换策略：基座模型算术能力系统性评估**。

目的
----

``run_dev_fdi_arith_probe.py`` 的单例探针已经显示：
**纯算术 Prompt**（无任何 DSL 上下文）下，ChatGLM2-6B 基座模型
把 ``30 × 3.5`` 算成了 ``10.5``。

本脚本把这个观察扩展成**系统性测量**，用于在执行报告中给出
可复核的根因结论：

* 纯算术准确率（10 道题，覆盖 × / + / ÷ / 取负×）；
* **位数敏感性**（30 与 3 是否被混淆）；
* **系数小数位敏感性**（3.5 是否被舍入成 3）；
* 与「DSL 上下文」准确率的差值。

**结论口径**：
如果纯算术准确率本身就很低 ⇒ FDI 变换策略的瓶颈是
**基座模型的算术能力**，而不是 DSL 或 Prompt 格式。
这一点必须如实写入报告，**不得**通过放宽容差或改 Ground Truth 制造成功。

运行：

.. code-block:: bash

   python run_dev_fdi_arith_systematic.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch

from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"

#: 10 道算术题：(题面, 原值, 系数, 期望值, 题型)
#:
#: 前 4 题来自**冻结基线的 5 个 transform_policy 案例**（IOA 不参与计算）；
#: 后 6 题是**独立的敏感性探针**（不来自任何基线或开发集）。
ARITH_ITEMS: List[Tuple[str, float, float, float, str]] = [
    ("120 乘以 2.5", 120.0, 2.5, 300.0, "mul_decimal"),
    ("45.6 加上 1000.0", 45.6, 1000.0, 1045.6, "add"),
    ("0.85 取相反数再乘以 10", 0.85, 10.0, -8.5, "neg_mul"),
    ("230.5 除以 2 再加上 500", 230.5, 2.0, 615.25, "div_add"),
    ("30 乘以 3.5", 30.0, 3.5, 105.0, "mul_decimal"),
    ("3 乘以 3.5", 3.0, 3.5, 10.5, "digit_sensitivity"),
    ("30 乘以 3", 30.0, 3.0, 90.0, "digit_sensitivity"),
    ("66.4 乘以 15.05", 66.4, 15.05, 999.32, "mul_decimal"),
    ("2 加上 2", 2.0, 2.0, 4.0, "trivial"),
    ("100 乘以 0.5", 100.0, 0.5, 50.0, "trivial"),
]


def _extract_number(text: str) -> float:
    """从文本里提取第一个数字。"""
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not match:
        raise ValueError(f"输出里没有数字: {text!r}")
    return float(match.group(0))


def _build_prompt(question: str, style: str) -> str:
    """按风格构造算术 Prompt。"""
    if style == "plain":
        return f"计算题。只输出最终数字，不要解释。\n\n{question} 等于多少？\n"
    if style == "equation":
        return (
            "计算题。只输出最终数字，不要解释。\n\n"
            f"算式: {question}\n"
            "结果: \n"
        )
    if style == "stepwise":
        return (
            "计算题。请先写出计算过程，再在最后一行输出「结果=数字」。\n\n"
            f"{question} 等于多少？\n"
        )
    raise ValueError(f"未知风格: {style}")


def _generate(
    backend: ChatGLM2Backend, prompt: str, max_new_tokens: int
) -> Dict[str, Any]:
    """跑一次生成。"""
    model = backend._model
    tokenizer = backend._tokenizer
    assert model is not None and tokenizer is not None
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    params: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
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
    """跑系统性算术评估。"""
    parser = argparse.ArgumentParser(description="FDI 变换策略算术能力系统评估")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--out", default="output/iec104_integration/dev_fdi_arith_systematic.json"
    )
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

    styles = ["plain", "equation", "stepwise"]
    records: List[Dict[str, Any]] = []
    style_stats: Dict[str, Dict[str, int]] = {
        s: {"ok": 0, "n": 0} for s in styles
    }

    for question, original, factor, expected, kind in ARITH_ITEMS:
        print("=" * 96)
        print(f"[{kind}] {question}  => 期望 {expected}")
        for style in styles:
            prompt = _build_prompt(question, style)
            out = _generate(backend, prompt, args.max_new_tokens)
            raw = out["raw"]
            try:
                got = _extract_number(raw)
                ok = abs(got - expected) <= max(1e-4, abs(expected) * 1e-6)
            except ValueError:
                got = None
                ok = False
            style_stats[style]["n"] += 1
            style_stats[style]["ok"] += int(ok)
            records.append(
                {
                    "question": question,
                    "kind": kind,
                    "original": original,
                    "factor": factor,
                    "expected": expected,
                    "style": style,
                    "got": got,
                    "ok": ok,
                    "raw": raw,
                    "generated_tokens": out["tokens"],
                }
            )
            print(
                f"  {style:9s} got={got!s:<12} exp={expected:<12} "
                f"{'OK' if ok else 'FAIL'}  raw={raw!r}"
            )

    print("\n" + "=" * 96)
    summary: Dict[str, Any] = {}
    for style in styles:
        s = style_stats[style]
        rate = s["ok"] / s["n"] if s["n"] else 0.0
        summary[style] = {"correct": s["ok"], "total": s["n"], "accuracy": rate}
        print(f"  {style:9s} {s['ok']}/{s['n']} ({rate:.1%})")

    # 按题型聚合（只看 plain 风格）
    by_kind: Dict[str, Dict[str, int]] = {}
    for record in records:
        if record["style"] != "plain":
            continue
        kind = record["kind"]
        by_kind.setdefault(kind, {"ok": 0, "n": 0})
        by_kind[kind]["n"] += 1
        by_kind[kind]["ok"] += int(record["ok"])
    print("\n  按题型（plain 风格）:")
    for kind, s in by_kind.items():
        print(f"    {kind:20s} {s['ok']}/{s['n']}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(
            {
                "experiment": "dev_fdi_arithmetic_capability",
                "model": "ChatGLM2-6B (base, no PEFT)",
                "do_sample": False,
                "max_new_tokens": args.max_new_tokens,
                "summary_by_style": summary,
                "summary_by_kind_plain": by_kind,
                "records": records,
            },
            fin,
            ensure_ascii=False,
            indent=2,
        )
        fin.write("\n")
    print(f"\n结果: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
