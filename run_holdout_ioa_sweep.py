"""诊断探针 III：**系统性刻画**「模型照抄示例」的触发条件。

.. important::
   探针 I / II 已排除：

   * **停止准则提前截断**（有/无停止准则输出完全一致）；
   * **贪心解码的不确定性**（3 次重复逐字节一致）。

   探针 III 的任务是把剩下的混淆变量**逐个拆开**：

   * **H1 —— IOA 数值本身**：某些 IOA 段是否系统性触发照抄？
   * **H2 —— 数值位数 / 前缀**：5 位 ``40000`` vs ``10001`` 有何差别？
   * **H3 —— VALUE 数值本身**：固定 IOA 换 VALUE 是否改变行为？
   * **H4 —— 与示例的相似度**：示例是 ``77777``；``40000``/``10001``
     哪个更接近示例？
   * **H5 —— 分词（tokenization）差异**：ChatGLM2 分词器对
     ``40000`` / ``10001`` 的切分是否不同？

   只有把 H1~H5 全部量化，才能判断这是
   **「模型真实能力边界」**还是**「我们数据集设计踩到了病态区间」**。
"""

from __future__ import annotations

import json
import sys
import time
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


def _run(backend: ChatGLM2Backend, prompt: str, max_new_tokens: int = 200):
    """跑一次推理。"""
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer, prompt_len=prompt_tokens, stop_on_complete_line=True
        )
    )
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            top_p=1.0,
            temperature=1.0,
            stopping_criteria=criteria,
        )
    latency = time.perf_counter() - start
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    return model.process_response(decoded), latency


def classify(raw: str, ioa: int, value: float) -> str:
    """把模型输出归类。"""
    if f"IOA={ioa}" in raw and str(value) in raw:
        return "CORRECT"
    if "77777" in raw and "1.5" in raw:
        return "COPIED_EXAMPLE"
    if "<目标IOA>" in raw or "<测量值>" in raw:
        return "PLACEHOLDER"
    return "OTHER"


def main() -> int:
    """运行系统性刻画。"""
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
    tokenizer = backend._tokenizer

    # ---- H5：分词差异 ----
    tokenization: List[Dict[str, Any]] = []
    for number in ("10001", "40000", "40001", "40010", "77777", "20001",
                   "42000", "43000", "50000", "470123"):
        ids = tokenizer.encode(number, add_special_tokens=False)
        tokenization.append(
            {
                "text": number,
                "ids": ids,
                "pieces": tokenizer.convert_ids_to_tokens(ids),
                "n_tokens": len(ids),
            }
        )
    print("=== H5 分词 ===")
    for entry in tokenization:
        print(f"  {entry['text']:<8} n={entry['n_tokens']} pieces={entry['pieces']}")

    results: List[Dict[str, Any]] = []

    def probe(tag: str, ioa: int, value: float, group: str) -> None:
        prompt = build_event_plan_v2_prompt_v21(
            "normal",
            [f"数据点1: IOA={ioa}|VALUE={value}"],
            expected_line_count=1,
            variant="single_point",
        )
        raw, latency = _run(backend, prompt)
        kind = classify(raw, ioa, value)
        results.append(
            {
                "group": group, "tag": tag, "ioa": ioa, "value": value,
                "raw": raw, "kind": kind, "latency": round(latency, 4),
            }
        )
        print(
            f"  {group:<14} {tag:<22} ioa={ioa:<8} value={value:<10} "
            f"{kind:<15} raw={raw[:60]!r}"
        )

    # ---- H1/H2：IOA 扫描（VALUE 固定）----
    print("\n=== H1/H2 IOA 扫描（VALUE=230.5 固定）===")
    ioa_scan = (
        list(range(10001, 10011))          # 冻结基线段
        + list(range(40000, 40021))        # 留出集段
        + list(range(42000, 42006))        # replay 段
        + list(range(43000, 43006))        # flood 段
        + list(range(50000, 50006))        # unauthorized 段
        + list(range(470000, 470006))      # 长编号段
        + [1, 9, 10, 99, 100, 999, 1000, 9999, 10000, 100000, 999999,
           70000, 77777, 77778, 80000, 90000]
    )
    for ioa in ioa_scan:
        probe(f"ioa_{ioa}", ioa, 230.5, "ioa_scan")

    # ---- H3：VALUE 扫描（IOA 固定）----
    print("\n=== H3 VALUE 扫描（IOA=40000 固定）===")
    value_scan = (
        230.5, 45.2, 0.82, 12.375, 331.4, -18.6, 405.125, 7.25, 110.25,
        398.75, 0.0, -0.42, 0.125, -0.001, 1.0, 1.5, 9999.0, 0.5, 100.0
    )
    for value in value_scan:
        probe(f"val_{value}", 40000, value, "value_scan_40000")

    print("\n=== H3 对照：VALUE 扫描（IOA=10001 固定）===")
    for value in value_scan:
        probe(f"val_{value}", 10001, value, "value_scan_10001")

    # ---- 汇总 ----
    print("\n=== 汇总 ===")
    summary: Dict[str, Dict[str, int]] = {}
    for entry in results:
        summary.setdefault(entry["group"], {}).setdefault(entry["kind"], 0)
        summary[entry["group"]][entry["kind"]] += 1
    for group, counts in summary.items():
        print(f"  {group:<22} {counts}")

    out = ROOT / "output" / "iec104_integration" / "_probe_ioa_sweep.json"
    with out.open("w", encoding="utf-8") as fin:
        json.dump(
            {"tokenization": tokenization, "results": results,
             "summary": summary},
            fin, ensure_ascii=False, indent=2,
        )
        fin.write("\n")
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
