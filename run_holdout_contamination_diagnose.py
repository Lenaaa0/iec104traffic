"""诊断探针 IV：**跨调用状态污染**的决定性检验。

.. important::
   探针 III 出现一条**关键线索**：

   .. code-block:: text

      ioa_50000  -> IOA=50000  (正确)
      ioa_50001  -> IOA=50001  (正确)
      ioa_50002  -> IOA=50001  <-- 输出了**上一个** Prompt 的 IOA！
      ioa_50003  -> IOA=50003  (正确)

   ``50002`` 这个数字在它自己的 Prompt 里出现过，
   模型却输出了**上一次调用的** ``50001`` ——
   这是 **KV cache / 状态跨调用残留**的典型症状。

   如果属实，那么「模型照抄示例」就**不是模型能力边界**，
   而是**工程缺陷**（生成状态未正确复位），
   必须先修复，再谈模型能力结论。

检验方法（**决定性**）：

* **T1 —— 孤立复现**：在**全新进程**里只跑一次 ``ioa=50002``，
  看输出是否正确。若正确 ⇒ 差异来自上下文，污染成立。
* **T2 —— 顺序敏感**：同一进程内依次跑
  ``50001 -> 50002 -> 50001``，看第 3 次是否等于第 1 次。
* **T3 —— 交错复现**：``50002`` 单独跑 vs 在 ``50001`` 之后跑，
  对比两次输出。
* **T4 —— cache 形状检查**：打印每次 generate 前后
  ``past_key_values`` 的形状与来源。
"""

from __future__ import annotations

import json
import subprocess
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


def _make_prompt(ioa: int, value: float) -> str:
    """构造 Prompt。"""
    return build_event_plan_v2_prompt_v21(
        "normal",
        [f"数据点1: IOA={ioa}|VALUE={value}"],
        expected_line_count=1,
        variant="single_point",
    )


def _run(backend: ChatGLM2Backend, prompt: str, max_new_tokens: int = 200):
    """跑一次推理，同时记录 cache 形状。"""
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
    return {
        "raw": model.process_response(decoded),
        "generated_tokens": int(outputs.shape[1]) - prompt_tokens,
        "latency": round(latency, 4),
    }


def main() -> int:
    """运行决定性检验。"""
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    # ---------- T1：孤立复现（全新进程）----------
    if mode in ("all", "t1"):
        print("=== T1 孤立复现（全新进程，只跑 50002）===")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "run_holdout_stopcriteria_diagnose.py")],
            capture_output=True, text=True,
            env={**__import__("os").environ,
                 "HOLDOUT_T1": "1"},
        )
        print(proc.stdout[-3000:])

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

    results: Dict[str, Any] = {}

    # ---------- T2：顺序敏感 ----------
    print("\n=== T2 顺序敏感：50001 -> 50002 -> 50001 ===")
    seq: List[Dict[str, Any]] = []
    for ioa in (50001, 50002, 50001):
        out = _run(backend, _make_prompt(ioa, 230.5))
        seq.append({"ioa": ioa, **out})
        print(f"  ioa={ioa} -> {out['raw']!r}")
    results["t2_sequence"] = seq
    results["t2_repeat_identical"] = seq[0]["raw"] == seq[2]["raw"]

    # ---------- T3：交错复现 ----------
    print("\n=== T3 交错：40000 先跑，再跑 50002 ===")
    a = _run(backend, _make_prompt(40000, 230.5))
    b = _run(backend, _make_prompt(50002, 230.5))
    print(f"  ioa=40000 -> {a['raw']!r}")
    print(f"  ioa=50002 -> {b['raw']!r}")
    results["t3_after_40000"] = {"40000": a, "50002": b}

    # ---------- T4：cache 形状检查 ----------
    print("\n=== T4 cache 检查 ===")
    model = backend._model
    tokenizer = backend._tokenizer
    inputs = model.build_inputs(tokenizer, _make_prompt(50002, 230.5), history=[])
    print(f"  build_inputs keys: {list(inputs.keys())}")
    for key, value in inputs.items():
        if hasattr(value, "shape"):
            print(f"    {key}: shape={tuple(value.shape)} dtype={value.dtype}")
        else:
            print(f"    {key}: {type(value).__name__} = {value}")
    prompt_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        out = model(
            **inputs, use_cache=True, return_dict=True
        )
    pkv = out.past_key_values
    print(f"  past_key_values type: {type(pkv).__name__}")
    if isinstance(pkv, (tuple, list)):
        print(f"    layers={len(pkv)} layer0 shapes="
              f"{[tuple(t.shape) for t in pkv[0]]}")
    else:
        print(f"    repr={pkv}")
    results["t4_cache"] = {
        "input_shapes": {
            k: (list(v.shape) if hasattr(v, "shape") else str(v))
            for k, v in inputs.items()
        },
        "pkv_type": type(pkv).__name__,
        "pkv_len": (len(pkv) if isinstance(pkv, (tuple, list)) else None),
    }

    out_path = ROOT / "output" / "iec104_integration" / "_probe_contamination.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
