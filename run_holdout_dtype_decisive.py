"""诊断探针 V：**决定性实验** —— fp16 数值精度 vs 真实能力边界。

.. important::
   探针 I~IV 已排除的解释：

   ==========================  ==========================================
   假设                          排除依据
   ==========================  ==========================================
   停止准则提前截断              有/无停止准则输出**逐字节相同**
   贪心解码不确定                同 Prompt 连续 3 次输出**逐字节相同**
   跨调用状态污染                **全新进程**孤立复现同样错误
   分词差异                      ``10001`` 与 ``40000`` 均为 6 个 token
   Prompt 构造差异               两版 Prompt **逐行相同**（仅输入行不同）
   ==========================  ==========================================

   剩下的两个候选解释：

   * **H-A —— fp16 数值精度**：fp16 的尾数只有 10 位，
     注意力 logits / softmax 在长上下文里可能出现微小失配，
     导致「抄哪个数字」的决策翻转；
   * **H-B —— 真实能力边界**：base ChatGLM2-6B 本来就
     无法稳定地从上下文里搬运 5 位数字，只是在基线 IOA 段
     （``10xxx`` / ``20xxx``）上碰巧表现好。

   本探针用两组实验区分：

   1. **IOA 前缀扫描**（fp16）—— 覆盖 ``1xxxx``~``9xxxx`` 全部首位、
      开发集 ``30xxx``、冻结基线全部 IOA 段、留出集全部 IOA 段；
   2. **fp16 vs fp32 对照** —— 对失败集合与成功集合各取样本，
      在两种精度下各跑一次。

   **若 fp32 能修正** ⇒ 属工程精度问题（fp16 选型不当）；
   **若 fp32 同样错** ⇒ 属模型真实能力边界。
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
    start = time.perf_counter()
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
    latency = time.perf_counter() - start
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    raw = model.process_response(decoded)
    if f"IOA={ioa}" in raw:
        kind = "CORRECT"
    elif "77777" in raw and "1.5" in raw:
        kind = "COPIED_EXAMPLE"
    elif "<目标IOA>" in raw or "<测量值>" in raw:
        kind = "PLACEHOLDER"
    else:
        kind = "OTHER"
    return {"ioa": ioa, "raw": raw, "kind": kind,
            "latency": round(latency, 4)}


def _sweep(backend: ChatGLM2Backend, ioas: List[int], group: str,
           out: List[Dict[str, Any]]) -> Dict[str, int]:
    """跑一组 IOA，返回分类计数。"""
    counts: Dict[str, int] = {}
    for ioa in ioas:
        entry = _run(backend, ioa)
        entry["group"] = group
        out.append(entry)
        counts[entry["kind"]] = counts.get(entry["kind"], 0) + 1
        print(
            f"  {group:<22} ioa={ioa:<8} {entry['kind']:<15} "
            f"raw={entry['raw'][:58]!r}"
        )
    return counts


def main() -> int:
    """运行决定性实验。"""
    dtype = sys.argv[1] if len(sys.argv) > 1 else "float16"
    phase = sys.argv[2] if len(sys.argv) > 2 else "sweep"

    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype=dtype,
        pre_seq_len=0,
        max_new_tokens=200,
        do_sample=False,
    )
    backend._load()
    patch_chatglm_generation(type(backend._model))
    print(f"### dtype={dtype} phase={phase} ###")

    results: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, int]] = {}

    if phase == "sweep":
        # ---- 1. 首位全覆盖 ----
        for digit in range(1, 10):
            ioas = [digit * 10000 + k for k in (0, 1, 2, 3, 5)]
            summary[f"prefix_{digit}xxxx"] = _sweep(
                backend, ioas, f"prefix_{digit}xxxx", results
            )

        # ---- 2. 冻结基线的全部 IOA 段 ----
        summary["baseline_normal_10001_10010"] = _sweep(
            backend, list(range(10001, 10011)), "baseline_normal", results
        )
        summary["baseline_fdi_10021_10030"] = _sweep(
            backend, list(range(10021, 10031)), "baseline_fdi", results
        )
        summary["baseline_replay_10041_10054"] = _sweep(
            backend, list(range(10041, 10055)), "baseline_replay", results
        )
        summary["baseline_flood_10061_10070"] = _sweep(
            backend, list(range(10061, 10071)), "baseline_flood", results
        )
        summary["baseline_unauth_20001_20010"] = _sweep(
            backend, list(range(20001, 20011)), "baseline_unauth", results
        )

        # ---- 3. 开发集 IOA 段 ----
        summary["dev_30000_30010"] = _sweep(
            backend, list(range(30000, 30011)), "dev_30xxx", results
        )

        # ---- 4. 留出集 IOA 段 ----
        summary["holdout_normal_40000_40010"] = _sweep(
            backend, list(range(40000, 40011)), "holdout_40xxx", results
        )
        summary["holdout_replay_42000_42005"] = _sweep(
            backend, list(range(42000, 42006)), "holdout_42xxx", results
        )
        summary["holdout_flood_43000_43005"] = _sweep(
            backend, list(range(43000, 43006)), "holdout_43xxx", results
        )
        summary["holdout_unauth_50000_50010"] = _sweep(
            backend, list(range(50000, 50011)), "holdout_50xxx", results
        )
        summary["holdout_longid_470000_470010"] = _sweep(
            backend, list(range(470000, 470011)), "holdout_47xxxx", results
        )
    else:
        # ---- fp16 / fp32 对照集 ----
        probe_set = (
            [10001, 10005, 20001, 30000, 30005, 50000, 50005,
             80000, 90000, 100000, 999999, 470001]
            + [40000, 40001, 40002, 40003, 40005,
               42000, 42001, 43000, 43001,
               470000, 470002, 470003, 470005,
               70000, 77777, 77778, 50002]
        )
        summary["contrast"] = _sweep(
            backend, probe_set, "contrast", results
        )

    print("\n=== 汇总 ===")
    for group, counts in summary.items():
        total = sum(counts.values())
        ok = counts.get("CORRECT", 0)
        print(
            f"  {group:<28} CORRECT {ok}/{total}  {counts}"
        )

    out_path = (
        ROOT / "output" / "iec104_integration"
        / f"_probe_dtype_{dtype}_{phase}.json"
    )
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump({"dtype": dtype, "phase": phase, "summary": summary,
                   "results": results}, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"\n写入: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
