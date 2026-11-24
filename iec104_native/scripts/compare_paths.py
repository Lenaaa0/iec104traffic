#!/usr/bin/env python
# coding=utf-8
"""原生生成 vs 结构化生成 —— 统一口径对照评估。

目的
----
用**完全相同的 IEC-104 解析器**评估两条路径的产物，避免「用不同尺子
量两件衣服」：

* **路径 A（既有 / 结构化）**：TrafficLLM → JSON 字段 → 确定性编码器 → 字节
  产物来自 ``output/iec104_integration/`` 或 ``output/trafficllm_native_gen/``
* **路径 B（本实验 / 原生）**：TrafficLLM → 直接吐线路字节
  产物来自 ``iec104_native/output/`` 的推理报告

本脚本只读取既有产物，**不修改**任何既有实验结果。

用法::

    python iec104_native/scripts/compare_paths.py \
        --native iec104_native/output/inference_report.json \
        --out iec104_native/output/path_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_native.metrics import (  # noqa: E402
    evaluate_native_predictions,
    extract_hex,
    extract_raw_field,
)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="原生 vs 结构化路径对照评估")
    parser.add_argument(
        "--native",
        type=str,
        default=None,
        help="原生路径的推理报告 JSON（含 records / samples）",
    )
    parser.add_argument(
        "--structured",
        type=str,
        default=None,
        help="结构化路径的产物目录（含 .hex / .pcap / .json）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="iec104_native/output/path_comparison.json",
    )
    return parser.parse_args()


def _load_native_records(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("records", "samples"):
            if key in data:
                return list(data[key])
    if isinstance(data, list):
        return list(data)
    return []


def _load_structured_records(path: Optional[str]) -> List[Dict[str, Any]]:
    """从结构化路径的产物目录中提取「模型原始输出」。

    支持两类文件：

    * ``*.hex`` —— 纯十六进制 payload 文件（既有原生探测产物）
    * ``*.json`` —— 含 ``raw_output`` / ``header_raw`` 的记录
    """
    if not path:
        return []
    root = Path(path)
    if not root.exists():
        return []

    out: List[Dict[str, Any]] = []
    for f in sorted(root.rglob("*.hex")):
        text = f.read_text(encoding="utf-8", errors="ignore").strip()
        out.append(
            {
                "instruction": f"(legacy) {f.name}",
                "prediction": text,
                "reference": "",
                "source": str(f),
            }
        )
    for f in sorted(root.rglob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        raw = data.get("raw_output")
        if not isinstance(raw, str):
            continue
        out.append(
            {
                "instruction": data.get("prompt", f"(legacy) {f.name}"),
                "prediction": raw,
                "reference": data.get("expected", ""),
                "source": str(f),
            }
        )
    return out


def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"n_samples": 0, "note": "无产物"}
    preds = [r.get("prediction", "") for r in records]
    refs = [r.get("reference", "") for r in records]

    # 无参考时，只报告结构性指标
    has_ref = any(bool(r) for r in refs)
    if has_ref:
        report = evaluate_native_predictions(preds, refs)
        summary = dict(report["summary"])
    else:
        from iec104_native.metrics import NativeGenerationMetrics

        m = NativeGenerationMetrics()
        for p in preds:
            m.update(p, "")
        summary = m.compute(preds, [""] * len(preds))
        summary["note"] = "无参考样本，仅报告结构层指标"

    summary["sources"] = sorted(
        {r.get("source", "native") for r in records}
    )[:10]
    return summary


def main() -> int:
    args = get_args()

    native_records = _load_native_records(args.native)
    structured_records = _load_structured_records(args.structured)

    comparison = {
        "metric_definitions": {
            "hex_extractable_rate": "能提取出合法十六进制串",
            "apci_present_rate": "含 0x68 APCI 起始标识",
            "apdu_parseable_rate": "可被既有解析器完整解析",
            "typeid_supported_rate": "ASDU TypeID 在已实现集合中",
            "byte_exact_rate": "raw 字节与参考逐字节相同",
            "raw_prefix_match_rate": "raw 最长公共前缀占比",
        },
        "note": (
            "两条路径使用同一套解析器与同一套指标；"
            "结构化路径若无参考样本则不报告 byte_exact。"
        ),
        "path_A_structured_existing": _summarize(structured_records),
        "path_B_native_new": _summarize(native_records),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== 路径对照 ===")
    for key in (
        "path_A_structured_existing",
        "path_B_native_new",
    ):
        print(f"\n[{key}]")
        for k, v in comparison[key].items():
            if k == "sources":
                continue
            print(f"  {k}: {v}")
    print(f"\n已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
