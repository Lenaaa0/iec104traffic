#!/usr/bin/env python
# coding=utf-8
"""用**修正后的** APCI 提取逻辑重打分已有的评估产物。

用途
====
初版 :func:`iec104_native.apdu_assembler.extract_model_apci` 只认
``raw: <hex>`` 字段。实测（ckpt-8000，200 样本）模型**经常省略
``raw:``**，只输出 ``iec104.apci: 0x68 0x0e`` —— 导致这些**其实学对了**
的样本被误判为失败。

本脚本读取已有的 ``eval_v3_ckpt*.json``，用新的提取逻辑重跑判定，
**不重新做模型推理**（纯 CPU，秒级完成）。

用法::

    python3 iec104_native/scripts/rescore_apci.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402
from iec104_generation.constants import ApduType  # noqa: E402
from iec104_native.apdu_assembler import (  # noqa: E402
    assemble_apdu,
    extract_model_apci,
    infer_frame_type,
)
from iec104_native.corpus_builder_v3 import generate_random_asdu  # noqa: E402


def rescore(path: Path, seed: int = 20261111) -> Dict[str, Any]:
    """重算一份评估报告的指标。"""
    report = json.loads(path.read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = report["samples"]

    stats = {
        "n": 0,
        "apci_extracted": 0,
        "first_byte_68": 0,
        "model_length_valid": 0,
        "assembled_ok": 0,
        "apci_valid": 0,
        "apdu_parseable": 0,
        "length_match_model": 0,
        "extracted_from_raw": 0,
        "extracted_from_apci_field": 0,
    }
    asdu_rng = random.Random(seed)

    for s in samples:
        stats["n"] += 1
        model_apci = extract_model_apci(s["prediction"])
        if model_apci:
            stats["apci_extracted"] += 1
            if re.search(r"raw\s*:\s*(0x)?[0-9a-fA-F]+", s["prediction"]):
                stats["extracted_from_raw"] += 1
            else:
                stats["extracted_from_apci_field"] += 1

        if not model_apci or model_apci[0] != 0x68:
            continue

        stats["first_byte_68"] += 1
        if len(model_apci) > 1 and 4 <= model_apci[1] <= 253:
            stats["model_length_valid"] += 1

        # 帧类型决定要不要带 ASDU。
        # 模型经常省略 frame_type 字段 → 用长度字段反推。
        frame_type = infer_frame_type(model_apci)
        is_i = frame_type == ApduType.I

        try:
            asdu = generate_random_asdu(asdu_rng) if is_i else None
            asdu_bytes = asdu.asdu_bytes if asdu else b""
            assembled = assemble_apdu(model_apci, asdu_bytes)
            stats["assembled_ok"] += 1
            if assembled.declared_length == assembled.model_length_field:
                stats["length_match_model"] += 1

            apdu_bytes = assembled.apdu_bytes
            if apdu_bytes[0] == 0x68 and 4 <= apdu_bytes[1] <= 253:
                stats["apci_valid"] += 1
            try:
                parse_apdu(apdu_bytes)
                stats["apdu_parseable"] += 1
            except Exception:
                pass
        except Exception:
            pass

    n = max(stats["n"], 1)
    return {
        "n_samples": float(stats["n"]),
        "apci_extracted_rate": round(stats["apci_extracted"] / n, 4),
        "first_byte_68_rate": round(stats["first_byte_68"] / n, 4),
        "model_length_valid_rate": round(stats["model_length_valid"] / n, 4),
        "assembled_ok_rate": round(stats["assembled_ok"] / n, 4),
        "apci_valid_rate": round(stats["apci_valid"] / n, 4),
        "apdu_parseable_rate": round(stats["apdu_parseable"] / n, 4),
        "model_length_match_rate": round(stats["length_match_model"] / n, 4),
        "_extracted_from_raw": stats["extracted_from_raw"],
        "_extracted_from_apci_field": stats["extracted_from_apci_field"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="重打分已有的 APCI 评估产物")
    parser.add_argument(
        "--glob",
        type=str,
        default="eval_v3_ckpt*.json",
        help="待重打分的报告文件名（相对 iec104_native/output/）",
    )
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument(
        "--write", action="store_true", help="写回原文件（覆盖 summary）"
    )
    args = parser.parse_args()

    out_dir = ROOT / "iec104_native" / "output"
    paths = sorted(out_dir.glob(args.glob))
    if not paths:
        print(f"未找到匹配文件: {out_dir / args.glob}")
        return 1

    print(f"{'checkpoint':<14} {'apci_valid':>11} {'parseable':>10} "
          f"{'first_68':>9} {'len_valid':>10} {'from_raw':>9} {'from_apci':>10}  验收")
    print("-" * 96)
    results: Dict[str, Any] = {}
    for path in paths:
        summary = rescore(path, seed=args.seed)
        results[path.name] = summary
        passed = summary["apci_valid_rate"] >= 0.95
        print(
            f"{path.stem:<14} {summary['apci_valid_rate']:>11} "
            f"{summary['apdu_parseable_rate']:>10} {summary['first_byte_68_rate']:>9} "
            f"{summary['model_length_valid_rate']:>10} "
            f"{summary['_extracted_from_raw']:>9} {summary['_extracted_from_apci_field']:>10}  "
            f"{'✅' if passed else '❌'}"
        )
        if args.write:
            report = json.loads(path.read_text(encoding="utf-8"))
            report["summary"] = {k: v for k, v in summary.items()
                                 if not k.startswith("_")}
            report["acceptance"]["passed"] = passed
            report["rescored_with"] = "fixed extract_model_apci"
            path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    out = out_dir / "rescore_apci_summary.json"
    out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n汇总已写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
