#!/usr/bin/env python
# coding=utf-8
"""IEC-104 v3 **模型贡献字节数占比**统计（P0-2，论文诚实性要求）。

回答一个问题
============

在 v3 架构产出的一个完整 APDU（乃至整个 PCAP 帧）里，
**到底有多少字节是由模型决定的**？

分层归属
--------

=========================  ==========  =====================  ==========
层                        谁生成      字节数                 归属
=========================  ==========  =====================  ==========
APCI 起始标识 (0x68)       **模型**    1 字节                模型
APCI 帧类型 (bit0-1)       **模型**    2 bit（占 1 字节）      模型
APCI U 功能码 (bit2-7)     **模型**    6 bit（占 1 字节）      模型
APCI TEST 位 (bit15)       **模型**    1 bit（占 1 字节）      模型
APCI 长度字段              规则回填    1 字节                 规则
APCI N(S) (bit1-15)        规则覆盖    2 字节                 规则
APCI N(R) (bit17-31)       规则覆盖    2 字节                 规则
ASDU 全部字段              规则随机    6..34 字节              规则
=========================  ==========  =====================  ==========

IP/TCP 头                  scapy       40 字节                规则

用法::

    python3 iec104_native/scripts/byte_attribution.py \
        --eval_report iec104_native/output/eval_v3_ckpt8000.json \
        --out iec104_native/output/byte_attribution.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.constants import (  # noqa: E402
    APDU_LENGTH_FIELD_COVERAGE,
    APCI_LEN,
    APCI_START,
    ApduType,
)
from iec104_native.apdu_assembler import (  # noqa: E402
    assemble_apdu,
    extract_model_apci,
    infer_frame_type,
)
from iec104_native.corpus_builder_v3 import generate_random_asdu  # noqa: E402


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IEC-104 v3 模型贡献字节数占比统计")
    parser.add_argument(
        "--eval_report",
        type=str,
        default=str(ROOT / "iec104_native" / "output" / "eval_v3_ckpt8000.json"),
        help="评估产物（提供模型生成的 APCI 头）",
    )
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "iec104_native" / "output" / "byte_attribution.json"),
    )
    return parser.parse_args()


def _model_controlled_bits(frame_type: ApduType, ctrl: int) -> int:
    """统计控制域里**由模型决定**的比特数。

    * I 帧：帧类型 2 bit（低 2 位）
    * S 帧：帧类型 2 bit（低 2 位）
    * U 帧：帧类型 2 bit + U 功能码 6 bit + TEST 位 1 bit
    """
    if frame_type == ApduType.U:
        return 2 + 6 + 1
    return 2


def main() -> int:
    args = get_args()
    import random

    report = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = report["samples"]

    asdu_rng = random.Random(args.seed)

    stats = Counter()
    per_frame: Dict[str, Dict[str, float]] = {
        "I": {"model_bytes": 0.0, "rule_bytes": 0.0, "frames": 0.0, "apdu_bytes": 0.0},
        "S": {"model_bytes": 0.0, "rule_bytes": 0.0, "frames": 0.0, "apdu_bytes": 0.0},
        "U": {"model_bytes": 0.0, "rule_bytes": 0.0, "frames": 0.0, "apdu_bytes": 0.0},
    }
    rows: List[Dict[str, Any]] = []

    for s in samples:
        stats["n"] += 1
        model_apci = extract_model_apci(s["prediction"])
        if not model_apci:
            stats["apci_missing"] += 1
            continue

        frame_type = infer_frame_type(model_apci)
        if frame_type is None:
            stats["frame_type_unknown"] += 1
            continue

        # ---- 规则层：ASDU ----
        asdu_bytes = b""
        if frame_type == ApduType.I:
            asdu_bytes = generate_random_asdu(asdu_rng).asdu_bytes

        try:
            assembled = assemble_apdu(model_apci, asdu_bytes)
        except Exception as exc:
            stats["assemble_failed"] += 1
            rows.append({"error": str(exc)[:150]})
            continue

        apdu = assembled.apdu_bytes
        ctrl = int.from_bytes(assembled.apci_bytes[2:6], "little")
        model_bits = _model_controlled_bits(frame_type, ctrl)

        # ---- 字节级归属 ----
        #
        # 模型决定的字节：
        #   * 起始标识 0x68（1 字节）
        #   * 控制域里由模型决定的比特所**占用**的字节
        #     （I/S 帧：低 2 位所在字节；U 帧：低 3 字节里的 bit2..7 + bit15）
        #
        # 规则决定的字节：
        #   * 长度字段（1 字节）
        #   * 控制域里 n_s/n_r 所在字节
        #   * ASDU 全部
        if frame_type == ApduType.U:
            # 控制域 4 字节：bit0-1 帧类型、bit2-7 功能码、bit15 TEST
            #            → 前 2 字节由模型决定，第 3 字节含 TEST 位
            model_ctrl_bytes = 3
        else:
            # I/S 帧：bit0-1 帧类型在第 1 字节；bit1-15 n_s 跨第 1-2 字节
            #        → 第 1 字节混合（帧类型 2 bit + n_s 低 7 bit）
            model_ctrl_bytes = 1

        model_bytes = 1 + model_ctrl_bytes  # 起始标识 + 模型决定的控制域字节
        apci_len = len(assembled.apci_bytes)
        asdu_len = len(assembled.asdu_bytes)
        rule_bytes = (apci_len - model_bytes) + asdu_len

        key = frame_type.name
        per_frame[key]["model_bytes"] += model_bytes
        per_frame[key]["rule_bytes"] += rule_bytes
        per_frame[key]["frames"] += 1
        per_frame[key]["apdu_bytes"] += len(apdu)

        stats["model_bytes"] += model_bytes
        stats["rule_bytes"] += rule_bytes
        stats["apdu_bytes"] += len(apdu)

        rows.append(
            {
                "frame_type": key,
                "apdu_hex": apdu.hex(),
                "model_bytes": model_bytes,
                "rule_bytes": rule_bytes,
                "apdu_bytes": len(apdu),
            }
        )

    n = max(stats["n"], 1)
    total_apdu = stats["apdu_bytes"] or 1
    total_model = stats["model_bytes"] or 1

    # ---- 汇总 ----
    frame_table = {}
    for key, v in per_frame.items():
        frames = v["frames"] or 1
        frame_table[key] = {
            "frames": int(v["frames"]),
            "avg_apdu_bytes": round(v["apdu_bytes"] / frames, 2),
            "avg_model_bytes": round(v["model_bytes"] / frames, 2),
            "avg_rule_bytes": round(v["rule_bytes"] / frames, 2),
            "model_ratio_in_apdu": round(v["model_bytes"] / (v["apdu_bytes"] or 1), 4),
        }

    # 含 IP/TCP 头的整帧视角（scapy 生成的 Ether/IP/TCP = 14+20+20 = 54 字节）
    IP_TCP_HDR = 54

    apdu_model_ratio = stats["model_bytes"] / total_apdu
    frame_model_ratio = stats["model_bytes"] / (total_apdu + n * IP_TCP_HDR)

    summary = {
        "n_samples": n,
        "apci_extracted": stats["n"] - stats["apci_missing"],
        "assembled": stats["apci_missing"] * 0 + (stats["n"] - stats["apci_missing"]
                                                - stats["frame_type_unknown"]
                                                - stats["assemble_failed"]),
        "total_model_bytes": stats["model_bytes"],
        "total_rule_bytes": stats["rule_bytes"],
        "total_apdu_bytes": stats["apdu_bytes"],
        "avg_apdu_bytes": round(stats["apdu_bytes"] / n, 2),
        "avg_model_bytes": round(stats["model_bytes"] / n, 2),
        "avg_rule_bytes": round(stats["rule_bytes"] / n, 2),
        "model_ratio_in_apdu": round(apdu_model_ratio, 4),
        "model_ratio_in_ethernet_frame": round(frame_model_ratio, 4),
        "ip_tcp_header_bytes": IP_TCP_HDR,
        "per_frame_type": frame_table,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "source_eval_report": args.eval_report,
                "attribution_model": {
                    "model_controlled": [
                        "APCI[0] 起始标识 0x68",
                        "控制域 bit0-1 帧类型",
                        "控制域 bit2-7 U 功能码（仅 U 帧）",
                        "控制域 bit15 TEST 位（仅 U 帧）",
                    ],
                    "rule_controlled": [
                        "APCI[1] 长度字段（= 4 + len(ASDU)）",
                        "控制域 bit1-15 N(S)",
                        "控制域 bit17-31 N(R)",
                        "ASDU 全部字段",
                        "IP/TCP 头（scapy）",
                    ],
                },
                "samples": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== IEC-104 v3 模型贡献字节数占比 ===")
    print(f"  样本数              : {summary['n_samples']}")
    print(f"  平均 APDU 字节      : {summary['avg_apdu_bytes']}")
    print(f"  平均模型贡献字节    : {summary['avg_model_bytes']}")
    print(f"  平均规则贡献字节    : {summary['avg_rule_bytes']}")
    print(f"  模型占比（APDU 内） : {summary['model_ratio_in_apdu']:.2%}")
    print(f"  模型占比（含 IP/TCP）: {summary['model_ratio_in_ethernet_frame']:.2%}")
    print("\n  分帧型明细：")
    for key in ("I", "S", "U"):
        t = frame_table[key]
        if not t["frames"]:
            continue
        print(
            f"    {key}: {t['frames']:4d} 帧 | 平均 APDU {t['avg_apdu_bytes']:5.2f} B "
            f"| 模型 {t['avg_model_bytes']:4.2f} B | 规则 {t['avg_rule_bytes']:5.2f} B "
            f"| 模型占比 {t['model_ratio_in_apdu']:.2%}"
        )
    print(f"\n报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
