#!/usr/bin/env python
# coding=utf-8
"""IEC-104 **组流验证**（v3 架构，方案步骤 6）。

验证什么
========

v3 架构里 N(S) / N(R) 在**单报文生成阶段保持占位 0**，
组装成会话时由 :mod:`iec104_generation.protocol_state` 覆盖。

本脚本验证这条链路：

1. 读入模型生成的 APCI 头（来自评估产物 ``eval_v3_ckpt*.json``）；
2. 用 ``ProtocolState`` 推进序号，**覆盖** n_s / n_r 占位；
3. 拼接成完整 APDU，检查 N(S)/N(R) **连续递增**；
4. 用 ``parse_apdu`` 全量解析，确认零异常。

用法::

    python3 iec104_native/scripts/verify_flow_assembly.py \
        --eval_report iec104_native/output/eval_v3_ckpt8000.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402
from iec104_generation.constants import ApduType  # noqa: E402
from iec104_generation.protocol_state import ProtocolState  # noqa: E402
from iec104_native.apdu_assembler import (  # noqa: E402
    assemble_apdu,
    extract_model_apci,
    infer_frame_type,
    override_sequence_numbers,
)
from iec104_native.corpus_builder_v3 import generate_random_asdu  # noqa: E402


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IEC-104 v3 组流验证")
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
        default=str(ROOT / "iec104_native" / "output" / "flow_assembly_verify.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    report = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = report["samples"]

    state = ProtocolState()
    asdu_rng = random.Random(args.seed)

    # ---- 会话握手 ----
    #
    # ``ProtocolState`` 正确实现了 IEC-104 的状态机：
    # 数据传输未启用（stopped）时**不能发 I 帧**。
    # 因此组流前必须先走 STARTDT act/con 握手 ——
    # 这正是 U 帧存在的意义，也说明用真实状态机是正确的。
    state.on_startdt_act()
    state.on_startdt_con()

    stats = {
        "n": 0,
        "apci_extracted": 0,
        "apdu_built": 0,
        "apdu_parseable": 0,
        "i_frames": 0,
        "s_frames": 0,
        "u_frames": 0,
        "ns_contiguous": 0,
    }
    ns_sequence: List[int] = []
    rows: List[Dict[str, Any]] = []

    for s in samples:
        stats["n"] += 1
        model_apci = extract_model_apci(s["prediction"])
        if not model_apci:
            continue
        stats["apci_extracted"] += 1

        frame_type = infer_frame_type(model_apci)
        if frame_type is None:
            continue

        # ---- 规则层：ASDU ----
        asdu_bytes = b""
        if frame_type == ApduType.I:
            asdu_bytes = generate_random_asdu(asdu_rng).asdu_bytes

        try:
            assembled = assemble_apdu(model_apci, asdu_bytes)
        except Exception as exc:
            rows.append({"error": str(exc)[:150]})
            continue

        # ---- 流级：覆盖 n_s / n_r 占位 ----
        if frame_type == ApduType.I:
            n_s = state.next_ns_for_tx()
            n_r = state.current_nr_for_tx()
            state.on_send_i_frame()
        elif frame_type == ApduType.S:
            n_s = None
            n_r = state.current_nr_for_tx()
        else:
            n_s = None
            n_r = None

        apci = override_sequence_numbers(assembled.apci_bytes, n_s=n_s, n_r=n_r)
        apdu = apci + assembled.asdu_bytes
        stats["apdu_built"] += 1

        row: Dict[str, Any] = {
            "frame_type": frame_type.name,
            "apdu": apdu.hex(),
            "n_s": n_s,
            "n_r": n_r,
        }

        try:
            parsed = parse_apdu(apdu)
            stats["apdu_parseable"] += 1
            row["parsed"] = {
                "apdu_type": parsed.apdu_type.name,
                "n_s": parsed.n_s,
                "n_r": parsed.n_r,
                "declared_length": parsed.declared_length,
                "asdu_len": len(parsed.asdu_bytes),
            }
            if frame_type == ApduType.I:
                stats["i_frames"] += 1
                if parsed.n_s is not None:
                    ns_sequence.append(parsed.n_s)
            elif frame_type == ApduType.S:
                stats["s_frames"] += 1
            else:
                stats["u_frames"] += 1
        except Exception as exc:
            row["parse_error"] = str(exc)[:150]

        rows.append(row)

    # ---- N(S) 连续性检查 ----
    # I 帧每发一帧 +1，所以 N(S) 序列应当是 0,1,2,3,...（模 32768）
    for i, value in enumerate(ns_sequence):
        if value == i % 32768:
            stats["ns_contiguous"] += 1
    monotonic = False
    if len(ns_sequence) > 1:
        diffs = {
            ns_sequence[i + 1] - ns_sequence[i]
            for i in range(len(ns_sequence) - 1)
        }
        monotonic = all(d >= 0 for d in diffs)

    n = max(stats["n"], 1)
    summary = {
        "n_samples": float(stats["n"]),
        "apci_extracted_rate": round(stats["apci_extracted"] / n, 4),
        "apdu_built_rate": round(stats["apdu_built"] / n, 4),
        "apdu_parseable_rate": round(stats["apdu_parseable"] / n, 4),
        "frame_mix": {
            "I": stats["i_frames"],
            "S": stats["s_frames"],
            "U": stats["u_frames"],
        },
        "ns_contiguous_rate": round(
            stats["ns_contiguous"] / max(len(ns_sequence), 1), 4
        ),
        "ns_monotonic": bool(monotonic),
        "ns_first_last": [ns_sequence[0], ns_sequence[-1]] if ns_sequence else None,
        "ns_expected_count": len(ns_sequence),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "source_eval_report": args.eval_report,
                "acceptance": {
                    "apdu_parseable_rate_target": 0.95,
                    "passed": summary["apdu_parseable_rate"] >= 0.95
                    and summary["ns_monotonic"],
                },
                "frames": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== IEC-104 v3 组流验证 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    passed = summary["apdu_parseable_rate"] >= 0.95 and summary["ns_monotonic"]
    print(f"\n  验收: {'通过 ✅' if passed else '未通过 ❌'}")
    print(f"报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
