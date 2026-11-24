"""**重新执行留出集的协议验证层**（不重跑模型推理）。

.. important::
   用途：协议验证模块（:mod:`iec104_generation.holdout_protocol_verify`）
   在本轮开发中修正了一处**帧类型判定缺陷**（把 I 帧 ``N(S)=1``
   误判为保留帧类型），导致 layer1 出现 613 条假失败。

   本脚本**只重跑协议验证层**，并把结果**回填**到已有的
   ``case_records.json`` 与 ``summary.json`` ——
   **不重新调用模型**，因此模型输出与推理指标**保持逐字节不变**。

用法::

   python run_holdout_reverify_protocol.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

from iec104_generation.holdout_protocol_verify import verify_case_pcap

OUTDIR = ROOT / "output" / "iec104_integration" / "semantic_holdout_v1"


def main() -> int:
    """重跑协议验证层并回填。"""
    records_path = OUTDIR / "case_records.json"
    summary_path = OUTDIR / "summary.json"
    if not records_path.exists():
        print(f"找不到 {records_path}，请先运行 run_semantic_holdout.py")
        return 2

    with records_path.open("r", encoding="utf-8") as fin:
        records: List[Dict[str, Any]] = json.load(fin)

    reverified = 0
    for record in records:
        pcap_path = record.get("pcap_path")
        if not pcap_path:
            continue
        record["protocol_verification_layers"] = verify_case_pcap(
            Path(pcap_path)
        )
        reverified += 1

    print(f"已重新验证 {reverified} 条 PCAP")

    with records_path.open("w", encoding="utf-8") as fin:
        json.dump(records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    # ---- 重算 layer 汇总 ----
    import run_semantic_holdout as runner

    with summary_path.open("r", encoding="utf-8") as fin:
        summary = json.load(fin)
    summary["system_layer"]["protocol_layers"] = runner._protocol_layer_summary(
        records
    )
    summary["reverification_note"] = {
        "note": (
            "协议验证层在修正帧类型判定缺陷后**重跑并回填**；"
            "模型推理结果未重新生成，保持逐字节不变。"
        ),
        "reverified_pcap_count": reverified,
        "fixed_defect": (
            "APCI 帧类型判定未先检查 bit0 —— 与 Wireshark dissector "
            "(packet-iec104.c v4.2.0) 不一致，"
            "导致 I 帧 (N(S)=1) 被误判为保留帧类型。"
        ),
    }
    with summary_path.open("w", encoding="utf-8") as fin:
        json.dump(summary, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    print(json.dumps(
        summary["system_layer"]["protocol_layers"],
        ensure_ascii=False, indent=2,
    ))
    print(f"\n已回填: {records_path}\n已回填: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
