#!/usr/bin/env python
# coding=utf-8
"""把 TrafficLLM 原项目生成的原始字节送进 IEC104 解析器，做**分层**归因。

回答的问题
----------
把原项目生成的包适配到 IEC104 时，「不正确」究竟是：

* **A. 字段不正确**（结构层）—— 字节流里根本找不到合法的 APCI 起始标识 /
  APDU 长度字段非法 / ASDU 头字段越界 / TypeID 不受支持 ⇒
  **粒度不匹配**，模型压根没在 IEC104 语义空间里生成；
* **B. 字段值不正确**（语义层）—— 结构完全合法（APCI/ASDU 头都对），
  只是 IOA / COT / 数值等**字段的值**不对 ⇒
  **粒度匹配**，模型在 IEC104 空间里但数值抄错 / 语义不懂；
* **C. 无法判定**（空 / 非十六进制 / 长度不足）。

判定层次（自上而下，命中即停）
----------------------------
L0 非十六进制 / 空           -> C
L1 无 0x68 起始标识          -> A (结构: 缺 APCI)
L2 APDU 长度字段非法         -> A (结构: 长度字段)
L3 ASDU 头字段越界           -> A (结构: ASDU 头)
L4 TypeID 不受支持           -> A (语义空间: TypeID)
L5 结构全合法               -> B (字段值层)

本模块**只做判定，不做任何修复**。
"""

from __future__ import annotations

import json
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from iec104_generation.constants import (  # noqa: E402
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    SUPPORTED_TYPE_IDS,
    APCI_START,
)
from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402
from iec104_generation.asdu_encoder import parse_asdu  # noqa: E402

HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


@dataclass
class LayerVerdict:
    """分层判定结果。"""

    #: A / B / C
    category: str
    #: 命中的判定层
    layer: str
    #: 人类可读原因
    reason: str
    #: 解析出的 APDU 帧数
    frames: int = 0
    #: 解析出的 ASDU 明细
    asdu_details: List[Dict[str, Any]] = field(default_factory=list)
    #: 失败时的帧序号
    frame_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "layer": self.layer,
            "reason": self.reason,
            "frames": self.frames,
            "frame_index": self.frame_index,
            "asdu_details": self.asdu_details,
        }


def _as_dict(asdu) -> Dict[str, Any]:
    """把 ParsedAsdu 转成可 JSON 化字典。"""
    return {
        "type_id": asdu.type_id,
        "type_name": SUPPORTED_TYPE_IDS.get(asdu.type_id, "UNSUPPORTED"),
        "sq": asdu.sq,
        "num_objects": asdu.num_objects,
        "cot": asdu.cot,
        "negated": asdu.negated,
        "test": asdu.test,
        "originator": asdu.originator,
        "ca": asdu.ca,
        "ioa": asdu.ioa,
        "elements": asdu.elements,
        "warnings": asdu.warnings,
    }


def classify_hex_payload(text: str) -> LayerVerdict:
    """对一段原始十六进制文本做分层判定。"""
    # ---- L0: 可否提取十六进制 ----
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if not cleaned:
        return LayerVerdict("C", "L0", "输出中没有可提取的十六进制字符")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    payload = bytes.fromhex(cleaned)

    # ---- L1: APCI 起始标识 ----
    if APCI_START not in payload:
        return LayerVerdict(
            "A", "L1",
            f"字节流中不存在 APCI 起始标识 0x{APCI_START:02X}"
            f"（共 {len(payload)} 字节）⇒ 模型未在 IEC104 协议空间内生成",
        )

    # ---- 逐帧解析 ----
    offset = 0
    frames = 0
    details: List[Dict[str, Any]] = []
    total = len(payload)

    while offset < total:
        frame_index = frames + 1
        try:
            apdu = parse_apdu(payload[offset:])
        except Exception as exc:  # noqa: BLE001
            return LayerVerdict(
                "A", "L2",
                f"第 {frame_index} 帧 APDU 解析失败: {exc}",
                frames=frames, frame_index=frame_index, asdu_details=details,
            )

        # L2: 长度字段合法性（parse_apdu 已校验，这里复核声明值）
        if not (APDU_MIN_LEN <= apdu.declared_length <= APDU_MAX_LEN):
            return LayerVerdict(
                "A", "L2",
                f"第 {frame_index} 帧 APDU 长度字段 {apdu.declared_length} 越界"
                f"（应在 {APDU_MIN_LEN}..{APDU_MAX_LEN}）",
                frames=frames, frame_index=frame_index, asdu_details=details,
            )

        consumed = apdu.total_length
        if consumed <= 0:
            return LayerVerdict(
                "A", "L2",
                f"第 {frame_index} 帧 APDU 长度为 0（解析未前进）",
                frames=frames, frame_index=frame_index, asdu_details=details,
            )

        if apdu.asdu_bytes:
            # L3/L4: ASDU 头字段与 TypeID
            try:
                asdu = parse_asdu(apdu.asdu_bytes)
            except Exception as exc:  # noqa: BLE001
                return LayerVerdict(
                    "A", "L3",
                    f"第 {frame_index} 帧 ASDU 头解析失败: {exc}",
                    frames=frames, frame_index=frame_index, asdu_details=details,
                )

            if not (0 <= asdu.type_id <= 255):
                return LayerVerdict(
                    "A", "L4",
                    f"第 {frame_index} 帧 TypeID {asdu.type_id} 越界",
                    frames=frames, frame_index=frame_index, asdu_details=details,
                )
            if asdu.type_id not in SUPPORTED_TYPE_IDS:
                return LayerVerdict(
                    "A", "L4",
                    f"第 {frame_index} 帧 TypeID {asdu.type_id} 不是受支持的 IEC104 "
                    f"监视/控制类型 ⇒ 模型生成的不是 IEC104 ASDU",
                    frames=frames, frame_index=frame_index, asdu_details=details,
                )

            details.append(_as_dict(asdu))

        frames += 1
        offset += consumed

    if frames == 0:
        return LayerVerdict("C", "L0", "字节流为空")

    # ---- L5: 结构全合法 ⇒ 字段值层问题 ----
    return LayerVerdict(
        "B", "L5",
        f"结构完全合法：解析出 {frames} 个 APDU，ASDU 头字段（TypeID/VSQ/COT/OA/CA/IOA）"
        f"全部在协议范围内 ⇒ 不正确只发生在**字段值**层",
        frames=frames, asdu_details=details,
    )


def main() -> int:
    outdir = ROOT / "output" / "trafficllm_native_gen"

    files = sorted(outdir.glob("decode_ablation_*.json"))
    if not files:
        print("没有找到 decode_ablation_*.json，请先运行 "
              "run_native_generation_decode_ablation.py")
        return 1

    report: Dict[str, Any] = {}

    for f in files:
        name = f.stem.replace("decode_ablation_", "")
        entries = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for e in entries:
            payload_text = e["stage2b_payload"]
            verdict = classify_hex_payload(payload_text)

            # header 的可解析性（Python dict 文本）
            header_text = e["stage2a_header"]
            header_keys = re.findall(
                r"'(\w+)'\s*:", header_text)
            header_ip_ok = bool(
                re.search(r"'\w+'\s*:\s*'\d{1,3}(\.\d{1,3}){3}'", header_text)
            )
            header_port_ok = bool(
                re.search(r"'\w*port'\s*:\s*'\d+'", header_text)
            )

            rows.append({
                "prompt": e["prompt"],
                "stage1_task": e["stage1_task"],
                "header_raw": header_text,
                "header_field_keys": header_keys,
                "header_has_valid_ipv4": header_ip_ok,
                "header_has_valid_port": header_port_ok,
                "header_is_parsable_dict": self_is_json_like(header_text),
                "payload_raw_head": payload_text[:120],
                "payload_char_len": len(payload_text),
                "verdict": verdict.to_dict(),
            })
            print(f"\n=== [{name}] {e['prompt']} ===")
            print(f"  header keys={header_keys} ipv4_ok={header_ip_ok} "
                  f"port_ok={header_port_ok} dict_like={rows[-1]['header_is_parsable_dict']}")
            print(f"  判定: [{verdict.category}] {verdict.layer} — {verdict.reason}")

        report[name] = rows

        cats: Dict[str, int] = {}
        for r in rows:
            cats[r["verdict"]["category"]] = cats.get(r["verdict"]["category"], 0) + 1
        print(f"\n[{name}] 分类统计: {cats}")

    (outdir / "iec104_adaptation_diagnosis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {outdir / 'iec104_adaptation_diagnosis.json'}")
    return 0


def self_is_json_like(text: str) -> bool:
    """检查 header 文本能否被解析成 Python dict（评估原项目 header 是否字段合法）。"""
    import ast

    try:
        obj = ast.literal_eval(text)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(obj, dict)


if __name__ == "__main__":
    raise SystemExit(main())
