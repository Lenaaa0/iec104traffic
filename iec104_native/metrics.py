"""IEC-104 原生生成评估指标。

与既有「结构化 JSON → 编码器」方案的指标体系**完全分离**：
本模块只评估**模型直接吐出的线路字节**，不依赖任何中间 JSON 解析。

指标定义
--------
``hex_extractable``
    模型输出中能提取出合法十六进制串的比例（L0 层）。
``apci_present``
    提取出的字节中存在 ``0x68`` APCI 起始标识的比例（L1 层）。

    .. warning::
       这个指标**过于宽松**——payload 里偶然出现 ``0x68`` 也会被计入。
       判定「能否被识别为 IEC-104」请用 ``apci_valid``。

``apci_valid``
    生成的字节**以合法的 APCI 头开头**的比例（L1.5 层）。

    判据（与 ``iec104_generation.apdu_encoder.parse_apdu`` 的前置检查一致）：

    1. 首字节 == ``0x68``（APCI 起始标识）；
    2. 次字节（APDU 长度字段）落在 ``[APDU_MIN_LEN, APDU_MAX_LEN]`` = ``[4, 253]``。

    这是「被识别为 IEC-104 流量」的**最小充分条件**：只要满足这两点，
    IEC-104 解析器就能把它当成一个 APDU 处理（``parse_apdu`` 不会抛异常）。
    ASDU 内容是否正确**不在此判据内**。

``apdu_parseable``
    字节能被既有 ``iec104_generation.apdu_encoder.parse_apdu`` 成功解析的比例
    （L2/L3 层：APDU 长度合法 + ASDU 结构完整）。
``typeid_supported``
    解析出的 ASDU TypeID 在既有编码器已实现集合中的比例（L4 层）。
``byte_exact``
    生成的 raw 字节与参考 raw 字节**逐字节完全相同**的比例（L5 层，
    最严格）。
``raw_prefix_match``
    生成的 raw 字节与参考 raw 字节的最长公共前缀长度占参考长度的比例
    （连续型指标，比 byte_exact 更有分辨率）。

三个层级的关系：

* ``apci_present`` ⊇ ``apdu_parseable`` ⊇ ``typeid_supported``
* ``byte_exact`` 要求结构与内容**同时**正确
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# 复用既有 IEC-104 解析器（只读依赖）
from iec104_generation.apdu_encoder import parse_apdu
from iec104_generation.constants import (
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    APCI_START,
    SUPPORTED_TYPE_IDS,
)


_HEX_RE = re.compile(r"[0-9a-fA-F]+")

#: 从模型输出中提取 ``raw: <hex>`` 字段。
_RAW_RE = re.compile(r"raw\s*:\s*([0-9a-fA-F]+)")


def extract_hex(text: str) -> bytes:
    """从文本中提取十六进制字节。

    先尝试匹配 ``raw: <hex>``（论文格式），失败则回退到
    「提取全部十六进制字符」。
    """
    if not text:
        return b""
    match = _RAW_RE.search(text)
    if match:
        cleaned = match.group(1)
    else:
        cleaned = "".join(_HEX_RE.findall(text))
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        return b""


def extract_raw_field(text: str) -> Optional[bytes]:
    """仅提取 ``raw:`` 字段；不存在则返回 ``None``。"""
    if not text:
        return None
    match = _RAW_RE.search(text)
    if not match:
        return None
    cleaned = match.group(1)
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        return None


def _longest_common_prefix(a: bytes, b: bytes) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@dataclass
class NativeGenerationMetrics:
    """IEC-104 原生生成的累计评估器。"""

    total: int = 0
    hex_extractable: int = 0
    apci_present: int = 0
    apci_valid: int = 0
    apdu_parseable: int = 0
    typeid_supported: int = 0
    byte_exact: int = 0
    prefix_match_sum: float = 0.0
    prefix_match_denominator: int = 0
    per_sample: List[Dict[str, object]] = field(default_factory=list)

    def update(self, prediction: str, reference: str) -> None:
        """累计一条样本。"""
        self.total += 1

        pred_bytes = extract_hex(prediction)
        ref_bytes = extract_raw_field(reference) or extract_hex(reference)

        hex_ok = len(pred_bytes) > 0
        if hex_ok:
            self.hex_extractable += 1

        apci_ok = 0x68 in pred_bytes
        if apci_ok:
            self.apci_present += 1

        # ``apci_valid``：以合法 APCI 头开头（0x68 + 长度字段合法）。
        # 这才是「能被识别为 IEC-104」的判据——``apci_present`` 只要求
        # 字节流里**任何位置**出现 0x68，过于宽松。
        apci_valid_ok = False
        if len(pred_bytes) >= 2 and pred_bytes[0] == APCI_START:
            declared_length = pred_bytes[1]
            if APDU_MIN_LEN <= declared_length <= APDU_MAX_LEN:
                apci_valid_ok = True
        if apci_valid_ok:
            self.apci_valid += 1

        parse_ok = False
        typeid_ok = False
        if apci_ok:
            try:
                parsed = parse_apdu(pred_bytes)
                parse_ok = True
                if parsed.asdu_bytes:
                    type_id = parsed.asdu_bytes[0]
                    if type_id in SUPPORTED_TYPE_IDS:
                        typeid_ok = True
            except Exception:
                parse_ok = False
        if parse_ok:
            self.apdu_parseable += 1
        if typeid_ok:
            self.typeid_supported += 1

        exact = bool(pred_bytes) and pred_bytes == ref_bytes
        if exact:
            self.byte_exact += 1

        if ref_bytes:
            lcp = _longest_common_prefix(pred_bytes, ref_bytes)
            self.prefix_match_sum += lcp
            self.prefix_match_denominator += len(ref_bytes)
        else:
            lcp = 0

        self.per_sample.append(
            {
                "prediction": prediction[:2000],
                "reference": reference[:2000],
                "pred_bytes_len": len(pred_bytes),
                "ref_bytes_len": len(ref_bytes),
                "hex_extractable": hex_ok,
                "apci_present": apci_ok,
                "apci_valid": apci_valid_ok,
                "apdu_parseable": parse_ok,
                "typeid_supported": typeid_ok,
                "byte_exact": exact,
                "longest_common_prefix": lcp,
            }
        )

    def compute(
        self,
        predictions: Sequence[str],
        references: Sequence[str],
    ) -> Dict[str, float]:
        """计算整体指标。"""
        self.total = 0
        self.hex_extractable = 0
        self.apci_present = 0
        self.apci_valid = 0
        self.apdu_parseable = 0
        self.typeid_supported = 0
        self.byte_exact = 0
        self.prefix_match_sum = 0.0
        self.prefix_match_denominator = 0
        self.per_sample = []

        for pred, ref in zip(predictions, references):
            self.update(pred, ref)

        n = max(self.total, 1)
        result = {
            "n_samples": float(self.total),
            "hex_extractable_rate": round(self.hex_extractable / n, 4),
            "apci_present_rate": round(self.apci_present / n, 4),
            "apci_valid_rate": round(self.apci_valid / n, 4),
            "apdu_parseable_rate": round(self.apdu_parseable / n, 4),
            "typeid_supported_rate": round(self.typeid_supported / n, 4),
            "byte_exact_rate": round(self.byte_exact / n, 4),
        }
        if self.prefix_match_denominator:
            result["raw_prefix_match_rate"] = round(
                self.prefix_match_sum / self.prefix_match_denominator, 4
            )
        else:
            result["raw_prefix_match_rate"] = 0.0
        return result


def evaluate_native_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, object]:
    """生成一份完整的原生生成评估报告。"""
    metrics = NativeGenerationMetrics()
    summary = metrics.compute(predictions, references)

    report: Dict[str, object] = {
        "summary": summary,
        "layer_definitions": {
            "L0_hex_extractable": "输出中能提取出合法十六进制串",
            "L1_apci_present": "字节流中存在 0x68 APCI 起始标识（宽松：任何位置出现即算）",
            "L1.5_apci_valid": (
                "以合法 APCI 头开头：首字节 0x68 且长度字段 ∈ [4,253]"
                "——这是「能被识别为 IEC-104」的最小充分条件"
            ),
            "L2_apdu_parseable": "APDU 可被既有解析器完整解析（长度合法+ASDU 结构完整）",
            "L3_typeid_supported": "解析出的 ASDU TypeID 在已实现类型集合中",
            "L4_byte_exact": "raw 字节与参考逐字节完全相同",
            "prefix_match": "raw 字节最长公共前缀占参考长度的比例",
        },
        "samples": metrics.per_sample,
    }
    return report
