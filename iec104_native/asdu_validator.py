"""IEC-104 ASDU 按 TypeID 的语义校验器（Phase 5）。

与 :mod:`iec104_generation.asdu_encoder` 的**编码器**互补：

* 编码器回答「这组字段如何变成合法字节」；
* 本模块回答「这串字节对某个 TypeID 是否语义合法」。

校验维度（每个 TypeID 独立配置）：

======================  ==================================================
维度                    含义
======================  ==================================================
``type_id``             TypeID 范围与已知性
``vsq``                 SQ 位、对象数、SQ 与 TypeID 的兼容性
``cot``                 原因码取值域、方向/类型相关的原因码
``oa``                  Originator Address
``ca``                  公共地址范围（IEC104 固定 2 字节）
``ioa``                 信息对象地址范围（IEC104 固定 3 字节）
``element``             元素数据区总长、逐对象长度、取值域、保留位
======================  ==================================================

多对象（VSQ 对象数 > 1）
------------------------

IEC 60870-5-101 §7.2 规定：**SQ=0** 时，每个信息对象自带 IOA；第一个对象的
IOA 位于 ASDU 公共头，其后每个对象前跟 3 字节 IOA，再跟该对象的元素；
**SQ=1** 时，仅首个对象带 IOA，其余对象的 IOA 由首个 IOA 连续递增推得。

本模块按上述规则**逐对象**校验元素数据区，而不是把 body 当成单对象处理。
这是与来源数据一致的关键：真实 TypeID 13 样本的 VSQ 对象数分布为 1..22，
若按单对象校验会把 99.6% 的合法样本误判为非法。

设计要点：

* 校验器**只读**，不修改、不修复字节；
* 任何不合规都以结构化 :class:`AsduViolation` 返回，调用方可选择
  丢弃该事件或降级到规则回填；
* 对未实现的 TypeID **不猜测**语义，仅校验公共头字段并给出告警。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from iec104_generation.constants import (
    CotCause,
    IEC104_CA_LEN,
    IEC104_IOA_LEN,
    SUPPORTED_TYPE_IDS,
    TypeID,
)
from iec104_generation.asdu_encoder import AsduEncodingError, parse_asdu

#: ASDU 固定头部长度：TypeID(1) + VSQ(1) + COT(1) + OA(1) + CA(2) + IOA(3)。
ASDU_HEADER_LEN: int = 1 + 1 + 1 + 1 + IEC104_CA_LEN + IEC104_IOA_LEN


# ---------------------------------------------------------------------------
# 结果类型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AsduViolation:
    """一条 ASDU 语义违规记录。"""

    code: str
    field: str
    detail: str
    expected: Optional[str] = None
    actual: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "detail": self.detail,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass
class AsduValidationResult:
    """一次 ASDU 校验的结果。"""

    valid: bool
    type_id: int
    violations: List[AsduViolation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    parsed: Optional[Dict[str, Any]] = None
    #: 逐对象解析出的信息对象（若可解析）。
    objects: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "type_id": self.type_id,
            "violations": [v.to_dict() for v in self.violations],
            "warnings": list(self.warnings),
            "num_objects": len(self.objects),
        }

    @property
    def reasons(self) -> List[str]:
        """便于日志的短原因列表。"""
        return [v.code for v in self.violations]


def _violation(
    code: str,
    field_name: str,
    detail: str,
    expected: Optional[str] = None,
    actual: Optional[str] = None,
) -> AsduViolation:
    return AsduViolation(code, field_name, detail, expected, actual)


# ---------------------------------------------------------------------------
# 元素规格表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ElementSpec:
    """某个 TypeID 的元素数据区规格。

    Attributes:
        fixed_len: 单个对象的元素数据区固定长度（字节）。
        value_len: 业务值部分长度（字节），用于浮点/整数解码。
        ioa_in_body: SQ=0 时，后续对象的 IOA 是否出现在 body 内。
        validator: 单对象元素校验函数。
    """

    fixed_len: int
    value_len: int
    ioa_in_body: bool
    validator: Callable[[bytes], List[AsduViolation]]
    #: 该 TypeID 是否支持 SQ=1（顺序地址）。
    sq_capable: bool = False
    #: 解码器：把单对象元素区解析为业务字典。
    decoder: Optional[Callable[[bytes], Dict[str, Any]]] = None


def _decode_single_point(body: bytes) -> Dict[str, Any]:
    raw = body[0]
    return {
        "value": raw & 0x01,
        "blocked": bool(raw & 0x10),
        "substituted": bool(raw & 0x20),
        "not_topical": bool(raw & 0x40),
        "invalid": bool(raw & 0x80),
    }


def _decode_double_point(body: bytes) -> Dict[str, Any]:
    raw = body[0]
    return {
        "value": raw & 0x03,
        "blocked": bool(raw & 0x10),
        "substituted": bool(raw & 0x20),
        "not_topical": bool(raw & 0x40),
        "invalid": bool(raw & 0x80),
    }


def _decode_short_float(body: bytes) -> Dict[str, Any]:
    return {"value": struct.unpack("<f", body[:4])[0], "quality": body[4]}


def _decode_step_position(body: bytes) -> Dict[str, Any]:
    """M_ST_NA_1：VTI（1 字节）+ QDS（1 字节）。"""
    vti = body[0] & 0x07
    return {
        "value": vti,
        "quality": body[1],
        "over_range": bool(body[0] & 0x08),
    }


def _decode_setpoint_float(body: bytes) -> Dict[str, Any]:
    """C_SE_NC_1：FLT（4 字节）+ QLS（1 字节）。"""
    raw = body[4]
    return {
        "value": struct.unpack("<f", body[:4])[0],
        "qls": raw & 0x7F,
        "se": bool(raw & 0x80),
    }


def _decode_scaled_value(body: bytes) -> Dict[str, Any]:
    return {"value": struct.unpack("<h", body[:2])[0], "quality": body[2]}


def _decode_normalized_value(body: bytes) -> Dict[str, Any]:
    return {"value": struct.unpack("<h", body[:2])[0] / 32768.0, "quality": body[2]}


def _decode_integrated_total(body: bytes) -> Dict[str, Any]:
    counter = struct.unpack("<I", body[:4])[0]
    flags = body[4]
    return {
        "value": counter,
        "sequence": flags & 0x1F,
        "carry": bool(flags & 0x20),
        "counter_adjusted": bool(flags & 0x40),
        "invalid": bool(flags & 0x80),
    }


def _decode_single_command(body: bytes) -> Dict[str, Any]:
    raw = body[0]
    return {"value": raw & 0x01, "ql": (raw >> 2) & 0x1F, "se": bool(raw & 0x80)}


def _decode_double_command(body: bytes) -> Dict[str, Any]:
    raw = body[0]
    return {"value": raw & 0x03, "ql": (raw >> 2) & 0x1F, "se": bool(raw & 0x80)}


def _decode_qoi(body: bytes) -> Dict[str, Any]:
    return {"qoi": body[0]}


# ---------------------------------------------------------------------------
# 单对象元素校验函数
# ---------------------------------------------------------------------------


def _validate_single_point(body: bytes) -> List[AsduViolation]:
    """SIQ：SPI 0/1，保留位 bit1-3 必须为 0。"""
    violations: List[AsduViolation] = []
    raw = body[0]
    if raw & 0x0E:
        violations.append(
            _violation(
                "siq_reserved_bits_set",
                "element",
                f"SIQ 保留位 (bit1-3) 必须为 0，实际得到 {raw:#04x}",
                expected="0x0 on bit1-3",
                actual=f"{raw:#04x}",
            )
        )
    return violations


def _validate_double_point(body: bytes) -> List[AsduViolation]:
    """DIQ：DPI 取值 0..3，保留位 bit2-3 必须为 0。"""
    violations: List[AsduViolation] = []
    raw = body[0]
    if raw & 0x0C:
        violations.append(
            _violation(
                "diq_reserved_bits_set",
                "element",
                f"DIQ 保留位 (bit2-3) 必须为 0，实际得到 {raw:#04x}",
                expected="0x0 on bit2-3",
                actual=f"{raw:#04x}",
            )
        )
    return violations


def _validate_normalized_value(body: bytes) -> List[AsduViolation]:
    """NVA：2 字节有符号归一化值，取值域 [-1, 1]。"""
    violations: List[AsduViolation] = []
    raw = struct.unpack("<h", body[:2])[0]
    value = raw / 32768.0
    if not -1.0 <= value <= 1.0:
        violations.append(
            _violation(
                "normalized_value_out_of_range",
                "element",
                f"NVA 归一化值必须在 [-1, 1]，实际 {value}",
                expected="[-1, 1]",
                actual=str(value),
            )
        )
    return violations


def _validate_scaled_value(body: bytes) -> List[AsduViolation]:
    """SVA：2 字节有符号标度化值，位宽本身保证范围。"""
    return []


def _validate_short_float(body: bytes) -> List[AsduViolation]:
    """FLT：4 字节 IEEE754 小端短浮点，必须是有限数。"""
    violations: List[AsduViolation] = []
    value = struct.unpack("<f", body[:4])[0]
    if value != value or value in (float("inf"), float("-inf")):
        violations.append(
            _violation(
                "short_float_not_finite",
                "element",
                f"FLT 短浮点值不是有限数: {value}",
                expected="finite float",
                actual=str(value),
            )
        )
    return violations


def _validate_integrated_total(body: bytes) -> List[AsduViolation]:
    """BCR：4 字节计数器 + 1 字节标志。计数器范围由位宽保证。"""
    return []


def _validate_step_position(body: bytes) -> List[AsduViolation]:
    """M_ST_NA_1：VTI（bit0-2）+ OVER（bit3）+ QDS。

    IEC 60870-5-101 §7.2.6.25 规定 VTI 字节的 bit0-2 为档位值、bit3 为
    OVER（越限）标志，bit4-7 未定义。

    .. note::
       实际抓包样本的 VTI 为 ``0x7f``（bit0-6 全置起），说明现场设备会
       使用规范未定义的高位。因此本模块**不**把 bit4-7 判为违规，
       只校验 QDS 的保留位。
    """
    violations: List[AsduViolation] = []
    if body[1] & 0x0F:
        violations.append(
            _violation(
                "qds_reserved_bits_set",
                "element",
                f"QDS 保留位 (bit0-3) 必须为 0，实际得到 {body[1]:#04x}",
                expected="0x0 on bit0-3",
                actual=f"{body[1]:#04x}",
            )
        )
    return violations


def _validate_single_command(body: bytes) -> List[AsduViolation]:
    """SCO：bit0 = SCS(0/1)，bit1 保留必须为 0，bit2-6 = QU(QL)，bit7 = S/E。"""
    violations: List[AsduViolation] = []
    raw = body[0]
    if raw & 0x02:
        violations.append(
            _violation(
                "sco_reserved_bit_set",
                "element",
                f"SCO bit1 为保留位，必须为 0，实际得到 {raw:#04x}",
                expected="bit1 == 0",
                actual=f"{raw:#04x}",
            )
        )
    return violations


def _validate_double_command(body: bytes) -> List[AsduViolation]:
    """DCO：bit0-1 = DCS(0/1/2)，bit2-6 = QU(QL)，bit7 = S/E。

    IEC 60870-5-101 表 9：DCS = 3 是保留值，不允许出现。
    """
    violations: List[AsduViolation] = []
    raw = body[0]
    dcs = raw & 0x03
    if dcs == 3:
        violations.append(
            _violation(
                "dcs_reserved_value",
                "element",
                f"DCO 的 DCS=3 是保留值，实际得到 {raw:#04x}",
                expected="DCS in {0, 1, 2}",
                actual=str(dcs),
            )
        )
    return violations


def _validate_regulating_step(body: bytes) -> List[AsduViolation]:
    """C_RC_NA_1：RCO（1 字节）。

    IEC 60870-5-101 表 9 / §7.2.6.24：
    bit0-1 = RCO 档位（0..3，其中 3 = 备用/保留）；
    bit2-6 = QU(QL)；
    bit7 = S/E。

    参考实现（pyiec104）允许 RCO 0..3，其中 3 表示「不调节」。
    """
    violations: List[AsduViolation] = []
    raw = body[0]
    # 保留位仅在 RCO=3 时由部分实现使用；此处不额外限制档位取值，
    # 仅确保 S/E 与 QL 位域不越界（位宽天然保证）。
    return violations


def _validate_setpoint_float(body: bytes) -> List[AsduViolation]:
    """C_SE_NC_1：FLT（4 字节）+ QLS（1 字节）。"""
    violations: List[AsduViolation] = []
    value = struct.unpack("<f", body[:4])[0]
    if value != value or value in (float("inf"), float("-inf")):
        violations.append(
            _violation(
                "short_float_not_finite",
                "element",
                f"C_SE_NC_1 短浮点设定值不是有限数: {value}",
                expected="finite float",
                actual=str(value),
            )
        )
    return violations


def _validate_setpoint_quality(body: bytes) -> List[AsduViolation]:
    """QLS：bit0-6 = QL，bit7 = S/E；QL 落在 bit0-6 内，合法。"""
    return []


def _validate_qoi(body: bytes) -> List[AsduViolation]:
    """QOI：1 字节召唤限定词。

    IEC 60870-5-101 §7.2.6.22：常用取值 20..52；
    0..19 与 53..255 为保留或未使用取值。
    """
    violations: List[AsduViolation] = []
    qoi = body[0]
    if not 20 <= qoi <= 52:
        violations.append(
            _violation(
                "qoi_out_of_range",
                "element",
                f"QOI 取值 {qoi} 不在常用范围 20..52",
                expected="20..52",
                actual=str(qoi),
            )
        )
    return violations


#: TypeID → 元素规格。
#:
#: ``ioa_in_body=True`` 表示 SQ=0 时第 2..N 个对象的 IOA 出现在 body 内。
#: ``sq_capable=True`` 表示该 TypeID 支持 SQ=1（顺序地址）。
ELEMENT_SPECS: Dict[int, ElementSpec] = {
    TypeID.M_SP_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_single_point, sq_capable=True,
        decoder=_decode_single_point,
    ),
    TypeID.M_DP_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_double_point, sq_capable=True,
        decoder=_decode_double_point,
    ),
    TypeID.M_ST_NA_1: ElementSpec(
        fixed_len=2, value_len=1, ioa_in_body=True,
        validator=_validate_step_position, sq_capable=False,
        decoder=_decode_step_position,
    ),
    TypeID.M_ME_NA_1: ElementSpec(
        fixed_len=3, value_len=2, ioa_in_body=True,
        validator=_validate_normalized_value, sq_capable=True,
        decoder=_decode_normalized_value,
    ),
    TypeID.M_ME_NB_1: ElementSpec(
        fixed_len=3, value_len=2, ioa_in_body=True,
        validator=_validate_scaled_value, sq_capable=True,
        decoder=_decode_scaled_value,
    ),
    TypeID.M_ME_NC_1: ElementSpec(
        fixed_len=5, value_len=4, ioa_in_body=True,
        validator=_validate_short_float, sq_capable=True,
        decoder=_decode_short_float,
    ),
    TypeID.M_IT_NA_1: ElementSpec(
        fixed_len=5, value_len=4, ioa_in_body=True,
        validator=_validate_integrated_total, sq_capable=True,
        decoder=_decode_integrated_total,
    ),
    TypeID.C_SC_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_single_command, sq_capable=True,
        decoder=_decode_single_command,
    ),
    TypeID.C_DC_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_double_command, sq_capable=True,
        decoder=_decode_double_command,
    ),
    TypeID.C_RC_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_regulating_step, sq_capable=False,
        decoder=None,
    ),
    TypeID.C_SE_NA_1: ElementSpec(
        fixed_len=3, value_len=2, ioa_in_body=True,
        validator=_validate_setpoint_quality, sq_capable=True,
    ),
    TypeID.C_SE_NB_1: ElementSpec(
        fixed_len=3, value_len=2, ioa_in_body=True,
        validator=_validate_setpoint_quality, sq_capable=True,
    ),
    TypeID.C_SE_NC_1: ElementSpec(
        fixed_len=5, value_len=4, ioa_in_body=True,
        validator=_validate_setpoint_float, sq_capable=True,
        decoder=_decode_setpoint_float,
    ),
    TypeID.C_IC_NA_1: ElementSpec(
        fixed_len=1, value_len=0, ioa_in_body=True,
        validator=_validate_qoi, sq_capable=False,
        decoder=_decode_qoi,
    ),
}


# ---------------------------------------------------------------------------
# VSQ / COT 校验
# ---------------------------------------------------------------------------

#: 控制类 TypeID（COT 语义按控制方向解释）。
_CONTROL_TYPES = {
    TypeID.C_SC_NA_1,
    TypeID.C_DC_NA_1,
    TypeID.C_RC_NA_1,
    TypeID.C_SE_NA_1,
    TypeID.C_SE_NB_1,
    TypeID.C_SE_NC_1,
}

#: 控制方向常见原因码。
_CONTROL_COT_CAUSES = {
    int(CotCause.ACT),
    int(CotCause.ACTCON),
    int(CotCause.DEACT),
    int(CotCause.DEACTCON),
    int(CotCause.REQ),
    int(CotCause.SPONT),
    int(CotCause.ACTTERM),
    int(CotCause.FILETRANFER),
    int(CotCause.ACT),
}

#: 监视方向常见原因码。
_MONITOR_COT_CAUSES = {
    int(CotCause.PERCYC),
    int(CotCause.BACK),
    int(CotCause.SPONT),
    int(CotCause.INIT),
    int(CotCause.REQ),
    int(CotCause.INROGEN),
    int(CotCause.INRO1),
    int(CotCause.INRO2),
    int(CotCause.INRO3),
    int(CotCause.INRO4),
}


def _validate_vsq(
    type_id: int,
    spec: ElementSpec,
    sq: bool,
    num_objects: int,
    violations: List[AsduViolation],
) -> None:
    """校验 VSQ（可变结构限定词）。

    * bit0-6 = 对象个数（0 表示 1 个对象，IEC 60870-5-101 §7.2.3）；
    * bit7 = SQ，SQ=1 要求 TypeID 支持连续地址。
    """
    if num_objects == 0:
        violations.append(
            _violation(
                "vsq_num_objects_zero",
                "vsq",
                "VSQ 对象数低 7 位为 0，规范要求用 0 表示「单对象」，"
                "但模型输出应显式写 1 以便被下游解析",
                expected="1",
                actual="0",
            )
        )
    if sq and not spec.sq_capable:
        violations.append(
            _violation(
                "vsq_sq_unsupported",
                "vsq",
                f"TypeID {type_id} 不支持 SQ=1（顺序地址）",
                expected="SQ=0",
                actual="SQ=1",
            )
        )


def _validate_cot(
    type_id: int,
    cot: int,
    negated: bool,
    test: bool,
    violations: List[AsduViolation],
) -> None:
    """校验 COT（传送原因）。

    * 原因码必须落在 0..63（bit0-5）；
    * TEST / NEGA 是合法标志位，不做额外约束；
    * 对控制类 TypeID，原因码应是 ACT / ACTCON 一类（否定确认时豁免）。
    """
    if not 0 <= cot <= 63:
        violations.append(
            _violation(
                "cot_reason_out_of_range",
                "cot",
                f"COT 原因码 {cot} 越界（应在 0..63）",
                expected="0..63",
                actual=str(cot),
            )
        )
    if type_id in _CONTROL_TYPES and not negated and cot not in _CONTROL_COT_CAUSES:
        violations.append(
            _violation(
                "cot_uncommon_for_control",
                "cot",
                f"控制类 TypeID {type_id} 的原因码 {cot} 不在常见集合",
                expected="ACT/ACTCON/REQ 等",
                actual=str(cot),
            )
        )


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------


def validate_asdu(
    asdu_bytes: bytes,
    *,
    expected_type_id: Optional[int] = None,
    strict: bool = True,
) -> AsduValidationResult:
    """按 TypeID 校验一段 ASDU 字节。

    Args:
        asdu_bytes: 待校验的 ASDU 字节（**不含** APCI）。
        expected_type_id: 期望的 TypeID；``None`` 表示采用字节里的 TypeID。
        strict: ``True`` 时，未实现的 TypeID 视为无效；``False`` 时仅给出
            告警并只校验公共头字段。

    Returns:
        :class:`AsduValidationResult`。
    """
    violations: List[AsduViolation] = []
    warnings: List[str] = []

    if len(asdu_bytes) < ASDU_HEADER_LEN:
        violations.append(
            _violation(
                "asdu_too_short",
                "asdu",
                f"ASDU 长度 {len(asdu_bytes)} 小于固定头部长度 {ASDU_HEADER_LEN}",
                expected=f">= {ASDU_HEADER_LEN}",
                actual=str(len(asdu_bytes)),
            )
        )
        return AsduValidationResult(
            valid=False,
            type_id=expected_type_id if expected_type_id is not None else -1,
            violations=violations,
            warnings=warnings,
        )

    type_id = asdu_bytes[0]
    if expected_type_id is not None and type_id != expected_type_id:
        violations.append(
            _violation(
                "type_id_mismatch",
                "type_id",
                f"ASDU 的 TypeID 为 {type_id}，期望 {expected_type_id}",
                expected=str(expected_type_id),
                actual=str(type_id),
            )
        )

    spec = ELEMENT_SPECS.get(type_id)
    if spec is None:
        message = f"TypeID {type_id} 未实现，无法校验元素数据区语义"
        if strict:
            violations.append(_violation("unsupported_type_id", "type_id", message))
        else:
            warnings.append(message)
        return AsduValidationResult(
            valid=not violations,
            type_id=type_id,
            violations=violations,
            warnings=warnings,
        )

    # ---- 公共头字段 -------------------------------------------------------
    vsq_byte = asdu_bytes[1]
    sq = bool(vsq_byte & 0x80)
    num_objects = vsq_byte & 0x7F
    cot_byte = asdu_bytes[2]
    cot = cot_byte & 0x3F
    negated = bool(cot_byte & 0x40)
    test = bool(cot_byte & 0x80)
    originator = asdu_bytes[3]
    ca = struct.unpack("<H", asdu_bytes[4:6])[0]
    ioa = struct.unpack("<I", asdu_bytes[6:9] + b"\x00")[0] & 0xFFFFFF

    _validate_vsq(type_id, spec, sq, num_objects, violations)
    _validate_cot(type_id, cot, negated, test, violations)

    if originator > 255:  # pragma: no cover - 1 字节，结构上不可能
        violations.append(
            _violation("originator_out_of_range", "oa", f"OA 越界: {originator}")
        )

    # 规范允许用 0 表示「单对象」，但模型输出应显式写 1 以便被下游解析。
    if num_objects == 0:
        num_objects = 1  # IEC 60870-5-101 §7.2.3：0 表示 1 个对象

    # ---- 元素数据区总长 ---------------------------------------------------
    body = asdu_bytes[ASDU_HEADER_LEN:]
    # SQ=0：后续对象各带 3 字节 IOA；SQ=1：仅首个对象带 IOA。
    ioa_bytes_per_extra = IEC104_IOA_LEN if (spec.ioa_in_body and not sq) else 0
    expected_len = (
        num_objects * spec.fixed_len
        + (num_objects - 1) * ioa_bytes_per_extra
    )
    if len(body) != expected_len:
        violations.append(
            _violation(
                "element_length_mismatch",
                "element",
                f"TypeID {type_id} 在 VSQ 对象数 {num_objects} 下元素数据区应为 "
                f"{expected_len} 字节，实际 {len(body)} 字节",
                expected=str(expected_len),
                actual=str(len(body)),
            )
        )
        return AsduValidationResult(
            valid=False,
            type_id=type_id,
            violations=violations,
            warnings=warnings,
        )

    # ---- 逐对象校验 -------------------------------------------------------
    objects: List[Dict[str, Any]] = []
    offset = 0
    current_ioa = ioa
    for index in range(num_objects):
        obj_ioa = current_ioa
        if index > 0 and ioa_bytes_per_extra:
            obj_ioa = struct.unpack("<I", body[offset:offset + 3] + b"\x00")[0] & 0xFFFFFF
            offset += IEC104_IOA_LEN
        chunk = body[offset:offset + spec.fixed_len]
        offset += spec.fixed_len
        try:
            violations.extend(spec.validator(chunk))
        except (struct.error, IndexError) as exc:
            violations.append(
                _violation(
                    "element_decode_error",
                    "element",
                    f"第 {index + 1} 个对象的元素数据区校验异常: {exc}",
                )
            )
            continue
        record: Dict[str, Any] = {"ioa": obj_ioa}
        if spec.decoder is not None:
            try:
                record.update(spec.decoder(chunk))
            except (struct.error, IndexError) as exc:
                warnings.append(f"第 {index + 1} 个对象解码失败: {exc}")
        objects.append(record)
        if sq:
            current_ioa = (current_ioa + 1) & 0xFFFFFF

    # ---- 反向解析（审计用） ------------------------------------------------
    parsed: Optional[Dict[str, Any]] = None
    try:
        parsed_asdu = parse_asdu(asdu_bytes)
        warnings.extend(parsed_asdu.warnings)
        parsed = {
            "type_id": parsed_asdu.type_id,
            "sq": parsed_asdu.sq,
            "num_objects": parsed_asdu.num_objects,
            "cot": parsed_asdu.cot,
            "negated": parsed_asdu.negated,
            "test": parsed_asdu.test,
            "originator": parsed_asdu.originator,
            "ca": parsed_asdu.ca,
            "ioa": parsed_asdu.ioa,
            "elements": parsed_asdu.elements,
        }
    except AsduEncodingError as exc:
        warnings.append(f"ASDU 反向解析失败: {exc}")

    return AsduValidationResult(
        valid=not violations,
        type_id=type_id,
        violations=violations,
        warnings=warnings,
        parsed=parsed,
        objects=objects,
    )


def validate_asdu_or_raise(asdu_bytes: bytes, *, expected_type_id: Optional[int] = None) -> None:
    """校验失败时抛出 :class:`ValueError`。"""
    result = validate_asdu(asdu_bytes, expected_type_id=expected_type_id)
    if not result.valid:
        detail = "; ".join(
            f"{v.code}({v.field}): {v.detail}" for v in result.violations
        )
        raise ValueError(f"ASDU 语义校验失败: {detail}")


__all__ = [
    "ASDU_HEADER_LEN",
    "AsduValidationResult",
    "AsduViolation",
    "ELEMENT_SPECS",
    "ElementSpec",
    "validate_asdu",
    "validate_asdu_or_raise",
]
