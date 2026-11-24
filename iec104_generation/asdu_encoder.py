"""IEC 60870-5-104 ASDU 编码器与解析器。

负责把结构化的 ASDU 字段编码为**真实协议字节**，并支持反向解析。

字节布局（依据 IEC 60870-5-104 §5 / §7，交叉核对 Wireshark dissector
``packet-iec104.c`` 与 ``pyiec104``）::

    +--------+--------+--------+--------+--------+--------+--------+
    | TypeID |  VSQ   |  COT   |  OA    |      CA       |
    | 1 byte | 1 byte | 1 byte | 1 byte|    2 bytes    |
    +--------+--------+--------+--------+--------+--------+
    |                      IOA (3 bytes LE)             |
    +--------------------------------------------------+
    |                   元素数据区                      |
    +--------------------------------------------------+

APCI 部分（4 字节控制域）由 :mod:`iec104_generation.apdu_encoder` 负责。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Dict, List

from .constants import (
    CotFlags,
    DoublePointValue,
    IEC104_IOA_LEN,
    SUPPORTED_TYPE_IDS,
    TypeID,
    UNSUPPORTED_TYPE_IDS,
)
from .schema import AsduEvent


class AsduEncodingError(ValueError):
    """ASDU 编码失败（字段越界、类型不支持等）。"""


# ---------------------------------------------------------------------------
# 元素数据区编码
# ---------------------------------------------------------------------------


def _encode_quality(quality: int) -> bytes:
    """编码品质描述符 QDS（1 字节）。"""
    if not 0 <= quality <= 0xFF:
        raise AsduEncodingError(f"QDS 越界: {quality} (应在 0..255)")
    return bytes([quality])


def _encode_normalized_value(value: Any, allow_out_of_range: bool = False) -> bytes:
    """编码归一化测量值 NVA（2 字节有符号小端）。

    IEC 60870-5-101 §7.3.6.1：F16[1..16] <-1..+1-2^-15>，
    即 ``raw = round(value * 32768)``。

    Args:
        value: 业务值。
        allow_out_of_range: ``True`` 时允许越界值，按 16 位有符号数
            **截断**后编码（用于构造协议异常型攻击样本）。截断后的值
            与原值不同，会被校验器判定为不合规——这是刻意保留的异常。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AsduEncodingError(f"归一化值必须是数值，实际得到 {value!r}")
    if not -1.0 <= float(value) <= 1.0:
        if not allow_out_of_range:
            raise AsduEncodingError(f"归一化值越界: {value} (应在 -1.0..1.0)")
        raw = int(round(float(value) * 32768)) & 0xFFFF
        # 转为有符号 16 位
        if raw >= 0x8000:
            raw -= 0x10000
        return struct.pack("<h", raw)
    raw = int(round(float(value) * 32768))
    if raw > 32767:
        raw = 32767
    if raw < -32768:
        raw = -32768
    return struct.pack("<h", raw)


def _decode_normalized_value(raw: int) -> float:
    """解码归一化测量值。"""
    return raw / 32768.0


def _encode_scaled_value(value: Any, allow_out_of_range: bool = False) -> bytes:
    """编码标度化测量值 SVA（2 字节有符号小端整数）。

    IEC 60870-5-101 §7.3.6.2：I16[1..16] <- -2^15..+2^15-1>。

    Args:
        value: 业务值。
        allow_out_of_range: ``True`` 时允许越界值，按 16 位有符号数
            **截断**后编码（用于构造协议异常型攻击样本）。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise AsduEncodingError(f"标度化值必须是整数，实际得到 {value!r}")
    if not -32768 <= value <= 32767:
        if not allow_out_of_range:
            raise AsduEncodingError(f"标度化值越界: {value} (应在 -32768..32767)")
        raw = value & 0xFFFF
        if raw >= 0x8000:
            raw -= 0x10000
        return struct.pack("<h", raw)
    return struct.pack("<h", value)


def _encode_short_float(value: Any) -> bytes:
    """编码短浮点数 FLT（4 字节 IEEE754 小端）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AsduEncodingError(f"短浮点值必须是数值，实际得到 {value!r}")
    return struct.pack("<f", float(value))


def _encode_single_point(value: Any, quality: int = 0) -> bytes:
    """编码单点信息 SIQ（1 字节）。

    bit0 = SPI（状态），bit1-3 = 保留，bit4 = BL，bit5 = SB，
    bit6 = NT，bit7 = IV。

    .. note::
       品质位与状态位**共用同一个字节**（IEC 60870-5-101 §7.2.6.1），
       因此 ``quality`` 不能被丢弃——否则 BL/SB/NT/IV 标志会全部丢失。
       Wireshark dissector 的字段掩码与之对应：
       ``hf_siq_spi=0x01``、``hf_siq_bl=0x10``、``hf_siq_sb=0x20``、
       ``hf_siq_nt=0x40``、``hf_siq_iv=0x80``。
    """
    if isinstance(value, bool):
        spi = 1 if value else 0
    elif isinstance(value, int) and value in (0, 1):
        spi = value
    else:
        raise AsduEncodingError(f"单点值必须是 0/1/bool，实际得到 {value!r}")
    if not 0 <= quality <= 0xFF:
        raise AsduEncodingError(f"SIQ 品质位越界: {quality} (应在 0..255)")
    # bit1-3 为保留位，必须为 0
    if quality & 0x0E:
        raise AsduEncodingError(
            f"SIQ 保留位 (bit1-3) 必须为 0，实际得到 {quality:#04x}"
        )
    return bytes([spi | (quality & 0xF0)])


def _decode_single_point(raw: int) -> Dict[str, Any]:
    """解码单点信息 SIQ。"""
    return {
        "value": raw & 0x01,
        "blocked": bool(raw & 0x10),
        "substituted": bool(raw & 0x20),
        "not_topical": bool(raw & 0x40),
        "invalid": bool(raw & 0x80),
    }


def _encode_double_point(value: Any, quality: int = 0) -> bytes:
    """编码双点信息 DIQ（1 字节）。

    bit0-1 = DPI（0 不确定，1 OFF，2 ON，3 不确定/中间态），
    bit4 = BL，bit5 = SB，bit6 = NT，bit7 = IV。

    .. note::
       品质位与状态位**共用同一个字节**（IEC 60870-5-101 §7.2.6.3），
       ``quality`` 不能被丢弃。Wireshark dissector 的字段掩码：
       ``hf_diq_dpi=0x03``、``hf_diq_bl=0x10``、``hf_diq_sb=0x20``、
       ``hf_diq_nt=0x40``、``hf_diq_iv=0x80``。
    """
    if isinstance(value, bool):
        dpi = DoublePointValue.ON if value else DoublePointValue.OFF
    elif isinstance(value, int) and 0 <= value <= 3:
        dpi = DoublePointValue(value)
    else:
        raise AsduEncodingError(f"双点值必须是 0..3/bool，实际得到 {value!r}")
    if not 0 <= quality <= 0xFF:
        raise AsduEncodingError(f"DIQ 品质位越界: {quality} (应在 0..255)")
    # bit2-3 为保留位，必须为 0
    if quality & 0x0C:
        raise AsduEncodingError(
            f"DIQ 保留位 (bit2-3) 必须为 0，实际得到 {quality:#04x}"
        )
    return bytes([int(dpi) | (quality & 0xF0)])


def _decode_double_point(raw: int) -> Dict[str, Any]:
    """解码双点信息 DIQ。"""
    return {
        "value": raw & 0x03,
        "blocked": bool(raw & 0x10),
        "substituted": bool(raw & 0x20),
        "not_topical": bool(raw & 0x40),
        "invalid": bool(raw & 0x80),
    }


def _encode_integrated_total(value: Any, quality: int = 0) -> bytes:
    """编码累计量 BCR（5 字节）：4 字节小端计数器 + 1 字节顺序号/标志。

    IEC 60870-5-101 §7.3.8：Binary Counter Reading = 4 字节 LSB counter
    + 1 字节（bit0-4 = SQ/序号, bit5 = CY, bit6 = CA, bit7 = IV）。

    Wireshark dissector 的字段掩码与之对应：
    ``hf_bcr_sq=0x1F``、``hf_bcr_cy=0x20``、``hf_bcr_ca=0x40``、
    ``hf_bcr_iv=0x80``。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise AsduEncodingError(f"累计量必须是整数，实际得到 {value!r}")
    if not 0 <= value <= 0xFFFFFFFF:
        raise AsduEncodingError(f"累计量越界: {value} (应在 0..4294967295)")
    if not 0 <= quality <= 0xFF:
        raise AsduEncodingError(f"BCR 标志位越界: {quality} (应在 0..255)")
    return struct.pack("<I", value) + bytes([quality])


def _decode_integrated_total(data: bytes) -> Dict[str, Any]:
    """解码累计量 BCR。"""
    counter = struct.unpack("<I", data[:4])[0]
    flags = data[4]
    return {
        "value": counter,
        "sequence": flags & 0x1F,
        "carry": bool(flags & 0x20),
        "counter_adjusted": bool(flags & 0x40),
        "invalid": bool(flags & 0x80),
    }


def _encode_command_quality(quality: int) -> bytes:
    """编码命令品质限定词 QL（1 字节）。

    bit0-6 = QL，bit7 = S/E（选择/执行）。
    """
    if not 0 <= quality <= 0x7F:
        raise AsduEncodingError(f"QL 越界: {quality} (应在 0..127)")
    return bytes([quality])


def _encode_setpoint_quality(quality: int) -> bytes:
    """编码设定值命令品质限定词 QLS（1 字节）。

    bit0-6 = QL，bit7 = S/E。
    """
    if not 0 <= quality <= 0x7F:
        raise AsduEncodingError(f"QLS 越界: {quality} (应在 0..127)")
    return bytes([quality])


def _encode_qoi(qoi: int) -> bytes:
    """编码召唤限定词 QOI（1 字节）。

    IEC 60870-5-101 §7.2.6.22：总召唤命令 (C_IC_NA_1) 的元素数据区是
    **1 字节 QOI**，位于 IOA 之后。

    常用取值（Wireshark dissector 的 ``qoi_r_types`` 表）::

        20 = 总召唤 (Station interrogation, global)
        21..36 = 第 1..16 组召唤
        37..52 = 总计数量召唤 (counter)
    """
    if not 0 <= qoi <= 0xFF:
        raise AsduEncodingError(f"QOI 越界: {qoi} (应在 0..255)")
    return bytes([qoi])


# ---------------------------------------------------------------------------
# 各 TypeID 的元素编码分派
# ---------------------------------------------------------------------------


def _encode_element(type_id: int, value: Any, quality: int,
                    allow_out_of_range: bool = False) -> bytes:
    """按 TypeID 编码元素数据区。

    Args:
        type_id: ASDU 类型标识。
        value: 业务值。
        quality: 品质描述符 / 命令限定词。
        allow_out_of_range: 是否允许越界值（截断编码，用于构造协议异常样本）。
    """
    if type_id == TypeID.M_SP_NA_1:
        return _encode_single_point(value, quality)
    if type_id == TypeID.M_DP_NA_1:
        return _encode_double_point(value, quality)
    if type_id == TypeID.M_ME_NA_1:
        return _encode_normalized_value(value, allow_out_of_range) + _encode_quality(quality)
    if type_id == TypeID.M_ME_NB_1:
        return _encode_scaled_value(value, allow_out_of_range) + _encode_quality(quality)
    if type_id == TypeID.M_ME_NC_1:
        return _encode_short_float(value) + _encode_quality(quality)
    if type_id == TypeID.M_IT_NA_1:
        return _encode_integrated_total(value, quality)
    if type_id == TypeID.C_SC_NA_1:
        # SCO: bit0 = SCS(ON/OFF), bit1 保留, bit2-6 = QU(QL), bit7 = S/E
        # 依据 Wireshark dissector 的字段掩码：
        #   hf_sco_on = 0x01, hf_sco_qu = 0x7C, hf_sco_se = 0x80
        if isinstance(value, bool):
            on_off = 1 if value else 0
        elif isinstance(value, int) and value in (0, 1):
            on_off = value
        else:
            raise AsduEncodingError(f"单命令值必须是 0/1/bool，实际得到 {value!r}")
        ql = quality if quality else 0
        if not 0 <= ql <= 0x1F:
            raise AsduEncodingError(f"单命令 QL 越界: {ql} (应在 0..31)")
        return bytes([on_off | (ql << 2)])
    if type_id == TypeID.C_DC_NA_1:
        # DCO: bit0-1 = DCS, bit2-6 = QU(QL), bit7 = S/E
        # 依据 Wireshark dissector 的字段掩码：
        #   hf_dco_on = 0x03, hf_dco_qu = 0x7C, hf_dco_se = 0x80
        if isinstance(value, bool):
            dcs = 2 if value else 1
        elif isinstance(value, int) and value in (0, 1, 2):
            dcs = value
        else:
            raise AsduEncodingError(f"双命令值必须是 0/1/2/bool，实际得到 {value!r}")
        ql = quality if quality else 0
        if not 0 <= ql <= 0x1F:
            raise AsduEncodingError(f"双命令 QL 越界: {ql} (应在 0..31)")
        return bytes([dcs | (ql << 2)])
    if type_id in (TypeID.C_SE_NA_1,):
        return _encode_normalized_value(value, allow_out_of_range) + _encode_setpoint_quality(quality)
    if type_id in (TypeID.C_SE_NB_1,):
        return _encode_scaled_value(value, allow_out_of_range) + _encode_setpoint_quality(quality)
    if type_id == TypeID.C_IC_NA_1:
        # 总召唤命令：元素数据区含 1 字节 QOI（限定词）。
        # 依据 Wireshark dissector：``case C_IC_NA_1: get_QOI(tvb, &offset, ...)``
        # —— QOI 位于 IOA **之后**的独立 1 字节，而不是 COT 的低 6 位。
        return _encode_qoi(quality)
    raise AsduEncodingError(_unsupported_message(type_id))


def _unsupported_message(type_id: int) -> str:
    """生成明确的「不支持」错误信息。"""
    if type_id in UNSUPPORTED_TYPE_IDS:
        return (
            f"TypeID {type_id} ({UNSUPPORTED_TYPE_IDS[type_id]}) 已登记但**尚未实现**，"
            f"本模块不会为其生成任何字节。"
        )
    if type_id in SUPPORTED_TYPE_IDS:
        return f"TypeID {type_id} 已实现，但当前代码路径未覆盖该类型。"
    return (
        f"TypeID {type_id} 不是本模块支持的类型。"
        f"已实现类型: {sorted(SUPPORTED_TYPE_IDS)}"
    )


def _decode_element(type_id: int, data: bytes) -> Dict[str, Any]:
    """按 TypeID 解码元素数据区。"""
    if type_id == TypeID.M_SP_NA_1:
        return _decode_single_point(data[0])
    if type_id == TypeID.M_DP_NA_1:
        return _decode_double_point(data[0])
    if type_id == TypeID.M_ME_NA_1:
        raw = struct.unpack("<h", data[:2])[0]
        return {"value": _decode_normalized_value(raw), "quality": data[2]}
    if type_id == TypeID.M_ME_NB_1:
        raw = struct.unpack("<h", data[:2])[0]
        return {"value": raw, "quality": data[2]}
    if type_id == TypeID.M_ME_NC_1:
        return {"value": struct.unpack("<f", data[:4])[0], "quality": data[4]}
    if type_id == TypeID.M_IT_NA_1:
        return _decode_integrated_total(data[:5])
    if type_id == TypeID.C_SC_NA_1:
        raw = data[0]
        # SCO: bit0 = SCS, bit1 保留, bit2-6 = QU(QL), bit7 = S/E
        return {"value": raw & 0x01, "ql": (raw >> 2) & 0x1F,
                "se": bool(raw & 0x80)}
    if type_id == TypeID.C_DC_NA_1:
        raw = data[0]
        # DCO: bit0-1 = DCS, bit2-6 = QU(QL), bit7 = S/E
        return {"value": raw & 0x03, "ql": (raw >> 2) & 0x1F,
                "se": bool(raw & 0x80)}
    if type_id == TypeID.C_SE_NA_1:
        raw = struct.unpack("<h", data[:2])[0]
        return {"value": _decode_normalized_value(raw), "qls": data[2] & 0x7F,
                "se": bool(data[2] & 0x80)}
    if type_id == TypeID.C_SE_NB_1:
        raw = struct.unpack("<h", data[:2])[0]
        return {"value": raw, "qls": data[2] & 0x7F, "se": bool(data[2] & 0x80)}
    if type_id == TypeID.C_IC_NA_1:
        # 总召唤命令：1 字节 QOI（限定词）
        return {"qoi": data[0]}
    raise AsduEncodingError(_unsupported_message(type_id))


# ---------------------------------------------------------------------------
# ASDU 头编码
# ---------------------------------------------------------------------------


def encode_asdu(event: AsduEvent, allow_out_of_range: bool = False) -> bytes:
    """把 ASDU 事件编码为字节序列。

    编码顺序严格遵循 IEC 60870-5-104：
    TypeID → VSQ → COT → OA → CA → IOA → 元素数据区。

    Args:
        event: ASDU 事件。
        allow_out_of_range: ``True`` 时允许越界的**数值型业务值**，
            按协议位宽截断后编码（用于构造协议异常型攻击样本）。
            注意：越界的 IOA / CA 仍然会被拒绝，因为它们会破坏 ASDU
            的结构边界，无法安全地表达为「协议字节」。

    Raises:
        AsduEncodingError: 字段越界、TypeID 未实现等情况。
    """
    if not 0 <= event.type_id <= 255:
        raise AsduEncodingError(f"TypeID 越界: {event.type_id}")
    if event.type_id not in SUPPORTED_TYPE_IDS:
        raise AsduEncodingError(_unsupported_message(event.type_id))
    if not 0 <= event.cot <= 63:
        raise AsduEncodingError(f"COT 原因码越界: {event.cot} (应在 0..63)")
    # CA / IOA 的越界值在非严格模式下按线路位宽截断后编码。
    # **不修改** ``event`` 本身——原始场景 JSON 仍保留越界值，
    # 以便「结构化意图」与「线路字节」的差异可以被评估器发现。
    ca = event.ca
    if not 0 <= ca <= 0xFFFF:
        if not allow_out_of_range:
            raise AsduEncodingError(f"CA 越界: {ca} (应在 0..65535)")
        ca &= 0xFFFF
    ioa = event.ioa
    if not 0 <= ioa <= 0xFFFFFF:
        if not allow_out_of_range:
            raise AsduEncodingError(f"IOA 越界: {ioa} (应在 0..16777215)")
        ioa &= 0xFFFFFF
    if not 0 <= event.num_objects <= 255:
        raise AsduEncodingError(f"对象数越界: {event.num_objects} (应在 0..255)")
    if not 0 <= event.originator <= 255:
        raise AsduEncodingError(f"OA 越界: {event.originator} (应在 0..255)")

    # TypeID
    out = bytearray([event.type_id])

    # VSQ: bit7 = SQ, bit0-6 = 对象个数
    vsq = (0x80 if event.sq else 0x00) | (event.num_objects & 0x7F)
    out.append(vsq)

    # COT: bit0-5 原因码, bit6 NEGA, bit7 TEST
    cot_byte = event.cot & 0x3F
    if event.negated:
        cot_byte |= int(CotFlags.NEGA)
    if event.test:
        cot_byte |= int(CotFlags.TEST)
    out.append(cot_byte)

    # OA (Originator Address) —— IEC104 的 I 帧必须携带
    out.append(event.originator & 0xFF)

    # CA (Common Address) —— IEC104 固定 2 字节小端
    out += struct.pack("<H", ca)

    # IOA (Information Object Address) —— IEC104 固定 3 字节小端
    out += struct.pack("<I", ioa)[:IEC104_IOA_LEN]

    # 元素数据区
    out += _encode_element(event.type_id, event.value, event.quality, allow_out_of_range)

    return bytes(out)


@dataclass
class ParsedAsdu:
    """ASDU 解析结果。"""

    type_id: int
    sq: bool
    num_objects: int
    cot: int
    negated: bool
    test: bool
    originator: int
    ca: int
    ioa: int
    elements: Dict[str, Any]
    #: 解析过程中的告警（例如使用了未实现的 TypeID）。
    warnings: List[str]


def parse_asdu(data: bytes) -> ParsedAsdu:
    """解析 ASDU 字节序列（反向解码）。

    对未实现的 TypeID，会尽可能解析公共头字段，并在 ``warnings`` 中说明
    元素数据区无法解码——**不猜测**元素含义。
    """
    if len(data) < 6 + IEC104_IOA_LEN:
        raise AsduEncodingError(
            f"ASDU 长度不足: {len(data)} 字节，至少需要 {6 + IEC104_IOA_LEN} 字节"
        )

    type_id = data[0]
    vsq = data[1]
    sq = bool(vsq & 0x80)
    num_objects = vsq & 0x7F
    cot_byte = data[2]
    cot = cot_byte & 0x3F
    negated = bool(cot_byte & int(CotFlags.NEGA))
    test = bool(cot_byte & int(CotFlags.TEST))
    originator = data[3]
    ca = struct.unpack("<H", data[4:6])[0]
    # IOA 在 IEC104 中固定 3 字节小端：补一个 0 字节后按 4 字节小端解析。
    ioa = struct.unpack("<I", data[6:9] + b"\x00")[0] & 0xFFFFFF

    warnings: List[str] = []
    body = data[9:]
    elements: Dict[str, Any] = {}
    if type_id in SUPPORTED_TYPE_IDS:
        try:
            elements = _decode_element(type_id, body)
        except (AsduEncodingError, struct.error, IndexError) as exc:
            warnings.append(f"元素数据区解码失败: {exc}")
    else:
        warnings.append(_unsupported_message(type_id))

    return ParsedAsdu(
        type_id=type_id,
        sq=sq,
        num_objects=num_objects,
        cot=cot,
        negated=negated,
        test=test,
        originator=originator,
        ca=ca,
        ioa=ioa,
        elements=elements,
        warnings=warnings,
    )


def asdu_element_length(type_id: int) -> int:
    """返回指定 TypeID 的元素数据区长度（字节）。

    依据 Wireshark dissector 的 ``asdu_length`` 表。
    """
    lengths: Dict[int, int] = {
        TypeID.M_SP_NA_1: 1,
        TypeID.M_DP_NA_1: 1,
        TypeID.M_ME_NA_1: 3,
        TypeID.M_ME_NB_1: 3,
        TypeID.M_ME_NC_1: 5,
        TypeID.M_IT_NA_1: 5,
        TypeID.C_SC_NA_1: 1,
        TypeID.C_DC_NA_1: 1,
        TypeID.C_SE_NA_1: 3,
        TypeID.C_SE_NB_1:  3,
        TypeID.C_IC_NA_1: 1,
    }
    if type_id not in lengths:
        raise AsduEncodingError(_unsupported_message(type_id))
    return lengths[type_id]
