"""IEC 60870-5-104 APDU 编码器与解析器。

APDU 结构（IEC 60870-5-104 §5）::

    +--------+--------+------------------+------------------+
    |  0x68  | APDULen|  控制域 (4 字节)  |      ASDU        |
    | 1 byte | 1 byte |                  |   (仅 I 帧)      |
    +--------+--------+------------------+------------------+

``APDULen`` = 4（控制域长度）+ ASDU 长度；取值范围 4..253。

控制域布局（按小端 32 位整数 ``ctrl`` 解释）：

===========  ==========================================  ==================
位           含义                                        适用帧型
===========  ==========================================  ==================
bit 0        帧类型最低位（I=0, S=1, U=3）              全部
bit 1        帧类型次低位                                 全部
bit 2..7     U 帧功能码                                  U 帧
bit 1..15    N(S) 发送序号（15 位）                       I 帧
bit 17..31   N(R) 接收序号（15 位）                       I 帧 / S 帧
===========  ==========================================  ==================

上述位布局与 Wireshark dissector 的掩码一致：
``hf_apcitx`` = 0x0000FFFE（低 15 位为 N(S)），
``hf_apcirx`` = 0xFFFE0000（高 15 位为 N(R)），
``hf_apciutype`` = 0x000000FC（bit2..7 为 U 功能码）。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .constants import (
    APCI_LEN,
    APCI_START,
    APDU_LENGTH_FIELD_COVERAGE,
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    ApduType,
    N_SEQ_MODULO,
    U_FRAME_TEST_BIT,
    UFrameFunction,
)
from .schema import AsduEvent, ControlFunctionEvent, SupervisoryEvent


class ApduEncodingError(ValueError):
    """APDU 编码失败。"""


@dataclass
class ParsedApdu:
    """APDU 解析结果。"""

    apdu_type: ApduType
    #: I 帧的 N(S)；S/U 帧为 None。
    n_s: Optional[int]
    #: I/S 帧的 N(R)；U 帧为 None。
    n_r: Optional[int]
    #: U 帧的功能码；I/S 帧为 None。
    u_function: Optional[int]
    #: I 帧携带的 ASDU 原始字节（不含 APCI）。
    asdu_bytes: bytes
    #: APDU 长度字段声明的长度。
    declared_length: int
    #: 实际解析出的 APDU 总长度（含 0x68 与长度字段）。
    total_length: int
    #: 解析告警。
    warnings: List[str]
    #: U 帧的 TEST 位（控制域第 2 字节最高位）；非 U 帧为 False。
    u_test: bool = False


# ---------------------------------------------------------------------------
# 控制域打包 / 解包
# ---------------------------------------------------------------------------


def _pack_control(
    apdu_type: ApduType,
    n_s: Optional[int] = None,
    n_r: Optional[int] = None,
    u_function: Optional[int] = None,
    test: bool = False,
) -> bytes:
    """打包 4 字节控制域。

    Args:
        apdu_type: 帧类型。
        n_s: N(S)（I 帧）。
        n_r: N(R)（I/S 帧）。
        u_function: U 帧功能码（bit2..bit7）。
        test: U 帧的 TEST 位。IEC 60870-5-104 §5.2 表 5 规定该位位于
            控制域**第 2 字节的最高位**（即 32 位小端整数的 bit15），
            **不属于**功能码字段。
    """
    ctrl = 0
    ctrl |= int(apdu_type) & 0x03

    if apdu_type == ApduType.I:
        if n_s is None or n_r is None:
            raise ApduEncodingError("I 帧必须同时提供 N(S) 与 N(R)")
        if not 0 <= n_s < N_SEQ_MODULO:
            raise ApduEncodingError(f"N(S) 越界: {n_s} (应在 0..{N_SEQ_MODULO - 1})")
        if not 0 <= n_r < N_SEQ_MODULO:
            raise ApduEncodingError(f"N(R) 越界: {n_r} (应在 0..{N_SEQ_MODULO - 1})")
        ctrl |= (n_s & 0x7FFF) << 1
        ctrl |= (n_r & 0x7FFF) << 17
    elif apdu_type == ApduType.S:
        if n_r is None:
            raise ApduEncodingError("S 帧必须提供 N(R)")
        if not 0 <= n_r < N_SEQ_MODULO:
            raise ApduEncodingError(f"N(R) 越界: {n_r} (应在 0..{N_SEQ_MODULO - 1})")
        ctrl |= (n_r & 0x7FFF) << 17
    else:  # ApduType.U
        if u_function is None:
            raise ApduEncodingError("U 帧必须提供功能码")
        if not 0 <= u_function <= 0x3F:
            raise ApduEncodingError(f"U 功能码越界: {u_function} (应在 0..63)")
        ctrl |= (u_function & 0x3F) << 2
        if test:
            # TEST 位位于控制域第 2 字节的最高位（小端 32 位整数的 bit15）
            ctrl |= U_FRAME_TEST_BIT

    return struct.pack("<I", ctrl & 0xFFFFFFFF)


def _unpack_control(
    ctrl_bytes: bytes,
) -> Tuple[int, Optional[int], Optional[int], Optional[int]]:
    """解包 4 字节控制域。

    Returns:
        ``(apdu_type, n_s, n_r, u_function)``。

    .. note::
       U 帧的 TEST 位（控制域第 2 字节最高位 / 32 位小端整数的 bit15）
       不属于功能码字段，因此在解包时被屏蔽掉；如需读取 TEST 位请使用
       :func:`u_frame_test_bit`。
    """
    ctrl = struct.unpack("<I", ctrl_bytes)[0]
    low = ctrl & 0x01
    if low == 0:
        apdu_type = ApduType.I
    else:
        apdu_type = ApduType(ctrl & 0x03)

    if apdu_type == ApduType.I:
        n_s = (ctrl >> 1) & 0x7FFF
        n_r = (ctrl >> 17) & 0x7FFF
        return apdu_type, n_s, n_r, None
    if apdu_type == ApduType.S:
        n_r = (ctrl >> 17) & 0x7FFF
        return apdu_type, None, n_r, None
    u_function = (ctrl >> 2) & 0x3F
    return apdu_type, None, None, u_function


def u_frame_test_bit(ctrl_bytes: bytes) -> bool:
    """从 4 字节控制域中读取 U 帧的 TEST 位。

    IEC 60870-5-104 §5.2 表 5：TEST 位位于控制域第 2 字节的最高位，
    即 32 位小端整数的 bit15。
    """
    ctrl = struct.unpack("<I", ctrl_bytes)[0]
    return bool(ctrl & U_FRAME_TEST_BIT)


# ---------------------------------------------------------------------------
# APDU 编码
# ---------------------------------------------------------------------------


def encode_i_frame(n_s: int, n_r: int, asdu_bytes: bytes) -> bytes:
    """编码 I 帧（信息传输格式）。

    Args:
        n_s: 发送序号 N(S)。
        n_r: 接收序号 N(R)。
        asdu_bytes: 已编码的 ASDU 字节。
    """
    if not asdu_bytes:
        raise ApduEncodingError("I 帧必须携带 ASDU")
    length = APDU_LENGTH_FIELD_COVERAGE + len(asdu_bytes)
    if not APDU_MIN_LEN <= length <= APDU_MAX_LEN:
        raise ApduEncodingError(
            f"APDU 长度 {length} 越界（应在 {APDU_MIN_LEN}..{APDU_MAX_LEN}）"
        )
    return (
        bytes([APCI_START, length])
        + _pack_control(ApduType.I, n_s=n_s, n_r=n_r)
        + asdu_bytes
    )


def encode_s_frame(n_r: int) -> bytes:
    """编码 S 帧（监视格式），仅含 N(R)。"""
    return bytes([APCI_START, APDU_LENGTH_FIELD_COVERAGE]) + _pack_control(
        ApduType.S, n_r=n_r
    )


def encode_u_frame(function: int, test: bool = False) -> bytes:
    """编码 U 帧（未编号控制格式）。

    Args:
        function: U 帧功能码，见 :class:`~iec104_generation.constants.UFrameFunction`。
        test: 是否置 TEST 位。IEC 60870-5-104 §5.2 表 5 规定该位位于控制域
            第 2 字节的最高位（小端 32 位整数的 bit15），**不属于**功能码。

    控制域第 1 字节的规范取值（IEC 60870-5-104 表 5）::

        STARTDT act = 0x07    STARTDT con = 0x0B
        STOPDT  act = 0x13    STOPDT  con = 0x23
        TESTFR  act = 0x43    TESTFR  con = 0x83
    """
    if not 0 <= function <= 0x3F:
        raise ApduEncodingError(f"U 功能码越界: {function} (应在 0..63)")
    return bytes([APCI_START, APDU_LENGTH_FIELD_COVERAGE]) + _pack_control(
        ApduType.U, u_function=function, test=test
    )


def encode_asdu_i_frame(n_s: int, n_r: int, event: AsduEvent) -> bytes:
    """把 ASDU 事件编码为 I 帧。"""
    from .asdu_encoder import encode_asdu

    return encode_i_frame(n_s, n_r, encode_asdu(event))


def encode_supervisory_frame(event: SupervisoryEvent) -> bytes:
    """把 S 帧事件编码为字节。"""
    return encode_s_frame(event.n_r)


def encode_control_function_frame(event: ControlFunctionEvent) -> bytes:
    """把 U 帧事件编码为字节。"""
    return encode_u_frame(event.function, event.test)


# ---------------------------------------------------------------------------
# APDU 解析
# ---------------------------------------------------------------------------


def parse_apdu(data: bytes, offset: int = 0) -> ParsedApdu:
    """从字节流中解析一个 APDU（自动跳过起始标识前的噪声）。

    Raises:
        ApduEncodingError: 找不到起始标识、长度字段非法或数据不足。
    """
    warnings: List[str] = []

    # 查找 0x68 起始标识
    start = -1
    for i in range(offset, len(data)):
        if data[i] == APCI_START:
            start = i
            break
    if start < 0:
        raise ApduEncodingError(
            f"未找到 APCI 起始标识 0x{APCI_START:02X}（在 {offset} 之后）"
        )
    if start > offset:
        warnings.append(f"跳过 {start - offset} 字节噪声数据")

    if len(data) < start + APCI_LEN:
        raise ApduEncodingError(
            f"APCI 数据不足: 需要至少 {APCI_LEN} 字节，"
            f"实际 {len(data) - start} 字节"
        )

    declared_length = data[start + 1]
    if declared_length < APDU_MIN_LEN:
        raise ApduEncodingError(
            f"APDU 长度字段 {declared_length} 小于最小值 {APDU_MIN_LEN}"
        )
    if declared_length > APDU_MAX_LEN:
        raise ApduEncodingError(
            f"APDU 长度字段 {declared_length} 超过最大值 {APDU_MAX_LEN}"
        )

    ctrl_bytes = data[start + 2 : start + APCI_LEN]
    apdu_type, n_s, n_r, u_function = _unpack_control(ctrl_bytes)

    asdu_bytes = b""
    if apdu_type == ApduType.I:
        asdu_len = declared_length - APDU_LENGTH_FIELD_COVERAGE
        asdu_start = start + APCI_LEN
        asdu_bytes = data[asdu_start : asdu_start + asdu_len]
        if len(asdu_bytes) < asdu_len:
            warnings.append(
                f"ASDU 数据不足: 声明 {asdu_len} 字节，实际 {len(asdu_bytes)} 字节"
            )

    total_length = APCI_LEN + (declared_length - APDU_LENGTH_FIELD_COVERAGE)

    return ParsedApdu(
        apdu_type=apdu_type,
        n_s=n_s,
        n_r=n_r,
        u_function=u_function,
        u_test=u_frame_test_bit(ctrl_bytes) if apdu_type == ApduType.U else False,
        asdu_bytes=asdu_bytes,
        declared_length=declared_length,
        total_length=total_length,
        warnings=warnings,
    )


def u_function_name(value: Optional[int]) -> str:
    """把 U 帧功能码转成可读名称。"""
    if value is None:
        return "N/A"
    try:
        return UFrameFunction(value & 0x3F).name
    except ValueError:
        return f"UNKNOWN(0x{value:02X})"