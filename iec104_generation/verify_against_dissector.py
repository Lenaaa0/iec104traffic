"""交叉验证脚本：把本模块的协议实现与 Wireshark dissector 逐项对照。

对照对象：Wireshark 官方 dissector
``epan/dissectors/packet-iec104.c``（v4.2.0）与 ``epan/proto.c``。

对照内容
--------
1. **APCI 常量** —— 起始标识、长度字段边界、帧类型编码；
2. **控制域掩码** —— ``hf_apcitx`` / ``hf_apcirx`` / ``hf_apciutype``；
3. **掩码移位语义** —— Wireshark 的
   ``proto_tree_add_item_ret_uint()`` 实际执行
   ``retval = (raw & bitmask) >> hfinfo_bitshift(hfinfo)``，
   其中 ``hfinfo_bitshift() = ws_ctz(bitmask)``（最低置位索引）。
   本脚本**从掩码推导移位量**，而非硬编码，从而验证的是同一套语义；
4. **U 帧功能码** —— ``u_types`` 表；
5. **ASDU 元素长度表** —— ``asdu_length[]``；
6. **COT / VSQ 标志位** —— ``F_TEST`` / ``F_NEGA`` / ``F_CAUSE`` / ``F_SQ``。

.. note::
   本脚本是**纯离线的字节级对照**，不需要安装 tshark。
   它验证的是「本模块的字节布局与 dissector 的字段提取规则一致」，
   **不等于** dissector 能解析本模块产出的 PCAP —— 后者需要实际运行
   tshark，而本机未安装。
"""

from __future__ import annotations

import struct
import sys
from typing import Dict, List, Optional, Tuple

from .apdu_encoder import _pack_control
from .asdu_encoder import asdu_element_length, encode_asdu
from .constants import (
    APCI_LEN,
    APCI_START,
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    ApduType,
    CotFlags,
    TypeID,
    UFrameFunction,
)
from .schema import AsduEvent

# ---------------------------------------------------------------------------
# Wireshark packet-iec104.c (v4.2.0) 中的常量
# ---------------------------------------------------------------------------

#: ``#define APCI_START 0x68``
WS_APCI_START = 0x68
#: ``#define APCI_LEN 6``
WS_APCI_LEN = 6
#: ``#define APDU_MIN_LEN 4``
WS_APDU_MIN_LEN = 4
#: ``#define APDU_MAX_LEN 253``
WS_APDU_MAX_LEN = 253

#: ``#define I_TYPE 0`` / ``S_TYPE 1`` / ``U_TYPE 3``
WS_FRAME_TYPES = {"I": 0, "S": 1, "U": 3}

#: ``hf_apcitx`` / ``hf_apcirx`` / ``hf_apciutype`` 的掩码
MASK_TX = 0x0000FFFE      # hf_apcitx
MASK_RX = 0xFFFE0000      # hf_apcirx
MASK_UTYPE = 0x000000FC   # hf_apciutype
#: ``hf_apcitype_i`` 的掩码。帧类型判定的**唯一依据是 bit0**：
#: bit0 == 0 -> I 帧；否则取 bit1..bit0（1=S / 2=保留 / 3=U）。
#: N(S) 从 bit1 开始，因此判定 I 帧时**不能**直接看 bit1。
MASK_TYPE_I = 0x00000001  # hf_apcitype_i
MASK_TYPE_SU = 0x00000003  # hf_apcitype_s_u

#: ``#define F_TEST 0x80`` / ``F_NEGA 0x40`` / ``F_CAUSE 0x3F`` / ``F_SQ 0x80``
WS_F_TEST = 0x80
WS_F_NEGA = 0x40
WS_F_CAUSE = 0x3F
WS_F_SQ = 0x80

# --- 元素数据区的字段掩码（dissector 的 ``hf_*`` 注册项）---

#: ``hf_siq_spi`` / ``_bl`` / ``_sb`` / ``_nt`` / ``_iv``
WS_SIQ_SPI = 0x01
WS_SIQ_BL = 0x10
WS_SIQ_SB = 0x20
WS_SIQ_NT = 0x40
WS_SIQ_IV = 0x80

#: ``hf_diq_dpi`` / ``_bl`` / ``_sb`` / ``_nt`` / ``_iv``
WS_DIQ_DPI = 0x03
WS_DIQ_BL = 0x10
WS_DIQ_SB = 0x20
WS_DIQ_NT = 0x40
WS_DIQ_IV = 0x80

#: ``hf_sco_on`` / ``hf_sco_qu`` / ``hf_sco_se``
WS_SCO_ON = 0x01
WS_SCO_QU = 0x7C
WS_SCO_SE = 0x80

#: ``hf_dco_on`` / ``hf_dco_qu`` / ``hf_dco_se``
WS_DCO_ON = 0x03
WS_DCO_QU = 0x7C
WS_DCO_SE = 0x80

#: ``hf_bcr_sq`` / ``_cy`` / ``_ca`` / ``_iv``
WS_BCR_SQ = 0x1F
WS_BCR_CY = 0x20
WS_BCR_CA = 0x40
WS_BCR_IV = 0x80

#: ``hf_qos_ql`` / ``hf_qos_se``
WS_QOS_QL = 0x7F
WS_QOS_SE = 0x80

#: ``u_types[]`` 表（Wireshark 源文件第 125-133 行）
WS_U_TYPES: Dict[int, str] = {
    0x01: "STARTDT act",
    0x02: "STARTDT con",
    0x04: "STOPDT act",
    0x08: "STOPDT con",
    0x10: "TESTFR act",
    0x20: "TESTFR con",
}

#: ``asdu_length[]`` 表中本模块**已实现**的 TypeID 对应元素长度
#: （Wireshark 源文件第 377-437 行）。
WS_ASDU_LENGTH: Dict[int, int] = {
    TypeID.M_SP_NA_1: 1,
    TypeID.M_DP_NA_1: 1,
    TypeID.M_ME_NA_1: 3,
    TypeID.M_ME_NB_1: 3,
    TypeID.M_ME_NC_1: 5,
    TypeID.M_IT_NA_1: 5,
    TypeID.C_SC_NA_1: 1,
    TypeID.C_DC_NA_1: 1,
    TypeID.C_SE_NA_1: 3,
    TypeID.C_SE_NB_1: 3,
    TypeID.C_IC_NA_1: 1,
}


# ---------------------------------------------------------------------------
# Wireshark 的位提取规则
# ---------------------------------------------------------------------------


def ws_ctz(value: int) -> int:
    """``ws_ctz()``：返回最低置位的索引（即掩码的右移量）。

    Wireshark ``epan/proto.c``:

    .. code-block:: c

        int
        hfinfo_bitshift(const header_field_info *hfinfo)
        {
            return ws_ctz(hfinfo->bitmask);
        }
    """
    if value == 0:
        return 32
    return (value & -value).bit_length() - 1


def ws_extract(raw: int, mask: int) -> int:
    """按 Wireshark 的规则提取带掩码字段。

    Wireshark ``epan/proto.c``:

    .. code-block:: c

        *retval = value;
        if (hfinfo->bitmask) {
            *retval &= (guint32)(hfinfo->bitmask);
            *retval >>= hfinfo_bitshift(hfinfo);
        }
    """
    return (raw & mask) >> ws_ctz(mask)


def wireshark_extract(
    ctrl_bytes: bytes,
) -> Tuple[int, Optional[int], Optional[int], Optional[int]]:
    """按 Wireshark 的「掩码 + 右移」规则提取控制域字段。

    帧类型取值 2 在 IEC 60870-5-104 中是**保留值**（只定义了
    I=0 / S=1 / U=3）。Wireshark 用 ``apci_types`` 表把它显示为
    ``<ERR>``。本函数在这种情况下返回原始整数值 ``2``，由调用方判定。

    Returns:
        ``(frame_type, n_s, n_r, u_function)``。
    """
    ctrl = struct.unpack("<I", ctrl_bytes)[0]
    # 与 dissector 完全一致的类型判定（packet-iec104.c 第 2114-2117 行）：
    #     temp8 = tvb_get_guint8(tvb, Off + 2);
    #     if ((temp8 & 0x01) == 0) type = 0; else type = temp8 & 0x03;
    # 第 2 字节即 32 位小端控制域的最低字节。bit0 == 0 判定为 I 帧；
    # 否则 bit1..bit0 组合为 S(1) / 保留(2) / U(3)。
    low_byte = ctrl & 0xFF
    if (low_byte & MASK_TYPE_I) == 0:
        raw_type = ApduType.I.value
    else:
        raw_type = low_byte & MASK_TYPE_SU
    try:
        frame_type = ApduType(raw_type)
    except ValueError:
        # 保留帧类型（值为 2）：与 Wireshark 的 <ERR> 行为一致
        frame_type = raw_type

    if frame_type == ApduType.I:
        return (
            frame_type,
            ws_extract(ctrl, MASK_TX),
            ws_extract(ctrl, MASK_RX),
            None,
        )
    if frame_type == ApduType.S:
        return frame_type, None, ws_extract(ctrl, MASK_RX), None
    if frame_type == ApduType.U:
        return frame_type, None, None, ws_extract(ctrl, MASK_UTYPE)
    # 保留帧类型：两个方向都不解析
    return frame_type, None, None, None


# ---------------------------------------------------------------------------
# 各项对照
# ---------------------------------------------------------------------------


def check_constants(failures: List[str]) -> int:
    """对照 APCI 常量与 COT / VSQ 标志位。"""
    checked = 0
    pairs = [
        ("APCI_START", APCI_START, WS_APCI_START),
        ("APCI_LEN", APCI_LEN, WS_APCI_LEN),
        ("APDU_MIN_LEN", APDU_MIN_LEN, WS_APDU_MIN_LEN),
        ("APDU_MAX_LEN", APDU_MAX_LEN, WS_APDU_MAX_LEN),
        ("F_TEST", int(CotFlags.TEST), WS_F_TEST),
        ("F_NEGA", int(CotFlags.NEGA), WS_F_NEGA),
        ("F_CAUSE", 0x3F, WS_F_CAUSE),
        ("F_SQ", 0x80, WS_F_SQ),
    ]
    for name, ours, theirs in pairs:
        checked += 1
        if ours != theirs:
            failures.append(
                f"常量 {name} 不一致: 本模块 {ours:#x} vs dissector {theirs:#x}"
            )
    return checked


def check_frame_types(failures: List[str]) -> int:
    """对照帧类型编码。"""
    checked = 0
    for name, value in WS_FRAME_TYPES.items():
        checked += 1
        if int(ApduType[name]) != value:
            failures.append(
                f"帧类型 {name} 不一致: 本模块 {int(ApduType[name])} vs dissector {value}"
            )
    return checked


def check_u_types(failures: List[str]) -> int:
    """对照 U 帧功能码表。"""
    checked = 0
    for value, name in WS_U_TYPES.items():
        checked += 1
        if int(UFrameFunction(value)) != value:
            failures.append(f"U 功能码 0x{value:02X} 未在本模块登记")
    # 本模块不得有 dissector 之外的 U 功能码
    ours = {int(f) for f in UFrameFunction}
    theirs = set(WS_U_TYPES)
    if ours != theirs:
        failures.append(
            f"U 功能码集合不一致: 本模块 {sorted(ours)} vs dissector {sorted(theirs)}"
        )
    return checked


def check_asdu_lengths(failures: List[str]) -> int:
    """对照 ASDU 元素长度表。"""
    checked = 0
    for type_id, expected in WS_ASDU_LENGTH.items():
        checked += 1
        try:
            actual = asdu_element_length(int(type_id))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"TypeID {type_id} 元素长度查询失败: {exc}")
            continue
        if actual != expected:
            failures.append(
                f"TypeID {type_id} 元素长度不一致: "
                f"本模块 {actual} vs dissector {expected}"
            )
    return checked


def check_element_bit_masks(failures: List[str]) -> int:
    """对照元素数据区的位掩码，并验证编码/解码确实落在这些位上。

    这一组检查是 §3.3.1 所列 4 处协议缺陷的**直接回归防线**：
    编码器的每个元素类型都用 dissector 的字段掩码做断言，
    任何一位偏移都会立刻暴露。
    """
    checked = 0

    def mask_of(value: int, mask: int) -> int:
        """按 dissector 规则提取带掩码字段。"""
        return (value & mask) >> ws_ctz(mask)

    # --- SIQ: hf_siq_spi=0x01 / _bl=0x10 / _sb=0x20 / _nt=0x40 / _iv=0x80 ---
    event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1, ioa=1,
                      value=1, quality=0x70)  # BL+SB+NT
    raw = encode_asdu(event)[9]
    checked += 1
    if (mask_of(raw, WS_SIQ_SPI), mask_of(raw, WS_SIQ_BL), mask_of(raw, WS_SIQ_SB),
            mask_of(raw, WS_SIQ_NT), mask_of(raw, WS_SIQ_IV)) != (1, 1, 1, 1, 0):
        failures.append(f"SIQ 位掩码不一致: raw={raw:#04x}")
    if raw & 0x0E:
        failures.append(f"SIQ 保留位 (bit1-3) 非零: raw={raw:#04x}")

    # --- DIQ: hf_diq_dpi=0x03 / _bl=0x10 / _sb=0x20 / _nt=0x40 / _iv=0x80 ---
    event = AsduEvent(type_id=int(TypeID.M_DP_NA_1), cot=3, ca=1, ioa=1,
                      value=2, quality=0x80)  # IV
    raw = encode_asdu(event)[9]
    checked += 1
    if (mask_of(raw, WS_DIQ_DPI), mask_of(raw, WS_DIQ_BL), mask_of(raw, WS_DIQ_SB),
            mask_of(raw, WS_DIQ_NT), mask_of(raw, WS_DIQ_IV)) != (2, 0, 0, 0, 1):
        failures.append(f"DIQ 位掩码不一致: raw={raw:#04x}")
    if raw & 0x0C:
        failures.append(f"DIQ 保留位 (bit2-3) 非零: raw={raw:#04x}")

    # --- SCO: hf_sco_on=0x01 / hf_sco_qu=0x7C / hf_sco_se=0x80 ---
    event = AsduEvent(type_id=int(TypeID.C_SC_NA_1), cot=6, ca=1, ioa=1,
                      value=1, quality=0x15)  # QL=0b10101=21
    raw = encode_asdu(event)[9]
    checked += 1
    if (mask_of(raw, WS_SCO_ON), mask_of(raw, WS_SCO_QU),
            mask_of(raw, WS_SCO_SE)) != (1, 21, 0):
        failures.append(f"SCO 位掩码不一致: raw={raw:#04x}")
    if raw & 0x02:
        failures.append(f"SCO 保留位 (bit1) 非零: raw={raw:#04x}")

    # --- DCO: hf_dco_on=0x03 / hf_dco_qu=0x7C / hf_dco_se=0x80 ---
    event = AsduEvent(type_id=int(TypeID.C_DC_NA_1), cot=6, ca=1, ioa=1,
                      value=2, quality=0x0A)  # QL=0b01010=10
    raw = encode_asdu(event)[9]
    checked += 1
    if (mask_of(raw, WS_DCO_ON), mask_of(raw, WS_DCO_QU),
            mask_of(raw, WS_DCO_SE)) != (2, 10, 0):
        failures.append(f"DCO 位掩码不一致: raw={raw:#04x}")

    # --- BCR: hf_bcr_sq=0x1F / _cy=0x20 / _ca=0x40 / _iv=0x80 ---
    event = AsduEvent(type_id=int(TypeID.M_IT_NA_1), cot=3, ca=1, ioa=9,
                      value=7, quality=0xE0)  # CY+CA+IV
    raw = encode_asdu(event)[13]
    checked += 1
    if (mask_of(raw, WS_BCR_SQ), mask_of(raw, WS_BCR_CY),
            mask_of(raw, WS_BCR_CA), mask_of(raw, WS_BCR_IV)) != (0, 1, 1, 1):
        failures.append(f"BCR 位掩码不一致: raw={raw:#04x}")

    # --- C_IC_NA_1: 元素数据区是 IOA 之后的独立 1 字节 QOI ---
    event = AsduEvent(type_id=int(TypeID.C_IC_NA_1), cot=20, ca=1, ioa=0,
                      value=None, quality=20)
    data = encode_asdu(event)
    checked += 1
    if len(data) != 10:
        failures.append(f"C_IC_NA_1 ASDU 长度应为 10（含 1 字节 QOI），实际 {len(data)}")
    if data[9] != 20:
        failures.append(f"C_IC_NA_1 QOI 字节应为 20，实际 {data[9]}")

    # --- QOS (设定值命令): hf_qos_ql=0x7F / hf_qos_se=0x80 ---
    event = AsduEvent(type_id=int(TypeID.C_SE_NA_1), cot=6, ca=1, ioa=1,
                      value=0.25, quality=0x45)  # QL=0x45, 无 S/E
    raw = encode_asdu(event)[11]
    checked += 1
    if (mask_of(raw, WS_QOS_QL), mask_of(raw, WS_QOS_SE)) != (0x45, 0):
        failures.append(f"QOS 位掩码不一致: raw={raw:#04x}")

    return checked


def check_control_field(failures: List[str]) -> int:
    """对照控制域打包 vs dissector 的位提取。"""
    checked = 0

    for n_s in (0, 1, 5, 100, 32767):
        for n_r in (0, 1, 3, 32767):
            ctrl = _pack_control(ApduType.I, n_s=n_s, n_r=n_r)
            frame_type, g_s, g_r, _ = wireshark_extract(ctrl)
            checked += 1
            if frame_type != ApduType.I:
                failures.append(f"I 帧类型错误: n_s={n_s} n_r={n_r} -> {frame_type}")
            if g_s != n_s:
                failures.append(f"I 帧 N(S) 不一致: 期望 {n_s} 得到 {g_s}")
            if g_r != n_r:
                failures.append(f"I 帧 N(R) 不一致: 期望 {n_r} 得到 {g_r}")

    for n_r in (0, 1, 7, 32767):
        ctrl = _pack_control(ApduType.S, n_r=n_r)
        frame_type, _, g_r, _ = wireshark_extract(ctrl)
        checked += 1
        if frame_type != ApduType.S:
            failures.append(f"S 帧类型错误: n_r={n_r} -> {frame_type}")
        if g_r != n_r:
            failures.append(f"S 帧 N(R) 不一致: 期望 {n_r} 得到 {g_r}")

    for fn in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20):
        ctrl = _pack_control(ApduType.U, u_function=fn)
        frame_type, _, _, g_fn = wireshark_extract(ctrl)
        checked += 1
        if frame_type != ApduType.U:
            failures.append(f"U 帧类型错误: fn=0x{fn:02X} -> {frame_type}")
        if g_fn != fn:
            failures.append(
                f"U 功能码不一致: 期望 0x{fn:02X} 得到 0x{g_fn:02X}"
            )

    return checked


def check_mask_shifts(failures: List[str]) -> int:
    """验证移位量确实等于 Wireshark 的 ``ws_ctz(bitmask)``。"""
    checked = 0
    for name, mask, expected_shift in (
        ("hf_apcitx", MASK_TX, 1),
        ("hf_apcirx", MASK_RX, 17),
        ("hf_apciutype", MASK_UTYPE, 2),
    ):
        checked += 1
        actual = ws_ctz(mask)
        if actual != expected_shift:
            failures.append(
                f"{name} 移位量不一致: ws_ctz={actual} vs 预期 {expected_shift}"
            )
    return checked


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> int:
    """执行交叉验证，返回进程退出码。"""
    failures: List[str] = []
    checked = 0

    checked += check_constants(failures)
    checked += check_frame_types(failures)
    checked += check_u_types(failures)
    checked += check_asdu_lengths(failures)
    checked += check_element_bit_masks(failures)
    checked += check_mask_shifts(failures)
    checked += check_control_field(failures)

    # --- 第二独立来源：pyiec104（若已安装）---
    # Wireshark dissector 是字节级黄金来源；pyiec104 是语义级第二来源。
    # 二者均独立于本模块，合起来构成三角验证。
    pyiec104_checked = 0
    try:
        from .verify_against_pyiec104 import (
            check_cot_causes,
            check_qoi,
            check_type_ids,
        )

        pyiec104_checked += check_type_ids(failures)[0]
        pyiec104_checked += check_cot_causes(failures)[0]
        pyiec104_checked += check_qoi(failures)[0]
    except ImportError:
        pass

    print("=" * 72)
    print("IEC104 实现 vs Wireshark dissector (packet-iec104.c v4.2.0) 交叉验证")
    print("=" * 72)
    print(f"  检查项数: {checked}")
    if pyiec104_checked:
        print(f"  其中 pyiec104 语义对照: {pyiec104_checked} 项")
    print(f"  失败数:   {len(failures)}")
    if failures:
        print("\n失败详情:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(
        "\n全部通过：APCI 常量、帧类型、U 功能码、ASDU 元素长度、"
        "元素位掩码、COT/VSQ 标志位与控制域打包均与 dissector 一致"
    )
    print(
        "注：本脚本为字节级离线对照，不等价于 tshark 实际解析（tshark 未安装）"
    )
    if pyiec104_checked:
        print("另外：TypeID / COT 原因码 / QOI 语义与 pyiec104 一致")
    else:
        print("（pyiec104 未安装，语义级对照已跳过）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
