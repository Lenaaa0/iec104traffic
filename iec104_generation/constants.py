"""IEC 60870-5-104 协议常量定义。

本模块的常量全部来自可公开验证的权威来源，逐条对应关系如下：

* Wireshark 官方 dissector ``epan/dissectors/packet-iec104.c`` (v4.2.0)
  - APCI:      ``APCI_START=0x68``, ``APCI_LEN=6``, ``APCI_START_LEN=2``
  - 帧类型:   ``I_TYPE=0``, ``S_TYPE=1``, ``U_TYPE=3``
  - U 帧功能: ``U_STARTDT_ACT=0x01`` ... ``U_TESTFR_CON=0x20``
  - N(S)/N(R): Tx 掩码 ``0x0000FFFE`` (低 15 位), Rx 掩码 ``0xFFFE0000`` (高 15 位)
  - COT 掩码:  ``F_TEST=0x80``, ``F_NEGA=0x40``, ``F_CAUSE=0x3F``
  - VSQ 掩码:  ``F_SQ=0x80``
* ``pyiec104`` 21.6.20 ``iec60870common.py``
  - COT 枚举值、``eIEC870QualityFlags`` 质量位

标准参考: IEC 60870-5-104:2006 (IEC 60870-5-101/104 网络访问协议)
"""

from __future__ import annotations

from enum import IntEnum, IntFlag
from typing import Dict

# ---------------------------------------------------------------------------
# APCI (Application Protocol Control Information)
# ---------------------------------------------------------------------------

#: APCI 起始标识符 (Start byte)。IEC 60870-5-104 规定固定为 0x68。
APCI_START: int = 0x68

#: APCI 固定长度 (不含 ASDU)。起始标识(1) + APDU 长度(1) + 4 字节控制域。
APCI_LEN: int = 6

#: APDU 长度字段的最小/最大值。
APDU_MIN_LEN: int = 4
APDU_MAX_LEN: int = 253

#: APDU 长度字段所覆盖的字节数 = 4 字节控制域 + ASDU 长度。
APDU_LENGTH_FIELD_COVERAGE: int = 4

#: U 帧控制域的 TEST 位掩码。
#:
#: IEC 60870-5-104 §5.2 表 5 规定：U 帧的 TEST 位位于控制域**第 2 字节的
#: 最高位**。控制域按小端 32 位整数解释时，该位即 bit15。
U_FRAME_TEST_BIT: int = 0x00008000


class ApduType(IntEnum):
    """APCI 控制域低 2 位所表示的帧类型。"""

    I = 0  # 信息传输格式 (Information Transfer Format)
    S = 1  # 监视格式 (Supervisory Format)
    U = 3  # 未编号控制格式 (Unnumbered Control Format)


class UFrameFunction(IntEnum):
    """U 帧（未编号控制帧）功能码，取值位于控制域的 bit2..bit7。

    对应 Wireshark dissector 中 ``u_types`` 表。
    """

    STARTDT_ACT = 0x01
    STARTDT_CON = 0x02
    STOPDT_ACT = 0x04
    STOPDT_CON = 0x08
    TESTFR_ACT = 0x10
    TESTFR_CON = 0x20


# ---------------------------------------------------------------------------
# ASDU (Application Service Data Unit)
# ---------------------------------------------------------------------------


class TypeID(IntEnum):
    """ASDU 类型标识 (Type Identification)。

    仅列出本项目**已实现**或**已规划**的类型。完整表见 IEC 60870-5-101
    表 6 / IEC 60870-5-104 §5.3。

    本模块实际支持的类型见 :data:`SUPPORTED_TYPE_IDS`。
    """

    # 监视方向 (Monitor)
    M_SP_NA_1 = 1  # 单点信息
    M_SP_TA_1 = 2  # 带 CP24Time2a 的单点信息
    M_DP_NA_1 = 3  # 双点信息
    M_DP_TA_1 = 4  # 带 CP24Time2a 的双点信息
    M_ST_NA_1 = 5  # 步位置信息
    M_ST_TA_1 = 6  # 带 CP24Time2a 的步位置信息
    M_BO_NA_1 = 7  # 32 位位串
    M_BO_TA_1 = 8  # 带 CP24Time2a 的 32 位位串
    M_ME_NA_1 = 9  # 归一化测量值
    M_ME_TA_1 = 10  # 带 CP24Time2a 的归一化测量值
    M_ME_NB_1 = 11  # 标度化测量值
    M_ME_TB_1 = 12  # 带 CP24Time2a 的标度化测量值
    M_ME_NC_1 = 13  # 短浮点数测量值
    M_ME_TC_1 = 14  # 带 CP24Time2a 的短浮点数测量值
    M_IT_NA_1 = 15  # 累计量
    M_IT_TA_1 = 16  # 带 CP24Time2a 的累计量
    M_PS_NA_1 = 20  # 带状态变化检测的打包单点信息
    M_ME_ND_1 = 21  # 不带品质描述符的归一化测量值

    # 控制方向 (Control)
    C_SC_NA_1 = 45  # 单命令
    C_DC_NA_1 = 46  # 双命令
    C_RC_NA_1 = 47  # 调节步命令
    C_SE_NA_1 = 48  # 归一化设定值命令
    C_SE_NB_1 = 49  # 标度化设定值命令
    C_SE_NC_1 = 50  # 短浮点设定值命令
    C_BO_NA_1 = 51  # 32 位位串命令
    C_IC_NA_1 = 100  # 总召唤命令
    C_CI_NA_1 = 101  # 计数量召唤命令
    C_RD_NA_1 = 102  # 读命令
    C_CS_NA_1 = 103  # 时钟同步命令
    C_RP_NA_1 = 105  # 复位进程命令


class CotCause(IntEnum):
    """传送原因 (Cause of Transmission) 的原因码部分 (bit0..bit5)。"""

    NOTUSED = 0
    PERCYC = 1  # 周期循环
    BACK = 2  # 后台扫描
    SPONT = 3  # 自发 (自发/事故)
    INIT = 4  # 初始化
    REQ = 5  # 请求
    ACT = 6  # 激活
    ACTCON = 7  # 激活确认
    DEACT = 8  # 停用
    DEACTCON = 9  # 停用确认
    ACTTERM = 10  # 激活终止
    RETREM = 11  # 远程命令返回
    RETLOC = 12  # 本地命令返回
    FILETRANFER = 13  # 文件传输
    INROGEN = 20  # 总召唤
    INRO1 = 21  # 第 1 组召唤
    INRO2 = 22  # 第 2 组召唤
    INRO3 = 23  # 第 3 组召唤
    INRO4 = 24  # 第 4 组召唤
    INRO5 = 25  # 第 5 组召唤
    INRO6 = 26  # 第 6 组召唤
    INRO7 = 27  # 第 7 组召唤
    INRO8 = 28  # 第 8 组召唤
    INRO9 = 29  # 第 9 组召唤
    INRO10 = 30  # 第 10 组召唤
    INRO11 = 31  # 第 11 组召唤
    INRO12 = 32  # 第 12 组召唤
    INRO13 = 33  # 第 13 组召唤
    INRO14 = 34  # 第 14 组召唤
    INRO15 = 35  # 第 15 组召唤
    INRO16 = 36  # 第 16 组召唤
    REQCOGEN = 37  # 总计数量召唤请求
    REQCO1 = 38  # 第 1 组计数量召唤请求
    REQCO2 = 39  # 第 2 组计数量召唤请求
    REQCO3 = 40  # 第 3 组计数量召唤请求
    REQCO4 = 41  # 第 4 组计数量召唤请求
    UNKNOWN_TYPEID = 44
    UNKNOWN_COT = 45
    UNKNOWN_CASDU = 46


class CotFlags(IntFlag):
    """传送原因字节的标志位（占用 bit6 / bit7）。"""

    NEGA = 0x40  # 否定确认
    TEST = 0x80  # 试验


class QualityFlags(IntFlag):
    """品质描述符 QDS 位定义。

    依据 Wireshark dissector 的 ``hf_qds_*`` 掩码：
    OV=0x01, BL=0x10, SB=0x20, NT=0x40, IV=0x80。
    """

    OVERFLOW = 0x01
    BLOCKED = 0x10
    SUBSTITUTED = 0x20
    NOT_TOPICAL = 0x40
    INVALID = 0x80


class SinglePointFlags(IntFlag):
    """单点信息 SIQ 的 SPI 位定义（Wireshark ``hf_siq_*``）。"""

    SPI = 0x01
    BLOCKED = 0x10
    SUBSTITUTED = 0x20
    NOT_TOPICAL = 0x40
    INVALID = 0x80


class DoublePointValue(IntEnum):
    """双点信息 DPI 取值。"""

    INDETERMINATE = 0
    OFF = 1
    ON = 2
    INDETERMINATE_INTERMEDIATE = 3


class CommandState(IntEnum):
    """控制命令 SCO / DCO 的 ON/OFF 位取值。"""

    OFF = 0
    ON = 1


class QualifierOfCommand(IntEnum):
    """控制命令限定词 QL 取值（IEC 60870-5-101 表 9）。"""

    UNUSED = 0
    QUALITY = 1
    RESERVED = 2
    COMMAND_ALLOW = 3
    NOT_ALLOWED = 4
    LOCAL_NOT_ALLOWED = 5
    LOCAL_ALLOW = 6


# ---------------------------------------------------------------------------
# IEC 60870-5-104 固定参数
# ---------------------------------------------------------------------------

#: 公共地址 CA 在 IEC104 中的字节数（1 字节 CA 属于 IEC101 变体）。
IEC104_CA_LEN: int = 2

#: 信息对象地址 IOA 在 IEC104 中的字节数（3 字节）。
IEC104_IOA_LEN: int = 3

#: 传送原因在 I 帧中的字节数（含 Originator Address）。
IEC104_COT_LEN: int = 2

#: N(S) / N(R) 取值范围（模 32768）。
N_SEQ_MODULO: int = 32768

#: 常用 IEC104 TCP 服务端口。
IEC104_PORT: int = 2404


# ---------------------------------------------------------------------------
# 已实现 / 未实现的 TypeID 登记表
# ---------------------------------------------------------------------------

#: 本模块**已实现**（可编码 + 可解析）的 TypeID。
SUPPORTED_TYPE_IDS: Dict[int, str] = {
    TypeID.M_SP_NA_1: "单点信息 (M_SP_NA_1)",
    TypeID.M_DP_NA_1: "双点信息 (M_DP_NA_1)",
    TypeID.M_ME_NA_1: "归一化测量值 (M_ME_NA_1)",
    TypeID.M_ME_NB_1: "标度化测量值 (M_ME_NB_1)",
    TypeID.M_ME_NC_1: "短浮点测量值 (M_ME_NC_1)",
    TypeID.M_IT_NA_1: "累计量 (M_IT_NA_1)",
    TypeID.C_SC_NA_1: "单命令 (C_SC_NA_1)",
    TypeID.C_DC_NA_1: "双命令 (C_DC_NA_1)",
    TypeID.C_SE_NA_1: "归一化设定值命令 (C_SE_NA_1)",
    TypeID.C_SE_NB_1: "标度化设定值命令 (C_SE_NB_1)",
    TypeID.C_IC_NA_1: "总召唤命令 (C_IC_NA_1)",
}

#: 已知但**未实现**的 TypeID。生成时若使用这些类型会明确报错，
#: 绝不静默产出错误字节。
UNSUPPORTED_TYPE_IDS: Dict[int, str] = {
    TypeID.M_SP_TA_1: "带 CP24Time2a 的单点信息",
    TypeID.M_DP_TA_1: "带 CP24Time2a 的双点信息",
    TypeID.M_ST_NA_1: "步位置信息",
    TypeID.M_ST_TA_1: "带 CP24Time2a 的步位置信息",
    TypeID.M_BO_NA_1: "32 位位串",
    TypeID.M_BO_TA_1: "带 CP24Time2a 的 32 位位串",
    TypeID.M_ME_TA_1: "带 CP24Time2a 的归一化测量值",
    TypeID.M_ME_TB_1: "带 CP24Time2a 的标度化测量值",
    TypeID.M_ME_TC_1: "带 CP24Time2a 的短浮点数测量值",
    TypeID.M_IT_TA_1: "带 CP24Time2a 的累计量",
    TypeID.M_PS_NA_1: "带状态变化检测的打包单点信息",
    TypeID.M_ME_ND_1: "不带品质描述符的归一化测量值",
    TypeID.C_RC_NA_1: "调节步命令",
    TypeID.C_SE_NC_1: "短浮点设定值命令",
    TypeID.C_BO_NA_1: "32 位位串命令",
    TypeID.C_CI_NA_1: "计数量召唤命令",
    TypeID.C_RD_NA_1: "读命令",
    TypeID.C_CS_NA_1: "时钟同步命令",
    TypeID.C_RP_NA_1: "复位进程命令",
}
