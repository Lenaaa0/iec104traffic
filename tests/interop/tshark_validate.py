"""独立交叉验证脚本：本模块内部校验器 vs TShark（Wireshark）解析结果。

用法::

    python tests/interop/tshark_validate.py \\
        --pcap output/iec104_normal_session/flow.pcap \\
        --internal output/iec104_normal_session/generation_report.json \\
        --out output/interop/tshark_validation.json

流程
----
1. 读取本模块**内部校验器**已经产出的 JSON 报告
   （``generation_report.json``，由 ``iec104_generation.cli generate`` 生成）；
2. 调用 **TShark**（独立第三方协议解析器）解析同一个 PCAP；
3. 把两者**逐字段**比对，输出字段级差异；
4. 汇总为「每条 Flow 的验证结果」。

.. important::
   **三方边界（务必如实区分）**

   ==========================  ==========================================
   状态                        含义
   ==========================  ==========================================
   内部协议验证通过            本模块自己的校验器判定字段合法
   第三方离线 PCAP 解析通过    TShark 能独立解析出同样的字段值
   真实第三方互操作通过        真实的第三方 IEC104 客户端/服务端完成过
                              一次真实 TCP 会话
   ==========================  ==========================================

   本脚本**只能**产出前两种状态。第三种状态由
   ``tests/interop/live_interop.py`` 单独验证，两者不互相冒充。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 允许以 `python tests/interop/tshark_validate.py` 方式直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tshark_backend import (  # noqa: E402
    TsharkPacket,
    available_fields,
    detect_anomalies,
    find_tshark,
    parse_pcap,
    probe,
    _library_path_for,
)

# ---------------------------------------------------------------------------
# 内部校验器字段 -> TShark 字段 的映射
# ---------------------------------------------------------------------------

#: APDU 长度：内部从 TCP 负载还原出的 APDU 长度字段 vs TShark
#: ``iec60870_104.apdulen``。
#:
#: 语义说明（IEC 60870-5-104 §5）：APDU 长度字段覆盖 4 字节控制域
#: + ASDU 长度，取值 4..253。因此 TShark 的 apdulen 与内部从字节流
#: 还原出的长度字段应当**完全相等**。
APDU_LEN_TSHARK = "iec60870_104.apdulen"

#: 帧类型。
#:
#: .. important::
#:    **TShark 3.6.2 的 ``iec60870_104.type`` 字段存在位偏移缺陷，不能
#:    直接当作帧类型使用。**
#:
#:    Wireshark 3.6.2 的 ``epan/dissectors/packet-iec104.c`` 第 2108-2111 行
#:    用 ``proto_tree_add_bits_item()`` 把帧类型位加入协议树：
#:
#:    .. code-block:: c
#:
#:        if (type == I_TYPE)
#:            proto_tree_add_bits_item(it104tree, hf_apcitype, tvb, (Off + 2) * 8 + 7, 1, ENC_LITTLE_ENDIAN);
#:        else
#:            proto_tree_add_bits_item(it104tree, hf_apcitype, tvb, (Off + 2) * 8 + 6, 2, ENC_LITTLE_ENDIAN);
#:
#:    其中 ``(Off + 2) * 8`` 是控制域**第 1 字节**的起始位偏移，
#:    ``+7`` / ``+6`` 是从该字节**最高位**往下数的偏移。
#:    但帧类型实际位于控制域**第 1 字节的最低 2 位**，
#:    对应位偏移应是 ``(Off + 2) * 8 + 0``（1 位）或 ``+ 1``（2 位）。
#:    换算成字节内偏移，当前写法比正确位置**偏高 6 位**（0x80 而非 0x01）。
#:
#:    实测结果：**所有**帧型（I / S / U）的 ``iec60870_104.type`` 恒显示
#:    ``0x00``，与真实帧类型**完全不对应**。原因：I 帧读控制域第 1 字节的
#:    bit7（恒 0）；S/U 帧读 bit6..bit7，而 S 帧该字节为 ``0x01``、
#:    U 帧为 ``0x07``/``0x0B``/``0x13``/``0x23``，其 bit6..bit7 亦为 ``0``。
#:    只有当 N(S) 的最高位（bit14，对应第 1 字节的 bit6）被置位时才会有非零值。
#:
#:    因此本脚本**不**使用该字段判定帧类型，而是解析 TShark **Info 列**
#:    （即 dissector 用 ``val_to_str_const(type, apci_types, "<ERR>")``
#:    生成的 ``I`` / ``S`` / ``U`` 文本）。Info 列由 dissector 内部
#:    已正确计算的 ``type`` 变量（第 2102-2104 行用 ``temp8 & 0x01``
#:    判定）生成，语义可靠。
#:
#:    ``iec60870_104.type`` 的原始取值仍会记录到报告中，供人工审计。
FRAME_TYPE_TSHARK = "iec60870_104.type"

#: N(S) / N(R)。
NS_TSHARK = "iec60870_104.tx"
NR_TSHARK = "iec60870_104.rx"

#: U 帧功能码。
UTYPE_TSHARK = "iec60870_104.utype"


def _parse_int(raw: Optional[str]) -> Optional[int]:
    """把 TShark 的十六进制/十进制字段值转成 int。

    TShark 对 ``apdulen`` / ``type`` / ``utype`` 输出 ``0x..`` 形式，
    对 ``tx`` / ``rx`` 输出十进制。两种都支持。
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.lower().startswith("0x"):
            return int(text, 16)
        return int(text, 10)
    except ValueError:
        return None


def _frame_type_from_info(info_column: str) -> Optional[str]:
    """从 TShark 的 Info 列解析帧类型（I / S / U）。

    Info 列的格式由 dissector 生成，形如::

        <- I (0,0) ASDU=1 M_ME_NB_1 Spont IOA=100
        <- S (3)
        <- U (STARTDT act)

    其中 ``<->`` / ``<-`` / ``->`` 表示方向，其后紧跟的字母即为帧类型。
    """
    if not info_column:
        return None
    text = info_column.strip()
    # 去掉方向前缀
    for prefix in ("<-", "->", "<->"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    if not text:
        return None
    token = text.split()[0] if text.split() else ""
    if token in ("I", "S", "U"):
        return token
    return None


def _frame_type_from_tshark(type_value: Optional[int]) -> Optional[str]:
    """按 Wireshark 的判定规则从 ``iec60870_104.type`` 推导 I/S/U。

    .. note::
       由于上文所述的位偏移缺陷，本函数在 TShark 3.6.2 上**不可靠**，
       仅用于对照记录，不作为判定依据。
    """
    if type_value is None:
        return None
    low = type_value & 0x01
    if low == 0:
        return "I"
    if (type_value & 0x03) == 0x01:
        return "S"
    if (type_value & 0x03) == 0x03:
        return "U"
    return f"RESERVED({type_value & 0x03})"


@dataclass
class FieldComparison:
    """单个字段的对照结果。"""

    check_item: str
    internal_value: Optional[str]
    tshark_value: Optional[str]
    matched: bool
    note: str = ""

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "check_item": self.check_item,
            "internal": self.internal_value,
            "tshark": self.tshark_value,
            "matched": self.matched,
            "note": self.note,
        }


@dataclass
class PacketComparison:
    """单个报文的逐字段对照结果。"""

    packet_index: int
    frame_number: int
    comparisons: List[FieldComparison] = field(default_factory=list)
    #: 该报文是否为承载 IEC104 的报文。
    is_iec104: bool = False
    tshark_info: str = ""
    tshark_expert: List[str] = field(default_factory=list)
    #: 本报文上**无法**与 TShark 比较的项（内部有值但 TShark 缺字段等）。
    uncomparable: List[str] = field(default_factory=list)

    @property
    def matched(self) -> bool:
        """该报文的所有可比较字段是否都一致。"""
        return all(c.matched for c in self.comparisons)

    @property
    def differences(self) -> List[FieldComparison]:
        """不一致的字段。"""
        return [c for c in self.comparisons if not c.matched]

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "packet_index": self.packet_index,
            "frame_number": self.frame_number,
            "is_iec104": self.is_iec104,
            "tshark_info": self.tshark_info,
            "tshark_expert": list(self.tshark_expert),
            "uncomparable": list(self.uncomparable),
            "matched": self.matched,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "differences": [d.to_dict() for d in self.differences],
        }


@dataclass
class FlowValidation:
    """一条流的整体交叉验证结果。"""

    pcap_path: str
    internal_report_path: str
    packet_count: int = 0
    iec104_packet_count: int = 0
    compared_packet_count: int = 0
    matched_packet_count: int = 0
    packets: List[PacketComparison] = field(default_factory=list)
    anomalies: List[Dict] = field(default_factory=list)
    #: 该流涉及的字段检查项统计：{检查项: {"matched": n, "total": n}}
    field_stats: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: 无法比较的字段（内部有值但 TShark 缺字段，或反之）。
    uncomparable: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """整条流是否全部一致且无异常报文。"""
        return (
            self.compared_packet_count == self.matched_packet_count
            and not self.anomalies
            and not self.uncomparable
        )

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "pcap_path": self.pcap_path,
            "internal_report_path": self.internal_report_path,
            "packet_count": self.packet_count,
            "iec104_packet_count": self.iec104_packet_count,
            "compared_packet_count": self.compared_packet_count,
            "matched_packet_count": self.matched_packet_count,
            "ok": self.ok,
            "anomalies": list(self.anomalies),
            "uncomparable_fields": list(self.uncomparable),
            "missing_tshark_fields": list(self.missing_fields),
            "field_stats": dict(self.field_stats),
            "packets": [p.to_dict() for p in self.packets],
        }


class TsharkCrossValidator:
    """把内部校验器的报文结果与 TShark 的解析结果逐字段比对。"""

    def __init__(self, tshark_bin: str, lib_path: Optional[str] = None) -> None:
        self.tshark_bin = tshark_bin
        self.lib_path = lib_path
        self.available = available_fields(tshark_bin, lib_path)

    # -- 字段可用性 ---------------------------------------------------

    def missing_required_fields(self) -> List[str]:
        """列出本版本 TShark **缺失**的期望字段。

        缺失意味着该项无法做第三方比对，报告必须如实标注。
        """
        from tshark_backend import REQUIRED_ASDU_FIELDS, REQUIRED_104_FIELDS

        missing = []
        for f in list(REQUIRED_104_FIELDS) + list(REQUIRED_ASDU_FIELDS):
            if f not in self.available:
                missing.append(f)
        return missing

    # -- 单报文比对 ---------------------------------------------------

    def compare_packet(
        self, internal: Dict, tshark: TsharkPacket
    ) -> PacketComparison:
        """比对单个报文。"""
        cmp = PacketComparison(
            packet_index=int(internal.get("index", -1)),
            frame_number=tshark.frame_number,
            is_iec104=tshark.is_iec104,
            tshark_info=tshark.info_column,
            tshark_expert=list(tshark.expert_messages),
        )

        def add(
            item: str,
            internal_value: Optional[str],
            tshark_value: Optional[str],
            matched: bool,
            note: str = "",
        ) -> None:
            cmp.comparisons.append(
                FieldComparison(item, internal_value, tshark_value, matched, note)
            )

        internal_asdu = internal.get("asdu")
        apdu_type = internal.get("apdu_type")

        # --- APDU 长度 ---
        # 内部报告未直接给出 APDU 长度字段，但 TCP 负载长度可以还原它：
        #   APDU 长度字段 = 4（控制域）+ ASDU 长度
        #   TCP 负载长度 = 6（起始标识 + 长度字段 + 控制域）+ ASDU 长度
        #   => APDU 长度字段 = TCP 负载长度 - 2
        tcp_len = internal.get("tcp_len")
        internal_len: Optional[int] = None
        if isinstance(tcp_len, int) and tcp_len > 0:
            internal_len = tcp_len - 2
        tshark_len = _parse_int(tshark.get(APDU_LEN_TSHARK))
        if internal_len is not None and tshark_len is not None:
            add(
                "APDU 长度",
                str(internal_len),
                str(tshark_len),
                internal_len == tshark_len,
                note="内部值 = TCP 负载长度 - 2",
            )
        elif tshark.is_iec104 and tshark_len is None:
            cmp.uncomparable.append("APDU 长度（TShark 未给出 apdulen）")
        elif internal_len is None and tshark_len is not None:
            cmp.uncomparable.append("APDU 长度（内部报告缺 tcp_len）")

        # --- 帧类型 ---
        # 用 Info 列判定（TShark 3.6.2 的 iec60870_104.type 字段存在位偏移缺陷）。
        if apdu_type is not None:
            derived = _frame_type_from_info(tshark.info_column)
            raw_type = tshark.get(FRAME_TYPE_TSHARK)
            add(
                "帧类型",
                str(apdu_type),
                str(derived),
                str(apdu_type) == str(derived),
                note=(
                    f"取自 TShark Info 列；原始 type 字段={raw_type}"
                    f"（该字段在 3.6.2 存在位偏移缺陷，不作判定依据）"
                ),
            )
        elif _frame_type_from_info(tshark.info_column) is not None:
            cmp.uncomparable.append(
                f"帧类型（内部无值，TShark Info 列为 {tshark.info_column!r}）"
            )

        # --- N(S) / N(R) ---
        internal_ns = internal.get("n_s")
        internal_nr = internal.get("n_r")
        tshark_ns = _parse_int(tshark.get(NS_TSHARK))
        tshark_nr = _parse_int(tshark.get(NR_TSHARK))

        if internal_ns is not None and tshark_ns is not None:
            add("N(S)", str(internal_ns), str(tshark_ns), int(internal_ns) == tshark_ns)
        elif internal_ns is not None and tshark_ns is None and apdu_type == "I":
            cmp.uncomparable.append("N(S)（TShark 未给出 tx）")

        if internal_nr is not None and tshark_nr is not None:
            add("N(R)", str(internal_nr), str(tshark_nr), int(internal_nr) == tshark_nr)
        elif internal_nr is not None and tshark_nr is None and apdu_type in ("I", "S"):
            cmp.uncomparable.append("N(R)（TShark 未给出 rx）")

        # --- U 帧功能码 ---
        if apdu_type == "U":
            internal_u = internal.get("u_function")
            tshark_u = _parse_int(tshark.get(UTYPE_TSHARK))
            if tshark_u is not None:
                # 内部用名字（TShark 用数值），这里把内部名字映射回数值比较
                from iec104_generation.constants import UFrameFunction

                internal_u_val = None
                for fn in UFrameFunction:
                    if fn.name == internal_u:
                        internal_u_val = int(fn)
                        break
                if internal_u_val is None:
                    cmp.uncomparable.append(f"U 功能码（内部名称 {internal_u} 无法映射）")
                else:
                    add(
                        "U 帧功能码",
                        f"{internal_u}(0x{internal_u_val:02X})",
                        f"0x{tshark_u:02X}",
                        internal_u_val == tshark_u,
                    )
            else:
                cmp.uncomparable.append("U 帧功能码（TShark 未给出 utype）")

        # --- ASDU 字段 ---
        if internal_asdu:
            self._compare_asdu(cmp, internal_asdu, tshark)

        return cmp

    def _compare_asdu(
        self, cmp: PacketComparison, internal_asdu: Dict, tshark: TsharkPacket
    ) -> None:
        """比对 ASDU 层字段。"""

        def add(item, iv, tv, matched, note=""):
            cmp.comparisons.append(
                FieldComparison(item, _fmt(iv), _fmt(tv), matched, note)
            )

        # TypeID
        t_typeid = _parse_int(tshark.get("iec60870_asdu.typeid"))
        if t_typeid is not None:
            add(
                "TypeID",
                internal_asdu.get("type_id"),
                t_typeid,
                int(internal_asdu.get("type_id", -1)) == t_typeid,
            )
        else:
            cmp.uncomparable.append("TypeID（TShark 未给出 typeid）")

        # COT 原因码：TShark 的 causetx 已屏蔽 P/N 位与 T 位，
        # 与内部的 cot（原因码部分）语义一致，可直接比较。
        t_cot = _parse_int(tshark.get("iec60870_asdu.causetx"))
        if t_cot is not None:
            add(
                "COT",
                internal_asdu.get("cot"),
                t_cot,
                int(internal_asdu.get("cot", -1)) == t_cot,
                note="TShark causetx 已屏蔽 P/N 与 T 位",
            )
        else:
            cmp.uncomparable.append("COT（TShark 未给出 causetx）")

        # NEGA / TEST 标志
        t_nega = tshark.get("iec60870_asdu.nega")
        if t_nega is not None:
            neg = t_nega.lower() in ("1", "true")
            add(
                "COT NEGA 位",
                bool(internal_asdu.get("negated")),
                neg,
                bool(internal_asdu.get("negated")) == neg,
            )
        t_test = tshark.get("iec60870_asdu.test")
        if t_test is not None:
            tst = t_test.lower() in ("1", "true")
            add(
                "COT TEST 位",
                bool(internal_asdu.get("test")),
                tst,
                bool(internal_asdu.get("test")) == tst,
            )

        # VSQ: SQ 位与对象数
        t_sq = tshark.get("iec60870_asdu.sq")
        if t_sq is not None:
            sq = t_sq.lower() in ("1", "true")
            add(
                "VSQ SQ 位",
                bool(internal_asdu.get("sq")),
                sq,
                bool(internal_asdu.get("sq")) == sq,
            )
        t_numix = _parse_int(tshark.get("iec60870_asdu.numix"))
        if t_numix is not None:
            add(
                "VSQ 对象数",
                internal_asdu.get("num_objects"),
                t_numix,
                int(internal_asdu.get("num_objects", -1)) == t_numix,
            )

        # OA
        t_oa = _parse_int(tshark.get("iec60870_asdu.oa"))
        if t_oa is not None:
            add(
                "OA",
                internal_asdu.get("originator"),
                t_oa,
                int(internal_asdu.get("originator", -1)) == t_oa,
            )

        # CA
        t_ca = _parse_int(tshark.get("iec60870_asdu.addr"))
        if t_ca is not None:
            add(
                "CA",
                internal_asdu.get("ca"),
                t_ca,
                int(internal_asdu.get("ca", -1)) == t_ca,
            )
        else:
            cmp.uncomparable.append("CA（TShark 未给出 addr）")

        # IOA
        t_ioa = _parse_int(tshark.get("iec60870_asdu.ioa"))
        if t_ioa is not None:
            add(
                "IOA",
                internal_asdu.get("ioa"),
                t_ioa,
                int(internal_asdu.get("ioa", -1)) == t_ioa,
            )
        else:
            cmp.uncomparable.append("IOA（TShark 未给出 ioa）")

        # 元素数据区（按 TypeID 选择可比字段）
        elements = internal_asdu.get("elements") or {}
        type_id = int(internal_asdu.get("type_id", 0))

        # 归一化测量值 / 归一化设定值
        if type_id in (9, 48) and "value" in elements:
            t_norm = tshark.get("iec60870_asdu.normval")
            if t_norm is not None:
                try:
                    t_val = float(t_norm)
                except ValueError:
                    t_val = None
                if t_val is not None:
                    tol = 1.0 / 65536.0
                    add(
                        "归一化值",
                        elements.get("value"),
                        t_val,
                        abs(float(elements.get("value", 0)) - t_val) <= tol,
                        note="量化步长 1/32768",
                    )
        # 标度化测量值 / 标度化设定值
        elif type_id in (11, 49) and "value" in elements:
            t_scaled = _parse_int(tshark.get("iec60870_asdu.scalval"))
            if t_scaled is not None:
                add(
                    "标度化值",
                    elements.get("value"),
                    t_scaled,
                    int(elements.get("value", 0)) == t_scaled,
                )
        # 短浮点
        elif type_id == 13 and "value" in elements:
            t_float = tshark.get("iec60870_asdu.float")
            if t_float is not None:
                try:
                    t_val = float(t_float)
                    add(
                        "短浮点值",
                        elements.get("value"),
                        t_val,
                        abs(float(elements.get("value", 0)) - t_val) <= 1e-6,
                    )
                except ValueError:
                    cmp.uncomparable.append("短浮点值（TShark 值不可解析）")
        # 累计量
        elif type_id == 15 and "value" in elements:
            t_count = _parse_int(tshark.get("iec60870_asdu.bcr.count"))
            if t_count is not None:
                add(
                    "累计量计数值",
                    elements.get("value"),
                    t_count,
                    int(elements.get("value", 0)) == t_count,
                )
        # 单点 / 双点
        elif type_id in (1, 3) and "value" in elements:
            if type_id == 1:
                t_siq = tshark.get("iec60870_asdu.siq")
                if t_siq is not None:
                    t_spi = _parse_int(tshark.get("iec60870_asdu.siq.spi"))
                    if t_spi is not None:
                        add(
                            "单点状态 SPI",
                            elements.get("value"),
                            t_spi,
                            int(elements.get("value", 0)) == t_spi,
                        )
            else:
                t_dpi = _parse_int(tshark.get("iec60870_asdu.diq.dpi"))
                if t_dpi is not None:
                    add(
                        "双点状态 DPI",
                        elements.get("value"),
                        t_dpi,
                        int(elements.get("value", 0)) == t_dpi,
                    )
        # 总召唤的 QOI
        elif type_id == 100 and "qoi" in elements:
            t_qoi = _parse_int(tshark.get("iec60870_asdu.qoi"))
            if t_qoi is not None:
                add(
                    "QOI",
                    elements.get("qoi"),
                    t_qoi,
                    int(elements.get("qoi", -1)) == t_qoi,
                )

        # 品质描述符 QDS
        if "quality" in elements and type_id in (9, 11, 13):
            t_qds = _parse_int(tshark.get("iec60870_asdu.qds"))
            if t_qds is not None:
                add(
                    "QDS",
                    elements.get("quality"),
                    t_qds,
                    int(elements.get("quality", -1)) == t_qds,
                )


def _tshark_type_raw_value(tshark: TsharkPacket) -> Optional[int]:
    """返回 TShark 的原始 type 值（用于判断是否可比较）。"""
    return _parse_int(tshark.get(FRAME_TYPE_TSHARK))


def _fmt(value) -> Optional[str]:
    """把值格式化成字符串（None 保持 None）。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


# ---------------------------------------------------------------------------
# 流级验证
# ---------------------------------------------------------------------------


def validate_flow(
    pcap_path: Path,
    internal_report_path: Path,
    validator: TsharkCrossValidator,
) -> FlowValidation:
    """验证一条流：内部报告 vs TShark。"""
    result = FlowValidation(
        pcap_path=str(pcap_path),
        internal_report_path=str(internal_report_path),
    )
    result.missing_fields = validator.missing_required_fields()

    with internal_report_path.open("r", encoding="utf-8") as fin:
        internal = json.load(fin)

    internal_packets = internal.get("packets", [])
    tshark_packets = parse_pcap(
        validator.tshark_bin, pcap_path, validator.lib_path
    )
    result.packet_count = len(tshark_packets)

    # 按报文顺序对齐：内部报告的 packets 与 PCAP 的包一一对应
    if len(internal_packets) != len(tshark_packets):
        result.uncomparable.append(
            f"报文数量不一致：内部 {len(internal_packets)} vs TShark {len(tshark_packets)}"
        )

    field_stats: Dict[str, Dict[str, int]] = {}

    for idx, tshark_pkt in enumerate(tshark_packets):
        if tshark_pkt.is_iec104:
            result.iec104_packet_count += 1
        if idx >= len(internal_packets):
            continue
        internal_pkt = internal_packets[idx]

        cmp = validator.compare_packet(internal_pkt, tshark_pkt)
        result.packets.append(cmp)

        # 只统计承载 IEC104 的报文
        if not (tshark_pkt.is_iec104 or internal_pkt.get("apdu_type")):
            continue
        result.compared_packet_count += 1
        if cmp.matched:
            result.matched_packet_count += 1

        for c in cmp.comparisons:
            slot = field_stats.setdefault(c.check_item, {"matched": 0, "total": 0})
            slot["total"] += 1
            if c.matched:
                slot["matched"] += 1

    result.field_stats = field_stats
    result.anomalies = detect_anomalies(tshark_packets)

    # 去重 uncomparable
    seen = set()
    unique: List[str] = []
    for item in result.uncomparable:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    result.uncomparable = unique
    return result


def render_table(flow: FlowValidation) -> str:
    """渲染字段对照表。"""
    lines = []
    lines.append("| 检查项 | 内部验证器 | TShark | 是否一致 |")
    lines.append("|---|---|---|---|")
    # 按固定顺序输出，便于逐条核对
    order = [
        "APDU 长度",
        "帧类型",
        "TypeID",
        "COT",
        "COT NEGA 位",
        "COT TEST 位",
        "VSQ SQ 位",
        "VSQ 对象数",
        "OA",
        "CA",
        "IOA",
        "N(S)",
        "N(R)",
        "U 帧功能码",
        "QOI",
        "QDS",
        "单点状态 SPI",
        "双点状态 DPI",
        "归一化值",
        "标度化值",
        "短浮点值",
        "累计量计数值",
    ]
    for item in order:
        stat = flow.field_stats.get(item)
        if not stat:
            continue
        matched = stat["matched"] == stat["total"]
        lines.append(
            f"| {item} | {stat['total']} 处 | {stat['total']} 处 | "
            f"{'一致' if matched else '不一致'} |"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        prog="tshark_validate",
        description="用 TShark 独立解析 PCAP 并与本模块内部校验器逐字段交叉验证",
    )
    parser.add_argument("--pcap", required=True, help="PCAP 路径")
    parser.add_argument(
        "--internal",
        required=True,
        help="内部校验器产出的 generation_report.json 路径",
    )
    parser.add_argument("--out", default=None, help="验证结果 JSON 输出路径")
    parser.add_argument("--tshark", default=None, help="tshark 可执行文件路径")
    parser.add_argument(
        "--quiet", action="store_true", help="只输出结论，不打印逐包明细"
    )
    args = parser.parse_args(argv)

    pcap_path = Path(args.pcap)
    internal_path = Path(args.internal)
    if not pcap_path.exists():
        print(f"PCAP 不存在: {pcap_path}", file=sys.stderr)
        return 1
    if not internal_path.exists():
        print(f"内部报告不存在: {internal_path}", file=sys.stderr)
        return 1

    binary = find_tshark(args.tshark)
    if not binary:
        print(
            "未找到 tshark。第三方离线解析无法进行——"
            "请安装 Wireshark/TShark 或设置 TSHARK_BIN 环境变量。",
            file=sys.stderr,
        )
        return 2
    lib_path = _library_path_for(binary)
    info = probe(binary, lib_path)
    if not info.has_iec104_dissector:
        print(
            f"本机 TShark ({info.version}) 不含 IEC 60870-5-104 解析器，"
            "第三方离线解析无法进行。",
            file=sys.stderr,
        )
        return 2

    validator = TsharkCrossValidator(binary, lib_path)
    flow = validate_flow(pcap_path, internal_path, validator)

    print("=" * 78)
    print("IEC104 第三方独立解析交叉验证（TShark vs 内部校验器）")
    print("=" * 78)
    print(f"TShark:       {info.version}")
    print(f"IEC104 解析器: {info.protocol_name}")
    print(f"PCAP:         {pcap_path}")
    print(f"内部报告:      {internal_path}")
    print("-" * 78)
    print(f"报文总数:      {flow.packet_count}")
    print(f"IEC104 报文:   {flow.iec104_packet_count}")
    print(f"参与比对:      {flow.compared_packet_count}")
    print(f"完全一致:      {flow.matched_packet_count}")
    print("-" * 78)
    print("字段对照表:")
    print(render_table(flow))
    print("-" * 78)
    if flow.anomalies:
        print(f"TShark 报告的异常报文: {len(flow.anomalies)} 条")
        for a in flow.anomalies:
            print(f"  - frame {a['frame_number']}: {'; '.join(a['hits'])}")
    else:
        print("TShark 未报告任何 Malformed / Truncated 异常。")
    if flow.uncomparable:
        print("无法比较的项:")
        for item in flow.uncomparable:
            print(f"  - {item}")
    if flow.missing_fields:
        print("本版本 TShark 缺失的期望字段:")
        for item in flow.missing_fields:
            print(f"  - {item}")

    if not args.quiet:
        print("-" * 78)
        print("逐报文明细:")
        for p in flow.packets:
            if not p.comparisons:
                continue
            mark = "OK  " if p.matched else "DIFF"
            print(
                f"  [{mark}] pkt[{p.packet_index}] frame[{p.frame_number}] "
                f"{p.tshark_info.strip()}"
            )
            for d in p.differences:
                print(
                    f"         差异: {d.check_item}: 内部={d.internal_value} "
                    f"TShark={d.tshark_value} {d.note}"
                )

    print("-" * 78)
    status = "通过" if flow.ok else "未通过"
    print(f"结论: 第三方离线 PCAP 解析交叉验证 —— {status}")
    print(
        "说明: 本结论仅代表「第三方离线 PCAP 解析」状态，"
        "不代表真实第三方 IEC104 客户端/服务端互操作。"
    )
    print("=" * 78)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tshark": info.to_dict(),
            "flow": flow.to_dict(),
            "field_table": render_table(flow),
            "status": "passed" if flow.ok else "failed",
            "scope_note": (
                "本结果仅覆盖第三方离线 PCAP 解析，"
                "不覆盖真实第三方客户端/服务端互操作。"
            ),
        }
        with out.open("w", encoding="utf-8") as fout:
            json.dump(payload, fout, ensure_ascii=False, indent=2)
            fout.write("\n")
        print(f"详细结果已写入: {out}")

    return 0 if flow.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
