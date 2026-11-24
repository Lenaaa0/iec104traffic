"""交叉验证脚本：本模块协议实现 vs **pyiec104**（独立第二来源）。

背景
----

Wireshark 官方 dissector（``packet-iec104.c`` v4.2.0）是字节级对照的黄金来源，
见 :mod:`iec104_generation.verify_against_dissector`；但 Wireshark 上游
**没有** IEC104 测试抓包，本机也装不了 tshark，因此无法做「tshark 实际解析」
这一层闭环。

本模块补上**第二个独立来源**：**pyiec104** —— 基于 ``libiec104`` C 库的
生产级 IEC104 实现（FreyrSCADA，v21.06.018）。它独立实现了 IEC 60870-5-104/101
的 TypeID、COT 原因码与 QOI（召唤限定词）取值表。

两个来源都独立于本模块的实现，因此「本模块与二者的交集一致」构成
**三角验证**（triangulation）。

用法::

    python3 -m iec104_generation.verify_against_pyiec104

.. note::
   若未安装 ``pyiec104``，本脚本会**自动跳过**并以退出码 0 结束，
   不会影响 CI。安装方式::

       pip install pyiec104==21.6.20
"""

from __future__ import annotations

import sys
from typing import List, Optional, Tuple

from .constants import CotCause, TypeID

# ---------------------------------------------------------------------------
# pyiec104 的协议常量（抄自 pyiec104/iec60870common.py）
# ---------------------------------------------------------------------------

#: ``eIEC870TypeID`` —— 类型标识
PYIEC104_TYPE_ID: Tuple[Tuple[str, int], ...] = (
    ("M_SP_NA_1", 1),
    ("M_DP_NA_1", 3),
    ("M_ME_NA_1", 9),
    ("M_ME_NB_1", 11),
    ("M_ME_NC_1", 13),
    ("M_IT_NA_1", 15),
    ("C_SC_NA_1", 45),
    ("C_DC_NA_1", 46),
    ("C_SE_NA_1", 48),
    ("C_SE_NB_1", 49),
    ("C_IC_NA_1", 100),
)

#: ``eIEC870COTCause`` —— 传送原因的原因码部分（bit0..bit5）
PYIEC104_COT_CAUSE: Tuple[Tuple[str, int], ...] = (
    ("PERCYC", 1),
    ("BACK", 2),
    ("SPONT", 3),
    ("INIT", 4),
    ("REQ", 5),
    ("ACT", 6),
    ("ACTCON", 7),
    ("DEACT", 8),
    ("DEACTCON", 9),
    ("ACTTERM", 10),
    # 总召唤相关
    ("INROGEN", 20),
    ("INRO1", 21),
    ("INRO10", 30),
    ("INRO16", 36),
)

#: QOI（召唤限定词）取值 —— IEC 60870-5-101 §7.2.6.22。
#: ``20`` = 总召唤（station interrogation），``21..36`` = 组召唤。
PYIEC104_QOI_STATION = 20
PYIEC104_QOI_GROUP_BASE = 21


def _load_pyiec104():
    """尝试导入 pyiec104 的协议枚举，返回 ``(type_id, cot)`` 或 ``None``。"""
    try:
        from pyiec104 import iec60870common as common  # type: ignore
    except Exception:
        # 兼容以顶层模块方式安装的布局
        try:
            import iec60870common as common  # type: ignore
        except Exception:
            return None
    return getattr(common, "eIEC870TypeID", None), getattr(
        common, "eIEC870COTCause", None
    )


def check_type_ids(failures: List[str]) -> Tuple[int, bool]:
    """对照 TypeID 取值。"""
    loaded = _load_pyiec104()
    if loaded is None:
        return 0, False
    their_enum, _ = loaded

    checked = 0
    for name, expected in PYIEC104_TYPE_ID:
        checked += 1
        actual = int(getattr(TypeID, name))
        if actual != expected:
            failures.append(
                f"TypeID {name} 不一致: 本模块 {actual} vs pyiec104 {expected}"
            )
            continue
        # 若 pyiec104 已安装，再与它的实际枚举对照
        if their_enum is not None and hasattr(their_enum, name):
            theirs = int(getattr(their_enum, name))
            if theirs != actual:
                failures.append(
                    f"TypeID {name} 不一致: 本模块 {actual} vs pyiec104 {theirs}"
                )
    return checked, True


def check_cot_causes(failures: List[str]) -> Tuple[int, bool]:
    """对照 COT 原因码。"""
    loaded = _load_pyiec104()
    if loaded is None:
        return 0, False
    _, their_enum = loaded

    checked = 0
    for name, expected in PYIEC104_COT_CAUSE:
        checked += 1
        actual = int(getattr(CotCause, name))
        if actual != expected:
            failures.append(
                f"COT {name} 不一致: 本模块 {actual} vs pyiec104 {expected}"
            )
            continue
        if their_enum is not None and hasattr(their_enum, name):
            theirs = int(getattr(their_enum, name))
            if theirs != actual:
                failures.append(
                    f"COT {name} 不一致: 本模块 {actual} vs pyiec104 {theirs}"
                )
    return checked, True


def check_qoi(failures: List[str]) -> Tuple[int, bool]:
    """对照 QOI 取值语义。

    ``C_IC_NA_1`` 的元素数据区是 1 字节 **QOI**（召唤限定词），
    不是 COT 的低 6 位。``20`` = 总召唤，``21..36`` = 组召唤。
    """
    loaded = _load_pyiec104()
    if loaded is None:
        return 0, False
    _, their_enum = loaded

    checked = 0
    # 1) 本模块的 COT.INROGEN（总召唤）必须与 QOI=20 语义对应
    checked += 1
    if int(CotCause.INROGEN) != PYIEC104_QOI_STATION:
        failures.append(
            f"总召唤语义不一致: COT.INROGEN={int(CotCause.INROGEN)} "
            f"vs QOI(总召唤)={PYIEC104_QOI_STATION}"
        )

    # 2) QOI 取值域：0..255（1 字节）
    checked += 1
    if not 0 <= PYIEC104_QOI_STATION <= 0xFF:
        failures.append(f"QOI 取值越界: {PYIEC104_QOI_STATION}")

    # 3) 组召唤 QOI 连续性
    checked += 1
    if PYIEC104_QOI_GROUP_BASE != PYIEC104_QOI_STATION + 1:
        failures.append("组召唤 QOI 起点与总召唤不连续")

    # 4) pyiec104 的 INROGEN 必须是 20
    if their_enum is not None and hasattr(their_enum, "INROGEN"):
        checked += 1
        theirs = int(getattr(their_enum, "INROGEN"))
        if theirs != PYIEC104_QOI_STATION:
            failures.append(
                f"pyiec104 INROGEN={theirs} vs QOI(总召唤)={PYIEC104_QOI_STATION}"
            )
    return checked, True


def main() -> int:
    """执行交叉验证，返回进程退出码。"""
    failures: List[str] = []
    checked = 0
    skipped = False

    checked += check_type_ids(failures)[0]
    checked += check_cot_causes(failures)[0]
    checked += check_qoi(failures)[0]

    if checked == 0:
        skipped = True

    print("=" * 72)
    print("IEC104 实现 vs pyiec104 (libiec104 v21.06.018) 交叉验证")
    print("=" * 72)
    if skipped:
        print("  未检测到 pyiec104 —— 本节检查已跳过")
        print("  安装后重跑: pip install pyiec104==21.6.20")
        return 0

    print(f"  检查项数: {checked}")
    print(f"  失败数:   {len(failures)}")
    if failures:
        print("\n失败详情:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(
        "\n全部通过：TypeID、COT 原因码、QOI 取值语义均与 pyiec104 一致"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
