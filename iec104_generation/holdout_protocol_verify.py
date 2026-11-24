"""EventPlan DSL V2 —— **留出集协议验证模块**。

.. important::
   **本模块严格区分五个验证层次**，任何一层都不得冒充另一层：

   1. **APDU/ASDU 结构验证** —— 离线解析 PCAP 里的 APDU/ASDU 字节，
      检查 APCI 控制域、长度字段、ASDU 公共头、元素数据区长度；
   2. **TCP/IEC104 Flow 验证** —— 既有 :class:`FlowValidator` 的
      六维校验（**不绕过**）；
   3. **IP/TCP 校验和** —— 独立重算 IPv4 头校验和与 TCP 校验和
      （含 IPv4 伪首部）；
   4. **第三方解析** —— ``tshark``；未安装则标记 **Not Run**；
   5. **真实 Socket 互操作** —— 由 ``tests/interop/live_interop.py``
      独立执行，与 PCAP 产物无关。

   .. note::
      **IEC104 APDU 不存在 IEC101 串行链路独立 CRC** ——
      本模块**不检查**任何 APDU 级 CRC 字段。
      校验和层次只覆盖 IP / TCP。

浮点量化
--------

float32 量化的伪失败**原始结果与分类结果同时可见** ——
:class:`FlowValidator` 的原始 ``flow_issues`` 与
:func:`iec104_generation.semantic_eval.classify_protocol_issues` 的分类
都会完整落盘，**不修改**既有容差标准。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .constants import APCI_LEN, APCI_START, APDU_MAX_LEN, APDU_MIN_LEN
from .pcap_writer import read_pcap
from .semantic_eval import classify_protocol_issues


# ---------------------------------------------------------------------------
# APDU / ASDU 结构验证
# ---------------------------------------------------------------------------


@dataclass
class ApduStructureResult:
    """单条 PCAP 的 APDU/ASDU 结构验证结果。"""

    #: 解析到的 APDU 数量。
    apdu_count: int = 0
    #: 合法 APDU 数量。
    valid_apdu_count: int = 0
    #: I 帧数量（携带 ASDU）。
    i_frame_count: int = 0
    #: S 帧数量。
    s_frame_count: int = 0
    #: U 帧数量。
    u_frame_count: int = 0
    #: ASDU 数量。
    asdu_count: int = 0
    #: 逐条问题（``dimension=apdu_compliance`` / ``asdu_structure``）。
    issues: List[Dict[str, Any]] = field(default_factory=list)
    #: 逐个 APDU 的摘要。
    apdu_summaries: List[Dict[str, Any]] = field(default_factory=list)
    #: 帧类型分布是否自洽（I+S+U == 总数）。
    frame_type_consistent: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "apdu_count": self.apdu_count,
            "valid_apdu_count": self.valid_apdu_count,
            "i_frame_count": self.i_frame_count,
            "s_frame_count": self.s_frame_count,
            "u_frame_count": self.u_frame_count,
            "asdu_count": self.asdu_count,
            "issues": self.issues,
            "apdu_summaries": self.apdu_summaries,
            "frame_type_consistent": self.frame_type_consistent,
            "structure_ok": not self.issues,
        }


def _decode_apdu_control(control: bytes) -> Dict[str, Any]:
    """解析 APCI 控制域（前 4 字节，小端）。

    .. important::
       **帧类型判定必须先看 bit0** —— 与 Wireshark dissector
       (``packet-iec104.c`` 第 2114-2117 行）完全一致：

       .. code-block:: c

           temp8 = tvb_get_guint8(tvb, Off + 2);
           if ((temp8 & 0x01) == 0) type = 0; else type = temp8 & 0x03;

       原因：**I 帧的 N(S) 从 bit1 开始占位**，因此不能直接用
       ``bit1..bit0`` 判定 I 帧 —— I 帧的 N(S)=1 时
       ``bit1..bit0`` 会读成 ``0b10``（保留值），从而把正常的
       I 帧误判为「保留帧类型」。

       修正后的判定：``bit0 == 0`` -> I 帧；否则
       ``bit1..bit0`` 为 1=S / 2=保留 / 3=U。
    """
    value = struct.unpack("<I", control)[0]
    send_seq = (value >> 1) & 0x7FFF
    recv_seq = (value >> 16) & 0x7FFF
    low_byte = value & 0xFF
    if (low_byte & 0x01) == 0:
        raw_type = 0          # I 帧
    else:
        raw_type = low_byte & 0x03
    if raw_type == 0:
        kind = "I"
    elif raw_type == 1:
        kind = "S"
    elif raw_type == 3:
        kind = "U"
    else:
        kind = "RESERVED"
    return {
        "send_seq": send_seq,
        "recv_seq": recv_seq,
        "frame_type": kind,
        "raw_frame_type": raw_type,
        "test_bit": bool((value >> 15) & 0x01),
        "raw": value,
    }


def _u_frame_function(control: bytes) -> Optional[str]:
    """解析 U 帧功能码。

    .. important::
       U 帧的控制域里 **bit0/bit1 恒为 1**（帧类型 0b11），
       功能码从 **bit2** 开始。因此功能码掩码是 ``0x3F``，
       移位是 ``>> 2``。
    """
    value = struct.unpack("<I", control)[0]
    function = (value >> 2) & 0x3F
    mapping = {
        0x01: "STARTDT act",
        0x02: "STARTDT con",
        0x04: "STOPDT act",
        0x08: "STOPDT con",
        0x10: "TESTFR act",
        0x20: "TESTFR con",
    }
    return mapping.get(function)


def verify_apdu_structure(pcap_path: Path) -> ApduStructureResult:
    """对一条 PCAP 做 **APDU/ASDU 结构验证**。

    检查项：

    * APCI 起始标识 ``0x68``；
    * APDU 长度字段（**单字节**）与实际剩余字节数一致；
    * APDU 长度落在 ``4..253``；
    * 帧类型（I / S / U）判定自洽；
    * I 帧的 ASDU 至少包含 TypeID + VSQ + COT + CA(2) + IOA(3)；
    * ASDU 元素数据区长度与 TypeID 匹配（可用 ``asdu_element_length``）。

    .. note::
       **不检查任何 APDU 级 CRC** —— IEC104 over TCP 没有 IEC101
       串行链路的独立 CRC 字段。

    Args:
        pcap_path: PCAP 文件路径。

    Returns:
        结构验证结果。
    """
    from .asdu_encoder import asdu_element_length

    result = ApduStructureResult()
    packets = read_pcap(Path(pcap_path))

    for packet_index, packet in enumerate(packets):
        if not packet.haslayer("TCP"):
            continue
        payload = bytes(packet["TCP"].payload)
        offset = 0
        while offset < len(payload):
            remaining = len(payload) - offset
            if remaining < APCI_LEN:
                result.issues.append(
                    {
                        "packet_index": packet_index,
                        "dimension": "apdu_compliance",
                        "message": (
                            f"TCP 负载尾部剩余 {remaining} 字节，"
                            f"不足一个 APCI ({APCI_LEN} 字节)"
                        ),
                    }
                )
                break
            if payload[offset] != APCI_START:
                result.issues.append(
                    {
                        "packet_index": packet_index,
                        "dimension": "apdu_compliance",
                        "message": (
                            f"APCI 起始标识错误: 期望 0x{APCI_START:02x}，"
                            f"实际 0x{payload[offset]:02x}"
                        ),
                    }
                )
                break

            apdu_length = payload[offset + 1]
            total = 2 + apdu_length
            if total > remaining:
                result.issues.append(
                    {
                        "packet_index": packet_index,
                        "dimension": "apdu_compliance",
                        "message": (
                            f"APDU 长度字段 {apdu_length} 超过实际剩余字节 {remaining}"
                        ),
                    }
                )
                break
            if not (APDU_MIN_LEN <= apdu_length <= APDU_MAX_LEN):
                result.issues.append(
                    {
                        "packet_index": packet_index,
                        "dimension": "apdu_compliance",
                        "message": (
                            f"APDU 长度字段 {apdu_length} 越界"
                            f"（应在 {APDU_MIN_LEN}..{APDU_MAX_LEN}）"
                        ),
                    }
                )

            apdu = payload[offset: offset + total]
            control = _decode_apdu_control(apdu[2:6])
            frame_kind = control["frame_type"]
            summary: Dict[str, Any] = {
                "packet_index": packet_index,
                "apdu_length": apdu_length,
                "frame_type": frame_kind,
                "send_seq": control["send_seq"],
                "recv_seq": control["recv_seq"],
            }

            result.apdu_count += 1
            if frame_kind == "I":
                result.i_frame_count += 1
                asdu = apdu[6:]
                if len(asdu) < 9:
                    result.issues.append(
                        {
                            "packet_index": packet_index,
                            "dimension": "asdu_structure",
                            "message": (
                                f"I 帧的 ASDU 只有 {len(asdu)} 字节，"
                                f"不足以容纳公共头（至少 9 字节）"
                            ),
                        }
                    )
                else:
                    result.asdu_count += 1
                    type_id = asdu[0]
                    try:
                        expected_body = asdu_element_length(type_id)
                    except Exception:
                        expected_body = None
                    summary["asdu_type_id"] = type_id
                    summary["asdu_ca"] = struct.unpack("<H", asdu[4:6])[0]
                    summary["asdu_ioa"] = struct.unpack(
                        "<I", asdu[6:9] + b"\x00"
                    )[0] & 0xFFFFFF
                    summary["asdu_originator"] = asdu[3]
                    if expected_body is not None:
                        actual_body = len(asdu) - 9
                        summary["asdu_element_expected"] = expected_body
                        summary["asdu_element_actual"] = actual_body
                        if actual_body != expected_body:
                            result.issues.append(
                                {
                                    "packet_index": packet_index,
                                    "dimension": "asdu_structure",
                                    "message": (
                                        f"ASDU TypeID {type_id} 的元素数据区长度"
                                        f"应为 {expected_body} 字节，"
                                        f"实际 {actual_body} 字节"
                                    ),
                                }
                            )
            elif frame_kind == "S":
                result.s_frame_count += 1
            elif frame_kind == "U":
                result.u_frame_count += 1
                function = _u_frame_function(apdu[2:6])
                summary["u_function"] = function
            else:
                result.issues.append(
                    {
                        "packet_index": packet_index,
                        "dimension": "apdu_compliance",
                        "message": "APCI 帧类型为保留值 (0b10)",
                    }
                )

            result.valid_apdu_count += 1
            result.apdu_summaries.append(summary)
            offset += total

    result.frame_type_consistent = (
        result.i_frame_count + result.s_frame_count + result.u_frame_count
        == result.apdu_count
    )
    return result


# ---------------------------------------------------------------------------
# IP/TCP 校验和验证
# ---------------------------------------------------------------------------


def verify_checksums(pcap_path: Path) -> Dict[str, Any]:
    """独立重算 **IP / TCP 校验和**。

    .. important::
       **只覆盖 IP / TCP 层次** —— IEC104 APDU 没有独立 CRC。

    Args:
        pcap_path: PCAP 文件路径。

    Returns:
        逐包校验和结果与汇总。
    """
    from .flow_validator import verify_ip_checksum, verify_tcp_checksum

    packets = read_pcap(Path(pcap_path))
    per_packet: List[Dict[str, Any]] = []
    ip_ok = 0
    tcp_ok = 0
    ip_total = 0
    tcp_total = 0

    for index, packet in enumerate(packets):
        if not packet.haslayer("IP"):
            continue
        ip_bytes = bytes(packet["IP"])
        ip_valid, declared, computed = verify_ip_checksum(ip_bytes)
        ip_total += 1
        if ip_valid:
            ip_ok += 1

        entry: Dict[str, Any] = {
            "packet_index": index,
            "ip_checksum_ok": ip_valid,
            "ip_checksum_declared": declared,
            "ip_checksum_computed": computed,
        }
        if packet.haslayer("TCP"):
            tcp_valid, t_declared, t_computed = verify_tcp_checksum(
                bytes(packet), packet["IP"].src, packet["IP"].dst
            )
            tcp_total += 1
            if tcp_valid:
                tcp_ok += 1
            entry["tcp_checksum_ok"] = tcp_valid
            entry["tcp_checksum_declared"] = t_declared
            entry["tcp_checksum_computed"] = t_computed
        per_packet.append(entry)

    return {
        "packet_count": len(packets),
        "ip_checksum": {
            "passed": ip_ok, "total": ip_total,
            "rate": (ip_ok / ip_total) if ip_total else None,
        },
        "tcp_checksum": {
            "passed": tcp_ok, "total": tcp_total,
            "rate": (tcp_ok / tcp_total) if tcp_total else None,
        },
        "all_ok": (ip_ok == ip_total) and (tcp_ok == tcp_total),
        "per_packet": per_packet,
        "note": (
            "IEC104 over TCP 的 APDU 不存在 IEC101 串行链路的独立 CRC，"
            "因此本项只验证 IP / TCP 校验和。"
        ),
    }


# ---------------------------------------------------------------------------
# 第三方解析（TShark）
# ---------------------------------------------------------------------------


def tshark_available() -> bool:
    """检查 ``tshark`` 是否可用。"""
    import shutil

    return shutil.which("tshark") is not None


def run_tshark(pcap_path: Path, timeout: int = 60) -> Dict[str, Any]:
    """用 ``tshark`` 做第三方独立解析。

    .. important::
       **未安装 tshark 时返回 ``status="Not Run"``** ——
       绝不把历史结果冒充本轮实测。

    Args:
        pcap_path: PCAP 文件路径。
        timeout: 超时秒数。

    Returns:
        解析结果字典（``status`` 为 ``"ok"`` / ``"Not Run"`` / ``"error"``）。
    """
    import shutil
    import subprocess

    if shutil.which("tshark") is None:
        return {
            "status": "Not Run",
            "reason": "本环境未安装 tshark",
            "command": "which tshark",
            "pcap": str(pcap_path),
        }
    cmd = [
        "tshark", "-r", str(pcap_path),
        "-T", "fields",
        "-e", "frame.number",
        "-e", "iec104.asdu_type_id",
        "-e", "iec104.cause_of_transmission",
        "-e", "iec104.ioa",
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "reason": f"tshark 超时（>{timeout}s）",
            "command": " ".join(cmd),
            "pcap": str(pcap_path),
        }
    return {
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "command": " ".join(cmd),
        "pcap": str(pcap_path),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


# ---------------------------------------------------------------------------
# 单案例协议验证汇总
# ---------------------------------------------------------------------------


def verify_case_pcap(pcap_path: Path) -> Dict[str, Any]:
    """对一个案例的 PCAP 做**全部协议层次**验证。

    Args:
        pcap_path: PCAP 文件路径。

    Returns:
        含五个层次的验证结果。
    """
    path = Path(pcap_path)
    if not path.exists():
        return {
            "status": "missing",
            "pcap": str(path),
            "note": "PCAP 未生成",
        }

    apdu = verify_apdu_structure(path)
    checksums = verify_checksums(path)
    tshark_result = run_tshark(path)

    # FlowValidator 六维 —— 由调用方传入原始结果；此处只做结构占位。
    return {
        "status": "ok",
        "pcap": str(path),
        "pcap_size_bytes": path.stat().st_size,
        "layer1_apdu_asdu_structure": apdu.to_dict(),
        "layer3_ip_tcp_checksum": checksums,
        "layer4_third_party_tshark": tshark_result,
        "note": (
            "layer2（FlowValidator 六维）与 layer5（真实 Socket 互操作）"
            "由各自的独立流程提供，此处不重复执行。"
        ),
    }


__all__ = [
    "ApduStructureResult",
    "run_tshark",
    "tshark_available",
    "verify_apdu_structure",
    "verify_case_pcap",
    "verify_checksums",
]
