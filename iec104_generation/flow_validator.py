"""IEC104 流级合规校验器。

对**已构造的 PCAP** 做自动化检查，输出可定位到具体报文位置的指标。

检查维度（对应验收指标表）：

===========================  ==========================================
指标                          检查内容
===========================  ==========================================
``field_compliance``         TypeID / COT / CA / IOA 等字段合法性
``apdu_compliance``          起始标识、长度字段、控制域
``message_order``            IEC104 状态转换与 N(S)/N(R) 连续性
``tcp_session``              Seq/Ack 连续性与方向连续性
``checksum``                 IP/TCP 校验和、长度字段
``flow_integrity``           双向会话是否完整
===========================  ==========================================

.. important::
   本模块**只报告问题，绝不修复**。协议异常型攻击中的非法字段会被原样
   标记为不合规，而不是被"自动纠正"。

序号方向约定
------------
IEC 60870-5-104 中，N(S) / N(R) 按**方向**独立维护：

* N(S) —— 本端**发送** I 帧的序号，每个方向独立从 0 开始递增。
* N(R) —— 本端已**接收**的对端 I 帧数量。因此 A→B 的 I 帧携带的 N(R)
  等于 B→A 方向已发送的 I 帧数。
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from scapy.all import Ether, IP

from .apdu_encoder import parse_apdu, u_function_name
from .asdu_encoder import parse_asdu
from .constants import (
    APCI_START,
    APDU_LENGTH_FIELD_COVERAGE,
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    ApduType,
    UNSUPPORTED_TYPE_IDS,
    UFrameFunction,
)
from .protocol_state import DataTransferState

#: 端点标识：(ip, port)
Endpoint = Tuple[str, int]


def _value_tolerance(type_id: int) -> float:
    """返回该 TypeID 的业务值在协议量化后的允许误差。

    * 归一化值 (M_ME_NA_1 / C_SE_NA_1) —— 16 位有符号，量化步长 1/32768，
      最大误差为半个步长。
    * 短浮点值 (M_ME_NC_1) —— 32 位 IEEE754，误差量级 1e-7。
    * 标度化值 / 累计量 —— 整数值，误差为 0。
    """
    from .constants import TypeID

    if type_id in (TypeID.M_ME_NA_1, TypeID.C_SE_NA_1):
        return 1.0 / 65536.0
    if type_id == TypeID.M_ME_NC_1:
        return 1e-6
    return 0.0


def _is_out_of_range(type_id: int, value) -> bool:
    """判断业务值是否超出该 TypeID 的协议合法范围。

    用于在错误消息中区分「编码错误」与「越界后被截断」。
    """
    from .constants import TypeID

    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    if type_id == TypeID.M_ME_NA_1 or type_id == TypeID.C_SE_NA_1:
        return not -1.0 <= float(value) <= 1.0
    if type_id == TypeID.M_ME_NB_1 or type_id == TypeID.C_SE_NB_1:
        return not -32768 <= int(value) <= 32767
    if type_id == TypeID.M_IT_NA_1:
        return not 0 <= int(value) <= 0xFFFFFFFF
    return False


# ---------------------------------------------------------------------------
# 独立的校验和验证（不依赖 scapy 的重算结果）
# ---------------------------------------------------------------------------


def _ones_complement_sum(data: bytes) -> int:
    """对字节串做反码求和（RFC 1071）。"""
    total = 0
    if len(data) % 2:
        data = data + b"\x00"
    for i in range(0, len(data), 2):
        total += (data[i] << 8) | data[i + 1]
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return total


def verify_ip_checksum(ip_bytes: bytes) -> Tuple[bool, int, int]:
    """独立验证 IPv4 头部校验和。

    Args:
        ip_bytes: 完整的 IP 层字节（含头部）。

    Returns:
        ``(是否通过, 声明值, 计算值)``。
    """
    if len(ip_bytes) < 20:
        return False, 0, 0
    header = bytearray(ip_bytes[:20])
    declared = struct.unpack("!H", bytes(header[10:12]))[0]
    header[10:12] = b"\x00\x00"
    computed = (~_ones_complement_sum(bytes(header))) & 0xFFFF
    return computed == declared, declared, computed


def verify_tcp_checksum(
    raw_frame: bytes, src_ip: str, dst_ip: str
) -> Tuple[bool, int, int]:
    """独立验证 TCP 校验和（含 IPv4 伪首部）。

    Args:
        raw_frame: 以 IP 头开始的完整帧字节（可含以太网头，会自动剥离）。
        src_ip: 源 IP（字符串形式）。
        dst_ip: 目的 IP（字符串形式）。

    Returns:
        ``(是否通过, 声明值, 计算值)``。
    """
    # 剥离以太网头（若存在）
    if len(raw_frame) >= 14 and raw_frame[12:14] == b"\x08\x00":
        raw_frame = raw_frame[14:]
    if len(raw_frame) < 20:
        return False, 0, 0
    ihl = (raw_frame[0] & 0x0F) * 4
    if ihl < 20 or len(raw_frame) < ihl + 20:
        return False, 0, 0
    tcp_bytes = bytearray(raw_frame[ihl:])
    declared = struct.unpack("!H", bytes(tcp_bytes[16:18]))[0]
    tcp_bytes[16:18] = b"\x00\x00"
    pseudo = (
        socket.inet_aton(src_ip)
        + socket.inet_aton(dst_ip)
        + struct.pack("!BBH", 0, 6, len(tcp_bytes))
    )
    computed = (~_ones_complement_sum(pseudo + bytes(tcp_bytes))) & 0xFFFF
    return computed == declared, declared, computed


# ---------------------------------------------------------------------------
# 结果数据结构
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """单个检查点的结果。"""

    #: 所属维度。
    dimension: str
    #: 检查描述。
    name: str
    #: 是否通过。
    passed: bool
    #: 所属包序号（-1 表示流级检查）。
    packet_index: int = -1
    #: 失败详情。
    message: str = ""
    #: 严重级别。
    severity: str = "error"

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "dimension": self.dimension,
            "name": self.name,
            "passed": self.passed,
            "packet_index": self.packet_index,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass
class PacketIssue:
    """单个包上发现的问题（检查失败的汇总视图）。"""

    packet_index: int
    dimension: str
    message: str
    severity: str = "error"

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "packet_index": self.packet_index,
            "dimension": self.dimension,
            "message": self.message,
            "severity": self.severity,
        }

    def __str__(self) -> str:
        """可读表示。"""
        return f"[{self.severity}] pkt[{self.packet_index}] {self.dimension}: {self.message}"


@dataclass
class PacketReport:
    """单个包的检查结果。"""

    packet_index: int
    src: str = ""
    dst: str = ""
    src_port: int = 0
    dst_port: int = 0
    tcp_flags: str = ""
    seq: int = 0
    ack: int = 0
    payload_len: int = 0
    apdu_type: Optional[str] = None
    n_s: Optional[int] = None
    n_r: Optional[int] = None
    u_function: Optional[str] = None
    asdu: Optional[Dict] = None
    issues: List[PacketIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """该包是否无 error 级别问题。"""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "packet_index": self.packet_index,
            "src": self.src,
            "dst": self.dst,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "tcp_flags": self.tcp_flags,
            "seq": self.seq,
            "ack": self.ack,
            "payload_len": self.payload_len,
            "apdu_type": self.apdu_type,
            "n_s": self.n_s,
            "n_r": self.n_r,
            "u_function": self.u_function,
            "asdu": self.asdu,
            "ok": self.ok,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class FlowReport:
    """单条流的检查结果。"""

    flow_index: int
    packet_count: int = 0
    endpoints: str = ""
    rates: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    packets: List[PacketReport] = field(default_factory=list)
    flow_issues: List[PacketIssue] = field(default_factory=list)
    protocol_state: Optional[Dict] = None

    @property
    def overall_rate(self) -> float:
        """总体合规率（各维度检查点的加权通过率）。"""
        total_pass = sum(p for p, _ in self.counts.values())
        total_all = sum(t for _, t in self.counts.values())
        if total_all == 0:
            return 0.0
        return total_pass / total_all

    @property
    def ok(self) -> bool:
        """流是否完全合规。"""
        return all(r == 1.0 for r in self.rates.values())

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "flow_index": self.flow_index,
            "endpoints": self.endpoints,
            "packet_count": self.packet_count,
            "overall_rate": self.overall_rate,
            "rates": self.rates,
            "counts": {k: {"passed": p, "total": t} for k, (p, t) in self.counts.items()},
            "flow_issues": [i.to_dict() for i in self.flow_issues],
            "protocol_state": self.protocol_state,
            "packets": [p.to_dict() for p in self.packets],
        }


# ---------------------------------------------------------------------------
# 校验器
# ---------------------------------------------------------------------------


class _FlowState:
    """流级校验的内部状态。"""

    def __init__(self) -> None:
        self.endpoints: List[Endpoint] = []
        self.next_seq: Dict[Endpoint, int] = {}
        self.last_ns: Dict[Endpoint, Optional[int]] = {}
        self.transfer_state = DataTransferState.STOPPED
        self.transitions: List[str] = []
        #: 按出现顺序记录的 I 帧 ASDU 原始字节（用于场景意图比对）。
        self.iframe_asdus: List[Tuple[int, bytes]] = []
        #: 本次 STARTDT 会话内、各方向的 I 帧计数（STOPDT con 时清零）。
        self.iframe_count: Dict[Endpoint, int] = {}
        #: 整条流内、各方向的 I 帧累计计数（不清零）。
        self.iframe_total: Dict[Endpoint, int] = {}

    def peer(self, endpoint: Endpoint) -> Optional[Endpoint]:
        """返回对端端点。"""
        if endpoint not in self.endpoints or len(self.endpoints) < 2:
            return None
        return self.endpoints[1 - self.endpoints.index(endpoint)]

    def snapshot(self) -> Dict:
        """返回状态快照。"""
        return {
            "transfer_state": self.transfer_state.value,
            "endpoints": [f"{ip}:{port}" for ip, port in self.endpoints],
            "last_ns": {f"{e[0]}:{e[1]}": v for e, v in self.last_ns.items()},
            "iframe_count": {f"{e[0]}:{e[1]}": v for e, v in self.iframe_total.items()},
            "transitions": list(self.transitions),
        }


class FlowValidator:
    """IEC104 流校验器。"""

    DIMENSIONS = (
        "field_compliance",
        "apdu_compliance",
        "message_order",
        "tcp_session",
        "checksum",
        "flow_integrity",
    )

    def validate_flow(
        self,
        packets: Sequence[object],
        flow_index: int = 0,
        scenario: Optional[object] = None,
    ) -> FlowReport:
        """校验一条流。

        Args:
            packets: 包序列。
            flow_index: 流序号。
            scenario: 可选的场景定义。提供后会额外做「结构化意图 vs 线路
                字节」的一致性比对——用于发现非严格模式下被截断的越界字段。
        """
        report = FlowReport(flow_index=flow_index, packet_count=len(packets))
        if not packets:
            report.flow_issues.append(
                PacketIssue(-1, "flow_integrity", "流为空，没有任何数据包")
            )
            report.counts = {d: (0, 0) for d in self.DIMENSIONS}
            report.rates = {d: 0.0 for d in self.DIMENSIONS}
            return report

        report.endpoints = self._describe_endpoints(packets)
        state = _FlowState()
        checks: List[CheckResult] = []

        for idx, pkt in enumerate(packets):
            normalized, raw = self._normalize(pkt)
            pkg_report, pkg_checks = self._validate_packet(normalized, raw, idx, state)
            report.packets.append(pkg_report)
            checks.extend(pkg_checks)

        flow_checks = self._check_flow_integrity(packets, state, report)
        checks.extend(flow_checks)

        # --- 场景意图比对（可选） ---
        if scenario is not None:
            checks.extend(self._check_scenario_intent(scenario, state, report))

        # --- 汇总 ---
        counters: Dict[str, List[int]] = {d: [0, 0] for d in self.DIMENSIONS}
        for check in checks:
            if check.dimension not in counters:
                continue
            counters[check.dimension][1] += 1
            if check.passed or check.severity != "error":
                counters[check.dimension][0] += 1

        report.counts = {k: (v[0], v[1]) for k, v in counters.items()}
        report.rates = {
            k: (v[0] / v[1] if v[1] else 0.0) for k, v in counters.items()
        }
        report.protocol_state = state.snapshot()
        return report

    # -- 内部工具 -------------------------------------------------------

    @staticmethod
    def _normalize(pkt) -> Tuple[object, bytes]:
        """把包规范化为「已计算校验和」的形式。

        scapy 在内存中的包其 ``chksum`` 字段为 None，直到被序列化才计算。
        本方法先序列化再重新解析，从而拿到真实的校验和值。
        """
        raw = bytes(pkt)
        if pkt.haslayer("Ether"):
            return Ether(raw), raw
        return IP(raw), raw

    @staticmethod
    def _describe_endpoints(packets: Sequence[object]) -> str:
        """描述流的两端。"""
        first = packets[0]
        if first.haslayer("IP") and first.haslayer("TCP"):
            return (
                f"{first['IP'].src}:{first['TCP'].sport} <-> "
                f"{first['IP'].dst}:{first['TCP'].dport}"
            )
        return "unknown"

    # -- 单包检查 -------------------------------------------------------

    def _validate_packet(self, pkt, raw: bytes, idx: int, state: _FlowState):
        """检查单个包，返回 (包报告, 检查点列表)。"""
        pr = PacketReport(packet_index=idx)
        checks: List[CheckResult] = []

        def record(dimension: str, name: str, passed: bool,
                   message: str = "", severity: str = "error") -> None:
            """记录一个检查点，失败时同时追加到包报告。"""
            checks.append(CheckResult(dimension, name, passed, idx, message, severity))
            if not passed:
                pr.issues.append(PacketIssue(idx, dimension, message, severity))

        if not pkt.haslayer("IP"):
            record("checksum", "存在 IP 层", False, "包不包含 IP 层")
            return pr, checks
        if not pkt.haslayer("TCP"):
            record("tcp_session", "存在 TCP 层", False, "包不包含 TCP 层")
            return pr, checks

        ip = pkt["IP"]
        tcp = pkt["TCP"]
        pr.src = ip.src
        pr.dst = ip.dst
        pr.src_port = int(tcp.sport)
        pr.dst_port = int(tcp.dport)
        pr.tcp_flags = str(tcp.flags)
        pr.seq = int(tcp.seq)
        pr.ack = int(tcp.ack)

        payload = bytes(tcp.payload)
        pr.payload_len = len(payload)

        self._check_ip_layer(pkt, idx, pr, record)
        self._check_tcp_layer(pkt, idx, pr, record)
        self._check_tcp_sequence(pkt, idx, pr, state, record)
        if payload:
            endpoint: Endpoint = (ip.src, int(tcp.sport))
            self._check_apdu(payload, idx, pr, state, endpoint, record)
        return pr, checks

    def _check_ip_layer(self, pkt, idx: int, pr: PacketReport, record) -> None:
        """检查 IP 层的长度与校验和。"""
        ip = pkt["IP"]
        ip_bytes = bytes(ip)
        if ip.len is None:
            record("checksum", "IP 长度字段存在", False, "IP 长度字段缺失")
        else:
            record(
                "checksum",
                "IP 长度字段一致",
                int(ip.len) == len(ip_bytes),
                f"IP 长度字段 {int(ip.len)} 与实际 IP 层长度 {len(ip_bytes)} 不一致",
            )
        ok, declared, computed = verify_ip_checksum(ip_bytes)
        record(
            "checksum",
            "IP 校验和正确",
            ok,
            f"IP 校验和不匹配: 声明 {declared:#06x} 重算 {computed:#06x}",
        )

    def _check_tcp_layer(self, pkt, idx: int, pr: PacketReport, record) -> None:
        """检查 TCP 层的长度与校验和。"""
        tcp = pkt["TCP"]
        tcp_bytes = bytes(tcp)
        header_len = (int(tcp.dataofs) if tcp.dataofs is not None else 5) * 4
        expected_len = header_len + pr.payload_len
        record(
            "checksum",
            "TCP 段长度一致",
            len(tcp_bytes) == expected_len,
            f"TCP 段长度 {len(tcp_bytes)} 与 头长 {header_len} + 负载 "
            f"{pr.payload_len} 不一致",
        )
        ok, declared, computed = verify_tcp_checksum(bytes(pkt), pr.src, pr.dst)
        record(
            "checksum",
            "TCP 校验和正确",
            ok,
            f"TCP 校验和不匹配: 声明 {declared:#06x} 重算 {computed:#06x}",
        )

    def _check_tcp_sequence(self, pkt, idx: int, pr: PacketReport,
                            state: _FlowState, record) -> None:
        """检查 TCP Seq/Ack 的连续性与方向连续性。"""
        tcp = pkt["TCP"]
        flags = str(tcp.flags)
        seq = int(tcp.seq)
        ack = int(tcp.ack)
        payload_len = pr.payload_len
        endpoint: Endpoint = (pkt["IP"].src, int(tcp.sport))

        # --- 端点识别 ---
        if not state.endpoints:
            state.endpoints.append(endpoint)
        elif endpoint not in state.endpoints:
            if len(state.endpoints) == 1:
                state.endpoints.append(endpoint)
            else:
                record(
                    "tcp_session",
                    "端点属于同一流",
                    False,
                    f"出现了流外的第三个端点 {endpoint[0]}:{endpoint[1]}",
                )
                return

        # --- Seq 连续性 ---
        consumed = payload_len + (1 if ("S" in flags or "F" in flags) else 0)
        expected_seq = state.next_seq.get(endpoint)
        if expected_seq is None:
            state.next_seq[endpoint] = seq + consumed
            record("tcp_session", "Seq 起始值记录", True)
        else:
            record(
                "tcp_session",
                "Seq 连续",
                seq == expected_seq,
                f"Seq 不连续: 期望 {expected_seq} 实际 {seq}（差值 {seq - expected_seq}）",
            )
            state.next_seq[endpoint] = seq + consumed

        # --- Ack 连续性 ---
        if "A" in flags:
            peer = state.peer(endpoint)
            expected_ack = state.next_seq.get(peer) if peer else None
            if peer is None or expected_ack is None:
                record("tcp_session", "Ack 起始值记录", True)
            else:
                record(
                    "tcp_session",
                    "Ack 连续",
                    ack == expected_ack,
                    f"Ack 不连续: 期望 {expected_ack} 实际 {ack}"
                    f"（对端 {peer[0]}:{peer[1]}）",
                )

    def _check_apdu(self, payload: bytes, idx: int, pr: PacketReport,
                    state: _FlowState, endpoint: Endpoint, record) -> None:
        """检查 APDU / ASDU 结构与字段。"""
        record(
            "apdu_compliance",
            "APCI 起始标识正确",
            payload.startswith(bytes([APCI_START])),
            f"负载未以 APCI 起始标识 0x{APCI_START:02X} 开始",
        )
        if not payload.startswith(bytes([APCI_START])) or len(payload) < 2:
            return

        declared = payload[1]
        record(
            "apdu_compliance",
            "APDU 长度字段在合法范围",
            APDU_MIN_LEN <= declared <= APDU_MAX_LEN,
            f"APDU 长度字段 {declared} 超出合法范围 "
            f"{APDU_MIN_LEN}..{APDU_MAX_LEN}",
        )

        actual_apdu_len = APDU_LENGTH_FIELD_COVERAGE + len(payload) - 6
        record(
            "apdu_compliance",
            "APDU 长度字段与实际一致",
            declared == actual_apdu_len,
            f"APDU 长度字段 {declared} 与实际长度 {actual_apdu_len} 不一致",
        )

        try:
            parsed = parse_apdu(payload)
        except Exception as exc:  # noqa: BLE001 —— 需要把任何解析错误都报告出来
            record("apdu_compliance", "APDU 可解析", False, f"APDU 解析失败: {exc}")
            return
        record("apdu_compliance", "APDU 可解析", True)

        pr.apdu_type = parsed.apdu_type.name
        pr.n_s = parsed.n_s
        pr.n_r = parsed.n_r
        if parsed.apdu_type == ApduType.U:
            self._check_u_frame(parsed, idx, pr, state, record)
        elif parsed.apdu_type == ApduType.S:
            self._check_s_frame(parsed, idx, pr, state, endpoint, record)
        elif parsed.apdu_type == ApduType.I:
            self._check_i_frame(parsed, idx, pr, state, endpoint, record)

    def _check_u_frame(self, parsed, idx: int, pr: PacketReport,
                       state: _FlowState, record) -> None:
        """检查 U 帧的状态转换。"""
        fn = parsed.u_function
        pr.u_function = u_function_name(fn)
        if fn is None:
            record("message_order", "U 帧含功能码", False, "U 帧缺少功能码")
            return
        record("message_order", "U 帧含功能码", True)

        transitions = {
            UFrameFunction.STARTDT_ACT: "STARTDT act",
            UFrameFunction.STARTDT_CON: "STARTDT con",
            UFrameFunction.STOPDT_ACT: "STOPDT act",
            UFrameFunction.STOPDT_CON: "STOPDT con",
            UFrameFunction.TESTFR_ACT: "TESTFR act",
            UFrameFunction.TESTFR_CON: "TESTFR con",
        }
        state.transitions.append(f"[{idx}] {transitions.get(fn, f'U(0x{fn:02X})')}")

        if fn == UFrameFunction.STARTDT_CON:
            state.transfer_state = DataTransferState.STARTED
        elif fn == UFrameFunction.STOPDT_CON:
            state.transfer_state = DataTransferState.STOPPED
            # STOPDT con 之后数据传输停止，再次 STARTDT act 时 I 帧序号
            # 会从 0 重新开始（IEC 60870-5-104 §5）。
            state.last_ns.clear()
            state.iframe_count.clear()

    def _check_s_frame(self, parsed, idx: int, pr: PacketReport,
                       state: _FlowState, endpoint: Endpoint, record) -> None:
        """检查 S 帧的 N(R) 合理性。

        S 帧的 N(R) = **对端已发送的 I 帧数**（IEC 60870-5-104 §5）。
        """
        if parsed.n_r is None:
            record("message_order", "S 帧含 N(R)", False, "S 帧缺少 N(R)")
            return
        peer = state.peer(endpoint)
        expected = state.iframe_count.get(peer, 0) if peer else 0
        record(
            "message_order",
            "S 帧 N(R) 正确",
            parsed.n_r == expected,
            f"S 帧 N(R) {parsed.n_r} 与期望 {expected} 不符"
            f"（对端 {peer[0] if peer else '?'}:{peer[1] if peer else '?'}）",
        )

    def _check_i_frame(self, parsed, idx: int, pr: PacketReport,
                       state: _FlowState, endpoint: Endpoint, record) -> None:
        """检查 I 帧的 N(S)/N(R) 与 ASDU 字段。"""
        if parsed.n_s is None or parsed.n_r is None:
            record("message_order", "I 帧含 N(S)/N(R)", False, "I 帧缺少 N(S) 或 N(R)")
            return
        record("message_order", "I 帧含 N(S)/N(R)", True)

        direction = endpoint
        peer = state.peer(direction)

        # --- N(S) 按方向连续性 ---
        last_ns = state.last_ns.get(direction)
        if last_ns is None:
            # 本方向的首个 I 帧：N(S) 必须从 0 开始。
            # IEC 60870-5-104 §5：每次 STARTDT act 后 I 帧序号从 0 重新开始。
            record(
                "message_order",
                "N(S) 从 0 开始",
                parsed.n_s == 0,
                f"I 帧 N(S) 起始值异常（方向 {direction[0]}:{endpoint[1]}）: "
                f"期望 0 实际 {parsed.n_s}",
            )
        else:
            expected_ns = (last_ns + 1) % 32768
            record(
                "message_order",
                "N(S) 连续",
                parsed.n_s == expected_ns,
                f"I 帧 N(S) 不连续（方向 {direction[0]}:{direction[1]}）: "
                f"期望 {expected_ns} 实际 {parsed.n_s}",
            )
        state.last_ns[direction] = parsed.n_s

        # --- N(R) 校验 ---
        expected_nr = state.iframe_count.get(peer, 0) if peer else 0
        record(
            "message_order",
            "N(R) 正确",
            parsed.n_r == expected_nr,
            f"I 帧 N(R) {parsed.n_r} 与期望 {expected_nr} 不符"
            f"（对端 {peer[0] if peer else '?'}:{peer[1] if peer else '?'}）",
        )

        state.iframe_count[direction] = state.iframe_count.get(direction, 0) + 1
        state.iframe_total[direction] = state.iframe_total.get(direction, 0) + 1
        state.iframe_asdus.append((idx, parsed.asdu_bytes))

        # --- 状态转换：STARTDT 之前不能有 I 帧 ---
        record(
            "message_order",
            "STARTDT 已启用数据传输",
            state.transfer_state == DataTransferState.STARTED,
            "在 STARTDT con 之前出现 I 帧，违反 IEC 60870-5-104 §5.2",
        )

        # --- ASDU ---
        if not parsed.asdu_bytes:
            record("field_compliance", "I 帧携带 ASDU", False, "I 帧缺少 ASDU")
            return
        record("field_compliance", "I 帧携带 ASDU", True)

        try:
            asdu = parse_asdu(parsed.asdu_bytes)
        except Exception as exc:  # noqa: BLE001
            record("field_compliance", "ASDU 可解析", False, f"ASDU 解析失败: {exc}")
            return
        record("field_compliance", "ASDU 可解析", True)

        pr.asdu = {
            "type_id": asdu.type_id,
            "sq": asdu.sq,
            "num_objects": asdu.num_objects,
            "cot": asdu.cot,
            "negated": asdu.negated,
            "test": asdu.test,
            "originator": asdu.originator,
            "ca": asdu.ca,
            "ioa": asdu.ioa,
            "elements": asdu.elements,
        }

        for warning in asdu.warnings:
            record("field_compliance", "ASDU 元素可解码", True, warning, "warning")

        record("field_compliance", "TypeID 合法",
               1 <= asdu.type_id <= 255, f"TypeID 越界: {asdu.type_id}")
        if asdu.type_id in UNSUPPORTED_TYPE_IDS:
            record(
                "field_compliance",
                "TypeID 已实现",
                False,
                f"TypeID {asdu.type_id} ({UNSUPPORTED_TYPE_IDS[asdu.type_id]}) "
                f"属于未实现类型",
                "warning",
            )
        record("field_compliance", "COT 合法", 0 <= asdu.cot <= 63,
               f"COT 原因码越界: {asdu.cot}")
        record("field_compliance", "CA 合法", 0 <= asdu.ca <= 65535,
               f"CA 越界: {asdu.ca}")
        record("field_compliance", "IOA 合法", 0 <= asdu.ioa <= 16777215,
               f"IOA 越界: {asdu.ioa}")
        record("field_compliance", "OA 合法", 0 <= asdu.originator <= 255,
               f"OA 越界: {asdu.originator}")
        record("field_compliance", "VSQ 对象数合法",
               not (asdu.sq and asdu.num_objects == 0),
               "SQ=1 但对象数为 0", "warning")

    # -- 流级检查 -------------------------------------------------------

    def _check_flow_integrity(self, packets: Sequence[object], state: _FlowState,
                              report: FlowReport) -> List[CheckResult]:
        """检查流的完整性：握手、双向性、挥手、传输启动。"""
        checks: List[CheckResult] = []

        def record(name: str, passed: bool, message: str = "",
                   severity: str = "error") -> None:
            """记录一个流级检查点。"""
            checks.append(
                CheckResult("flow_integrity", name, passed, -1, message, severity)
            )
            if not passed:
                report.flow_issues.append(
                    PacketIssue(-1, "flow_integrity", message, severity)
                )

        flags_seen = []
        for pkt in packets:
            if pkt.haslayer("TCP"):
                flags_seen.append(str(pkt["TCP"].flags))

        has_syn = any("S" in f and "A" not in f for f in flags_seen)
        has_syn_ack = any("S" in f and "A" in f for f in flags_seen)
        has_fin = any("F" in f for f in flags_seen)

        record(
            "TCP 三次握手完整",
            has_syn and has_syn_ack,
            f"缺少完整的 TCP 三次握手 (SYN={has_syn}, SYN-ACK={has_syn_ack})",
        )

        directions = set()
        for pkt in packets:
            if pkt.haslayer("IP") and pkt.haslayer("TCP"):
                directions.add((pkt["IP"].src, int(pkt["TCP"].sport)))
        record(
            "流是双向的",
            len(directions) >= 2,
            f"流不是双向的，只出现了 {len(directions)} 个方向",
        )

        record("TCP 关闭完整", has_fin, "缺少 TCP 关闭 (FIN)")

        u_funcs = [p.u_function for p in report.packets if p.u_function]
        record(
            "STARTDT act/con 传输启动过程完整",
            "STARTDT_ACT" in u_funcs and "STARTDT_CON" in u_funcs,
            "缺少完整的 STARTDT act/con 传输启动过程",
        )
        return checks

    # -- 场景意图比对 ----------------------------------------------------

    def _check_scenario_intent(self, scenario, state: _FlowState,
                               report: FlowReport) -> List[CheckResult]:
        """比对「结构化场景意图」与「线路上的实际字节」。

        非严格模式下，越界的 CA / IOA / 业务值会被按线路位宽截断后编码。
        这类异常**不会**在字节层面留下痕迹（任何 3 字节 IOA 都是合法字节），
        因此必须把场景 JSON 与 PCAP 对照才能发现。本方法正是做这件事。

        同时检查 N(S) 覆盖值是否真的出现在线路上。
        """
        checks: List[CheckResult] = []

        def record(name: str, passed: bool, message: str = "",
                   severity: str = "error") -> None:
            """记录一个检查点。"""
            checks.append(
                CheckResult("field_compliance", name, passed, -1, message, severity)
            )
            if not passed:
                report.flow_issues.append(
                    PacketIssue(-1, "field_compliance", message, severity)
                )

        from .constants import TypeID
        from .schema import EventKind

        # 收集场景中的 I 帧意图（按事件顺序）
        intended = [
            (idx, event)
            for idx, event in enumerate(scenario.events)
            if event.kind == EventKind.CONTROL and event.asdu is not None
        ]
        actual = list(state.iframe_asdus)

        if len(intended) != len(actual):
            record(
                "I 帧数量与场景一致",
                False,
                f"场景定义了 {len(intended)} 个 I 帧，线路上出现 {len(actual)} 个",
            )
            return checks
        record("I 帧数量与场景一致", True)

        for (event_idx, event), (pkt_idx, asdu_bytes) in zip(intended, actual):
            want = event.asdu
            parsed = parse_asdu(asdu_bytes)

            # --- CA 一致性 ---
            # 注意：这里比较的是**声明值**与**线路值**，不做掩码。
            # 若声明值越界（如 CA > 65535），线路上不可能出现该值，
            # 检查必然失败——这正是要检出的协议异常。
            record(
                f"事件[{event_idx}] CA 与线路一致",
                parsed.ca == want.ca,
                f"事件[{event_idx}] 声明 CA={want.ca}，线路上 CA={parsed.ca}"
                + (
                    f"（声明值越界，已按 16 位截断为 {want.ca & 0xFFFF}）"
                    if want.ca > 0xFFFF
                    else ""
                ),
            )

            # --- IOA 一致性 ---
            record(
                f"事件[{event_idx}] IOA 与线路一致",
                parsed.ioa == want.ioa,
                f"事件[{event_idx}] 声明 IOA={want.ioa}，线路上 IOA={parsed.ioa}"
                + (
                    f"（声明值越界，已按 24 位截断为 {want.ioa & 0xFFFFFF}）"
                    if want.ioa > 0xFFFFFF
                    else ""
                ),
            )

            # --- TypeID / COT / OA 一致性 ---
            record(
                f"事件[{event_idx}] TypeID 与线路一致",
                parsed.type_id == want.type_id,
                f"事件[{event_idx}] 声明 TypeID={want.type_id}，"
                f"线路上 TypeID={parsed.type_id}",
            )
            record(
                f"事件[{event_idx}] COT 与线路一致",
                parsed.cot == want.cot,
                f"事件[{event_idx}] 声明 COT={want.cot}，线路上 COT={parsed.cot}",
            )
            record(
                f"事件[{event_idx}] OA 与线路一致",
                parsed.originator == want.originator,
                f"事件[{event_idx}] 声明 OA={want.originator}，"
                f"线路上 OA={parsed.originator}",
            )

            # --- 业务值一致性 ---
            value_ok, value_msg = self._check_value_intent(want, parsed)
            record(
                f"事件[{event_idx}] 业务值与线路一致",
                value_ok,
                value_msg,
            )

            # --- 总召唤命令的 QOI 一致性 ---
            # QOI 是 IOA 之后的独立 1 字节，不属于 COT，也不属于业务值，
            # 因此必须单独比对（否则声明的 QOI 错误不会被发现）。
            if want.type_id == int(TypeID.C_IC_NA_1):
                wire_qoi = (parsed.elements or {}).get("qoi")
                record(
                    f"事件[{event_idx}] QOI 与线路一致",
                    wire_qoi == want.quality,
                    f"事件[{event_idx}] 声明 QOI={want.quality}，"
                    f"线路上 QOI={wire_qoi}",
                )

            # --- N(S) 覆盖一致性 ---
            if want.ns_override is not None:
                pkt_report = report.packets[pkt_idx]
                record(
                    f"事件[{event_idx}] N(S) 覆盖值已生效",
                    pkt_report.n_s == want.ns_override,
                    f"事件[{event_idx}] 声明 N(S)={want.ns_override}，"
                    f"线路上 N(S)={pkt_report.n_s}",
                )

        return checks

    @staticmethod
    def _check_value_intent(want, parsed) -> Tuple[bool, str]:
        """比对业务值的「场景声明」与「线路解码」。

        越界的归一化值 / 标度化值在非严格模式下被截断，解码结果与声明
        不一致——这正是需要被检出的协议异常。
        """
        value = want.value
        if value is None:
            return True, ""

        elements = parsed.elements or {}
        actual = elements.get("value")
        if actual is None:
            return True, ""

        # 浮点值允许极小的表示误差。
        # 归一化值 (NVA) 在协议上只有 16 位分辨率，量化步长为 1/32768，
        # 因此最大量化误差为半个步长。短浮点值 (FLT) 是 32 位 IEEE754，
        # 误差更小。这里统一按「协议量化步长」给出容差。
        if isinstance(value, (int, float)) and isinstance(actual, (int, float)):
            tolerance = _value_tolerance(want.type_id)
            if abs(float(actual) - float(value)) <= tolerance:
                return True, ""
        elif actual == value:
            return True, ""

        return (
            False,
            f"事件声明业务值={value!r}，线路上解码得到 {actual!r}"
            + ("（越界值被截断）" if _is_out_of_range(want.type_id, value) else ""),
        )