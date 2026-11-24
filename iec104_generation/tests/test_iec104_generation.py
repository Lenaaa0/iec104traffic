"""IEC104 生成模块的 pytest 测试套件。

覆盖验收要求的 12 个方面：

1. 正常 TCP 三次握手
2. IEC104 STARTDT act/con
3. I-frame ASDU 传输（M_ME_NB_1 / M_ME_NA_1 / M_SP_NA_1 / M_ME_NC_1）
4. S-frame 确认
5. STOPDT act/con
6. TCP Seq/Ack 连续性
7. IEC104 N(S)/N(R) 连续性
8. APDU 长度检查
9. IP/TCP 校验和检查
10. PCAP 解析与反向解码
11. 非法字段输入的拒绝机制
12. 多条 Flow 的批量生成与评估

.. note::
   本套件**不会**为了让测试通过而放宽协议校验条件。协议异常型攻击
   样本被断言为「必须被检出」，而不是「必须合规」。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import List

import pytest
from scapy.all import IP, TCP, Ether, Raw

from iec104_generation import (
    AsduEvent,
    AttackCategory,
    AttackEvent,
    AttackScenario,
    ControlFunctionEvent,
    Direction,
    EventKind,
)
from iec104_generation.apdu_encoder import (
    ApduEncodingError,
    _pack_control,
    _unpack_control,
    encode_i_frame,
    encode_s_frame,
    encode_u_frame,
    parse_apdu,
    u_function_name,
)
from iec104_generation.asdu_encoder import (
    AsduEncodingError,
    encode_asdu,
    parse_asdu,
)
from iec104_generation.constants import (
    APCI_START,
    APDU_LENGTH_FIELD_COVERAGE,
    APDU_MAX_LEN,
    APDU_MIN_LEN,
    ApduType,
    CotCause,
    N_SEQ_MODULO,
    TypeID,
    UFrameFunction,
)
from iec104_generation.evaluator import Evaluator
from iec104_generation.event_generator import ScenarioEncoder
from iec104_generation.event_validator import (
    EventValidator,
    validate_scenario_dict,
)
from iec104_generation.flow_validator import (
    FlowValidator,
    verify_ip_checksum,
    verify_tcp_checksum,
)
from iec104_generation.pcap_writer import (
    read_pcap,
    read_pcap_meta,
    split_flows,
    write_pcap,
)
from iec104_generation.schema import ATTACK_SCENARIO_SCHEMA, validate_against_schema
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder
from iec104_generation.verify_against_pyiec104 import (
    check_cot_causes,
    check_qoi,
    check_type_ids,
)

# ---------------------------------------------------------------------------
# 路径与公共常量
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
NORMAL_FIXTURE = FIXTURES_DIR / "iec104_normal_session.json"
REPLAY_FIXTURE = FIXTURES_DIR / "iec104_telemetry_replay_attack.json"
VIOLATION_FIXTURE = FIXTURES_DIR / "iec104_protocol_violation_attack.json"

CLIENT_IP = "192.168.10.10"
SERVER_IP = "192.168.10.20"
CLIENT_PORT = 45001
SERVER_PORT = 2404


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def _make_builder() -> TcpFlowBuilder:
    """构造一个标准的控制站 -> 被控站 TCP 流构造器。"""
    return TcpFlowBuilder(
        client=TcpEndpoint(ip=CLIENT_IP, port=CLIENT_PORT),
        server=TcpEndpoint(ip=SERVER_IP, port=SERVER_PORT),
        client_isn=1000,
        server_isn=5000,
        base_timestamp=1_700_000_000.0,
    )


def _load_fixture(path: Path) -> AttackScenario:
    """加载一个 fixture 场景。"""
    return AttackScenario.load(path)


def _payload_packets(packets) -> List:
    """筛出携带 TCP 负载的包（I/S/U 帧）。"""
    return [p for p in packets if p.haslayer("TCP") and len(bytes(p["TCP"].payload)) > 0]


def _apdu_payloads(packets) -> List[bytes]:
    """提取所有携带负载的包的 TCP 负载字节。"""
    return [bytes(p["TCP"].payload) for p in packets if p.haslayer("TCP")
            and len(bytes(p["TCP"].payload)) > 0]


def _materialize(pkt):
    """把内存中的 scapy 包「实体化」。

    scapy 在内存中的包，其 ``IP.len`` / ``TCP.dataofs`` / ``chksum``
    等字段为 ``None``，只有在序列化时才会被计算出来。因此需要检查这些
    字段的测试必须先把包序列化再重新解析。
    """
    raw = bytes(pkt)
    if pkt.haslayer("Ether"):
        return Ether(raw)
    return IP(raw)


# ---------------------------------------------------------------------------
# 1. TCP 三次握手
# ---------------------------------------------------------------------------


class TestTcpHandshake:
    """TCP 三次握手的正确性。"""

    def test_handshake_packet_count_and_order(self) -> None:
        """握手产生 3 个包，标志依次为 S / SA / A。"""
        builder = _make_builder()
        builder.handshake()
        packets = builder.packets
        assert len(packets) == 3
        assert str(packets[0]["TCP"].flags) == "S"
        assert str(packets[1]["TCP"].flags) == "SA"
        assert str(packets[2]["TCP"].flags) == "A"

    def test_handshake_sequence_numbers(self) -> None:
        """SYN / SYN-ACK / ACK 的 Seq/Ack 严格对应。"""
        builder = _make_builder()
        builder.handshake()
        syn, syn_ack, ack = builder.packets

        assert syn["TCP"].seq == 1000
        assert syn["TCP"].ack == 0
        assert syn["TCP"].sport == CLIENT_PORT
        assert syn["TCP"].dport == SERVER_PORT

        assert syn_ack["TCP"].seq == 5000
        assert syn_ack["TCP"].ack == 1001
        assert syn_ack["TCP"].sport == SERVER_PORT
        assert syn_ack["TCP"].dport == CLIENT_PORT

        assert ack["TCP"].seq == 1001
        assert ack["TCP"].ack == 5001
        assert ack["TCP"].sport == CLIENT_PORT
        assert ack["TCP"].dport == SERVER_PORT

    def test_handshake_addresses_are_directional(self) -> None:
        """两个方向的源/目的地址与端口互换。"""
        builder = _make_builder()
        builder.handshake()
        syn, syn_ack, _ = builder.packets
        assert syn["IP"].src == CLIENT_IP and syn["IP"].dst == SERVER_IP
        assert syn_ack["IP"].src == SERVER_IP and syn_ack["IP"].dst == CLIENT_IP

    def test_handshake_timestamps_increase(self) -> None:
        """时间戳单调递增。"""
        builder = _make_builder()
        builder.handshake()
        times = [float(p.time) for p in builder.packets]
        assert times == sorted(times)
        assert times[0] >= 1_700_000_000.0

    def test_teardown_is_four_way(self) -> None:
        """挥手为 FIN / FIN-ACK / ACK，FIN 各占用 1 个序号。"""
        builder = _make_builder()
        builder.handshake()
        builder.teardown()
        tail = builder.packets[-3:]
        assert str(tail[0]["TCP"].flags) == "FA"
        assert str(tail[1]["TCP"].flags) == "FA"
        assert str(tail[2]["TCP"].flags) == "A"
        # FIN 占用的序号体现在下一次发送的 Seq 上
        assert tail[2]["TCP"].seq == tail[0]["TCP"].seq + 1
        assert tail[2]["TCP"].ack == tail[1]["TCP"].seq + 1


# ---------------------------------------------------------------------------
# 2 & 5. STARTDT / STOPDT 控制过程
# ---------------------------------------------------------------------------


class TestControlFunctions:
    """U 帧控制过程。"""

    def test_startdt_act_con_bytes(self) -> None:
        """STARTDT act/con 的字节与控制域符合规范。

        控制域第 1 字节取 IEC 60870-5-104 表 5 的规范值：
        STARTDT act = 0x07，STARTDT con = 0x0B。
        """
        act = encode_u_frame(int(UFrameFunction.STARTDT_ACT))
        con = encode_u_frame(int(UFrameFunction.STARTDT_CON))

        assert act[0] == APCI_START
        assert act[1] == APDU_LENGTH_FIELD_COVERAGE
        assert len(act) == 6
        assert act == b"\x68\x04\x07\x00\x00\x00"
        assert con == b"\x68\x04\x0b\x00\x00\x00"

        parsed_act = parse_apdu(act)
        assert parsed_act.apdu_type == ApduType.U
        assert parsed_act.u_function == int(UFrameFunction.STARTDT_ACT)
        assert parsed_act.n_s is None and parsed_act.n_r is None

    def test_stopdt_act_con_bytes(self) -> None:
        """STOPDT act/con 的字节与控制域符合规范。"""
        act = encode_u_frame(int(UFrameFunction.STOPDT_ACT))
        con = encode_u_frame(int(UFrameFunction.STOPDT_CON))
        assert parse_apdu(act).u_function == int(UFrameFunction.STOPDT_ACT)
        assert parse_apdu(con).u_function == int(UFrameFunction.STOPDT_CON)

    def test_testfr_act_con_bytes(self) -> None:
        """TESTFR act/con 的字节与控制域符合规范。"""
        act = encode_u_frame(int(UFrameFunction.TESTFR_ACT))
        con = encode_u_frame(int(UFrameFunction.TESTFR_CON))
        assert parse_apdu(act).u_function == int(UFrameFunction.TESTFR_ACT)
        assert parse_apdu(con).u_function == int(UFrameFunction.TESTFR_CON)

    def test_u_frame_test_bit(self) -> None:
        """TEST 位位于控制域第 2 字节最高位（小端 32 位整数的 bit15）。

        依据 IEC 60870-5-104 §5.2 表 5：控制域第 1 字节已被「帧类型 (2 bit)
        + U 功能码 (6 bit)」占满，因此 TEST 位不可能位于第 1 字节，
        而是位于**第 2 字节的最高位**。设置 TEST 后功能码仍应被正确解出。
        """
        frame = encode_u_frame(int(UFrameFunction.TESTFR_ACT), test=True)
        # 无 TEST: 68 04 43 00 00 00；有 TEST: 第 2 字节置 0x80
        assert frame == b"\x68\x04\x43\x80\x00\x00"

        parsed = parse_apdu(frame)
        assert parsed.u_function == int(UFrameFunction.TESTFR_ACT)
        assert parsed.u_test is True
        assert u_function_name(parsed.u_function) == "TESTFR_ACT"

    def test_u_frame_without_test_bit(self) -> None:
        """未设置 TEST 位时该位为 0。"""
        frame = encode_u_frame(int(UFrameFunction.TESTFR_ACT), test=False)
        assert frame == b"\x68\x04\x43\x00\x00\x00"
        assert parse_apdu(frame).u_test is False

    def test_u_frame_function_out_of_range(self) -> None:
        """非法 U 功能码被拒绝。"""
        with pytest.raises(ApduEncodingError):
            encode_u_frame(64)

    def test_scenario_state_machine_startdt_stopdt(self) -> None:
        """完整会话中 STARTDT con 之后才允许 I 帧。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoded = encoder.encode_all()

        u_funcs = [e.u_function for e in encoded if e.u_function]
        assert u_funcs == [
            "STARTDT_ACT",
            "STARTDT_CON",
            "STOPDT_ACT",
            "STOPDT_CON",
        ]

        # I 帧必须出现在 STARTDT con 之后
        startdt_con_idx = next(
            i for i, e in enumerate(encoded) if e.u_function == "STARTDT_CON"
        )
        for i, e in enumerate(encoded):
            if e.apdu_type == ApduType.I:
                assert i > startdt_con_idx

    def test_protocol_state_transitions_recorded(self) -> None:
        """协议状态机记录了完整的转换历史。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoder.encode_all()
        assert encoder.state.transitions == [
            "STARTDT act",
            "STARTDT con",
            "STOPDT act",
            "STOPDT con",
        ]
        assert encoder.state.transfer_state.value == "stopped"


# ---------------------------------------------------------------------------
# 3. I-frame ASDU 传输
# ---------------------------------------------------------------------------


class TestIFrameAsdu:
    """I 帧携带 ASDU 的编码与解码。"""

    def test_asdu_header_layout(self) -> None:
        """ASDU 头严格按 TypeID/VSQ/COT/OA/CA/IOA 顺序排列。"""
        event = AsduEvent(
            type_id=int(TypeID.M_ME_NB_1),
            cot=int(CotCause.SPONT),
            ca=1,
            ioa=100,
            value=2153,
            quality=0,
        )
        data = encode_asdu(event)

        assert data[0] == 11  # TypeID
        assert data[1] == 0x01  # VSQ: SQ=0, 1 个对象
        assert data[2] == 3  # COT: SPONT
        assert data[3] == 0  # OA
        assert struct.unpack("<H", data[4:6])[0] == 1  # CA
        assert struct.unpack("<I", data[6:9] + b"\x00")[0] & 0xFFFFFF == 100  # IOA
        assert struct.unpack("<h", data[9:11])[0] == 2153  # SVA
        assert data[11] == 0  # QDS

    @pytest.mark.parametrize(
        "type_id,value,expected_len",
        [
            # ASDU 头 = TypeID(1) + VSQ(1) + COT(1) + OA(1) + CA(2) + IOA(3) = 9 字节
            (TypeID.M_SP_NA_1, 1, 10),
            (TypeID.M_DP_NA_1, 2, 10),
            (TypeID.M_ME_NA_1, 0.5, 12),
            (TypeID.M_ME_NB_1, 2153, 12),
            (TypeID.M_ME_NC_1, 3.14, 14),
            (TypeID.M_IT_NA_1, 1234, 14),
            (TypeID.C_SC_NA_1, 1, 10),
            (TypeID.C_DC_NA_1, 2, 10),
            (TypeID.C_SE_NA_1, 0.25, 12),
            (TypeID.C_SE_NB_1, 100, 12),
            # C_IC_NA_1 的元素数据区含 1 字节 QOI（IOA 之后）
            (TypeID.C_IC_NA_1, None, 10),
        ],
    )
    def test_asdu_round_trip_per_type(self, type_id, value, expected_len) -> None:
        """各已支持 TypeID 的 ASDU 长度与往返解码。"""
        event = AsduEvent(type_id=int(type_id), cot=3, ca=1, ioa=42, value=value)
        data = encode_asdu(event)
        assert len(data) == expected_len

        parsed = parse_asdu(data)
        assert parsed.type_id == int(type_id)
        assert parsed.ca == 1
        assert parsed.ioa == 42
        assert parsed.cot == 3
        assert parsed.warnings == []

    def test_asdu_normalized_value_range(self) -> None:
        """归一化值按 -1.0..1.0 映射到 16 位有符号。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NA_1), cot=3, ca=1, ioa=1,
                          value=1.0)
        data = encode_asdu(event)
        assert struct.unpack("<h", data[9:11])[0] == 32767

        event.value = -1.0
        data = encode_asdu(event)
        assert struct.unpack("<h", data[9:11])[0] == -32768

    def test_asdu_short_float_round_trip(self) -> None:
        """短浮点值往返误差在浮点精度内。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NC_1), cot=3, ca=1, ioa=7,
                          value=3.14159)
        parsed = parse_asdu(encode_asdu(event))
        assert abs(parsed.elements["value"] - 3.14159) < 1e-5

    def test_asdu_integrated_total_round_trip(self) -> None:
        """累计量往返解码正确。"""
        event = AsduEvent(type_id=int(TypeID.M_IT_NA_1), cot=3, ca=1, ioa=9,
                          value=123456789)
        parsed = parse_asdu(encode_asdu(event))
        assert parsed.elements["value"] == 123456789

    def test_asdu_c_ic_na_1_carries_qoi_byte(self) -> None:
        """总召唤命令 (C_IC_NA_1) 的元素数据区含独立的 1 字节 QOI。

        回归依据：Wireshark dissector ``packet-iec104.c`` v4.2.0::

            case C_IC_NA_1: /* 100  Interrogation command  */
                get_QOI(tvb, &offset, trSignal);
                break;

        QOI 位于 **IOA 之后**，而不是 COT 字节的低 6 位。
        """
        event = AsduEvent(type_id=int(TypeID.C_IC_NA_1), cot=20, ca=1, ioa=0,
                          value=None, quality=20)
        data = encode_asdu(event)

        # ASDU 头 9 字节 + 1 字节 QOI
        assert len(data) == 10
        # QOI 紧跟在 IOA (data[6:9]) 之后
        assert data[9] == 20

        parsed = parse_asdu(data)
        assert parsed.elements["qoi"] == 20
        # COT 仍然独立携带原因码 20
        assert parsed.cot == 20

    def test_asdu_command_quality_bit_positions(self) -> None:
        """SCO / DCO 的 QL 位位于 bit2-6、S/E 位于 bit7。

        回归依据：Wireshark dissector 的字段掩码
        ``hf_sco_qu=0x7C`` / ``hf_dco_qu=0x7C``（QL 占 bit2-6），
        ``hf_sco_se=0x80`` / ``hf_dco_se=0x80``。
        """
        # 单命令：SCS=1, QL=3 -> 1 | (3<<2) = 0x0D
        event = AsduEvent(type_id=int(TypeID.C_SC_NA_1), cot=6, ca=1, ioa=1,
                          value=1, quality=3)
        data = encode_asdu(event)
        assert data[9] == 0x0D
        parsed = parse_asdu(data)
        assert parsed.elements["value"] == 1
        assert parsed.elements["ql"] == 3

        # 双命令：DCS=2, QL=3 -> 2 | (3<<2) = 0x0E
        event = AsduEvent(type_id=int(TypeID.C_DC_NA_1), cot=6, ca=1, ioa=1,
                          value=2, quality=3)
        data = encode_asdu(event)
        assert data[9] == 0x0E
        parsed = parse_asdu(data)
        assert parsed.elements["value"] == 2
        assert parsed.elements["ql"] == 3

    def test_asdu_single_point_quality_is_not_dropped(self) -> None:
        """SIQ 的品质位与状态位共用同一字节，不得被丢弃。

        回归依据：Wireshark dissector 的字段掩码
        ``hf_siq_spi=0x01``、``hf_siq_bl=0x10``、``hf_siq_sb=0x20``、
        ``hf_siq_nt=0x40``、``hf_siq_iv=0x80``。
        """
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1, ioa=1,
                          value=1, quality=0x30)  # SB + BL
        data = encode_asdu(event)
        assert data[9] == 0x31  # SPI=1 | BL=0x10 | SB=0x20

        parsed = parse_asdu(data)
        assert parsed.elements["value"] == 1
        assert parsed.elements["blocked"] is True
        assert parsed.elements["substituted"] is True

    def test_asdu_double_point_quality_is_not_dropped(self) -> None:
        """DIQ 的品质位与状态位共用同一字节，不得被丢弃。

        回归依据：Wireshark dissector 的字段掩码
        ``hf_diq_dpi=0x03``、``hf_diq_bl=0x10``、``hf_diq_sb=0x20``、
        ``hf_diq_nt=0x40``、``hf_diq_iv=0x80``。
        """
        event = AsduEvent(type_id=int(TypeID.M_DP_NA_1), cot=3, ca=1, ioa=1,
                          value=2, quality=0x80)  # IV
        data = encode_asdu(event)
        assert data[9] == 0x82  # DPI=2 | IV=0x80

        parsed = parse_asdu(data)
        assert parsed.elements["value"] == 2
        assert parsed.elements["invalid"] is True

    def test_asdu_integrated_total_flag_positions(self) -> None:
        """BCR 末字节的 CY/CA/IV 位位置正确。

        回归依据：Wireshark dissector 的字段掩码
        ``hf_bcr_sq=0x1F``、``hf_bcr_cy=0x20``、``hf_bcr_ca=0x40``、
        ``hf_bcr_iv=0x80``。
        """
        event = AsduEvent(type_id=int(TypeID.M_IT_NA_1), cot=3, ca=1, ioa=9,
                          value=7, quality=0xE0)  # CY + CA + IV
        data = encode_asdu(event)
        assert data[13] == 0xE0

        parsed = parse_asdu(data)
        assert parsed.elements["carry"] is True
        assert parsed.elements["counter_adjusted"] is True
        assert parsed.elements["invalid"] is True

    def test_asdu_cot_flags(self) -> None:
        """COT 字节的 NEGA / TEST 位正确编码与解析。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1, ioa=1,
                          value=0, negated=True, test=True)
        parsed = parse_asdu(encode_asdu(event))
        assert parsed.cot == 3
        assert parsed.negated is True
        assert parsed.test is True

    def test_asdu_sq_and_num_objects(self) -> None:
        """VSQ 的 SQ 位与对象数正确编码。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1, ioa=1,
                          value=0, sq=True, num_objects=5)
        data = encode_asdu(event)
        assert data[1] == 0x80 | 5
        parsed = parse_asdu(data)
        assert parsed.sq is True
        assert parsed.num_objects == 5

    def test_i_frame_structure(self) -> None:
        """I 帧结构：0x68 + 长度 + 4 字节控制域 + ASDU。"""
        asdu = encode_asdu(AsduEvent(type_id=int(TypeID.M_ME_NB_1), cot=3, ca=1,
                                     ioa=100, value=2153))
        frame = encode_i_frame(n_s=0, n_r=0, asdu_bytes=asdu)

        assert frame[0] == APCI_START
        assert frame[1] == APDU_LENGTH_FIELD_COVERAGE + len(asdu)
        assert len(frame) == 2 + frame[1]

        parsed = parse_apdu(frame)
        assert parsed.apdu_type == ApduType.I
        assert parsed.n_s == 0
        assert parsed.n_r == 0
        assert parsed.asdu_bytes == asdu

    def test_i_frame_requires_asdu(self) -> None:
        """I 帧不能没有 ASDU。"""
        with pytest.raises(ApduEncodingError):
            encode_i_frame(0, 0, b"")

    def test_unsupported_type_id_rejected(self) -> None:
        """未实现的 TypeID 被明确拒绝，不产出错误字节。"""
        event = AsduEvent(type_id=int(TypeID.M_BO_NA_1), cot=3, ca=1, ioa=1,
                          value=0)
        with pytest.raises(AsduEncodingError) as exc:
            encode_asdu(event)
        assert "尚未实现" in str(exc.value)


# ---------------------------------------------------------------------------
# 4. S-frame 确认
# ---------------------------------------------------------------------------


class TestSupervisoryFrame:
    """S 帧（监视帧）。"""

    def test_s_frame_structure(self) -> None:
        """S 帧结构：0x68 + 0x04 + 4 字节控制域（仅 N(R)）。"""
        frame = encode_s_frame(n_r=5)
        assert frame[0] == APCI_START
        assert frame[1] == APDU_LENGTH_FIELD_COVERAGE
        assert len(frame) == 6

        parsed = parse_apdu(frame)
        assert parsed.apdu_type == ApduType.S
        assert parsed.n_r == 5
        assert parsed.n_s is None
        assert parsed.asdu_bytes == b""

    def test_s_frame_requires_nr(self) -> None:
        """S 帧必须提供 N(R)。"""
        with pytest.raises(ApduEncodingError):
            encode_s_frame(n_r=None)  # type: ignore[arg-type]

    def test_s_frame_nr_out_of_range(self) -> None:
        """N(R) 越界被拒绝。"""
        with pytest.raises(ApduEncodingError):
            encode_s_frame(n_r=N_SEQ_MODULO)

    def test_s_frame_acknowledges_peer_iframes(self) -> None:
        """S 帧的 N(R) 等于对端已发送的 I 帧数量。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoded = encoder.encode_all()

        # 场景中被控站发了 3 个 I 帧，主站用 N(R)=3 的 S 帧确认
        monitor_iframes = sum(
            1 for e in encoded
            if e.apdu_type == ApduType.I
            and e.direction == Direction.MONITOR_TO_CONTROL
        )
        s_frames = [e for e in encoded if e.apdu_type == ApduType.S]
        assert monitor_iframes == 3
        assert s_frames[0].n_r == monitor_iframes


# ---------------------------------------------------------------------------
# 7. IEC104 N(S)/N(R) 连续性
# ---------------------------------------------------------------------------


class TestSequenceNumbers:
    """N(S) / N(R) 的方向独立维护与连续性。"""

    def test_control_direction_ns_increments(self) -> None:
        """控制站方向的 N(S) 逐帧递增。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoded = encoder.encode_all()

        ns = [
            e.n_s for e in encoded
            if e.apdu_type == ApduType.I
            and e.direction == Direction.CONTROL_TO_MONITOR
        ]
        assert ns == [0]

    def test_monitor_direction_ns_increments(self) -> None:
        """被控站方向的 N(S) 独立从 0 开始递增。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoded = encoder.encode_all()

        ns = [
            e.n_s for e in encoded
            if e.apdu_type == ApduType.I
            and e.direction == Direction.MONITOR_TO_CONTROL
        ]
        assert ns == [0, 1, 2]

    def test_i_frame_nr_reflects_received_count(self) -> None:
        """I 帧携带的 N(R) = 对端已发送的 I 帧数。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        encoder = ScenarioEncoder(scenario)
        encoded = encoder.encode_all()

        control_count = 0
        monitor_count = 0
        for e in encoded:
            if e.apdu_type != ApduType.I:
                continue
            if e.direction == Direction.CONTROL_TO_MONITOR:
                assert e.n_r == monitor_count
                control_count += 1
            else:
                assert e.n_r == control_count
                monitor_count += 1

    def test_control_field_matches_wireshark_masks(self) -> None:
        """控制域打包与 Wireshark dissector 的掩码提取完全等价。"""
        # Wireshark packet-iec104.c 中的掩码常量
        MASK_TX = 0x0000FFFE
        MASK_RX = 0xFFFE0000
        MASK_UTYPE = 0x000000FC

        for n_s, n_r in ((0, 0), (1, 3), (32767, 32767)):
            ctrl = _pack_control(ApduType.I, n_s=n_s, n_r=n_r)
            raw = struct.unpack("<I", ctrl)[0]
            assert (raw & MASK_TX) >> 1 == n_s
            assert (raw & MASK_RX) >> 17 == n_r

        ctrl = _pack_control(ApduType.U, u_function=0x04)
        raw = struct.unpack("<I", ctrl)[0]
        assert (raw & MASK_UTYPE) >> 2 == 0x04

    def test_control_field_round_trip(self) -> None:
        """控制域打包与解包互逆。"""
        apdu_type, n_s, n_r, u_fn = _unpack_control(
            _pack_control(ApduType.I, n_s=17, n_r=42)
        )
        assert apdu_type == ApduType.I
        assert n_s == 17 and n_r == 42 and u_fn is None

        apdu_type, n_s, n_r, u_fn = _unpack_control(
            _pack_control(ApduType.S, n_r=7)
        )
        assert apdu_type == ApduType.S
        assert n_s is None and n_r == 7 and u_fn is None

        apdu_type, n_s, n_r, u_fn = _unpack_control(
            _pack_control(ApduType.U, u_function=0x10)
        )
        assert apdu_type == ApduType.U
        assert n_s is None and n_r is None and u_fn == 0x10

    def test_ns_out_of_range_rejected(self) -> None:
        """N(S) 越界被拒绝。"""
        with pytest.raises(ApduEncodingError):
            encode_i_frame(n_s=N_SEQ_MODULO, n_r=0,
                            asdu_bytes=bytes([1, 0, 3, 0, 1, 0, 0, 0, 0, 1]))

    def test_ns_override_detected_as_violation(self) -> None:
        """N(S) 跳变会被流校验器检出。"""
        scenario = AttackScenario(
            name="N(S) 跳变测试",
            category=AttackCategory.PROTOCOL_INVALID,
            source_device="攻击者",
            target_device="RTU",
            source_ip=CLIENT_IP,
            target_ip=SERVER_IP,
            source_port=CLIENT_PORT,
            target_port=SERVER_PORT,
            events=[
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.CONTROL_TO_MONITOR,
                    offset_seconds=0.0,
                    control_function=ControlFunctionEvent(
                        function=int(UFrameFunction.STARTDT_ACT)),
                ),
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.01,
                    control_function=ControlFunctionEvent(
                        function=int(UFrameFunction.STARTDT_CON)),
                ),
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.CONTROL_TO_MONITOR,
                    offset_seconds=0.02,
                    asdu=AsduEvent(
                        type_id=int(TypeID.M_ME_NB_1), cot=3, ca=1, ioa=1,
                        value=100, ns_override=500,
                    ),
                ),
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.CONTROL_TO_MONITOR,
                    offset_seconds=0.03,
                    asdu=AsduEvent(
                        type_id=int(TypeID.M_ME_NB_1), cot=3, ca=1, ioa=2,
                        value=200, ns_override=501,
                    ),
                ),
            ],
        )
        encoder = ScenarioEncoder(scenario)
        builder = _make_builder()
        builder.handshake()
        for event, apdu_bytes, direction in encoder.iter_encoded_events():
            builder.send_data(direction, apdu_bytes)
            builder.send_ack(direction)
        builder.teardown()

        report = FlowValidator().validate_flow(builder.packets, 0, scenario=scenario)
        # N(S) 从 500 开始（而非 0）—— 必然被检出
        assert report.rates["message_order"] < 1.0
        messages = [i.message for i in report.flow_issues]
        messages += [i.message for pkt in report.packets for i in pkt.issues]
        assert any("N(S)" in m for m in messages)


# ---------------------------------------------------------------------------
# 6. TCP Seq/Ack 连续性
# ---------------------------------------------------------------------------


class TestTcpSequence:
    """TCP 序号连续性。"""

    def test_seq_increases_by_payload_length(self) -> None:
        """Seq 严格按该方向实际发出的 payload 长度递增。"""
        builder = _make_builder()
        builder.handshake()
        payload_a = b"\x68\x04\x07\x00\x00\x00"
        payload_b = b"\x68\x04\x04\x00\x00\x00"
        builder.send_data(Direction.CONTROL_TO_MONITOR, payload_a)
        builder.send_data(Direction.CONTROL_TO_MONITOR, payload_b)
        builder.teardown()

        data_pkts = [
            p for p in builder.packets
            if len(bytes(p["TCP"].payload)) > 0
        ]
        assert len(data_pkts) == 2
        assert data_pkts[0]["TCP"].seq == 1001
        assert data_pkts[1]["TCP"].seq == 1001 + len(payload_a)

    def test_directional_seq_independent(self) -> None:
        """两个方向的 Seq 相互独立。"""
        builder = _make_builder()
        builder.handshake()
        builder.send_data(Direction.CONTROL_TO_MONITOR, b"\x68\x04\x07\x00\x00\x00")
        builder.send_data(Direction.MONITOR_TO_CONTROL, b"\x68\x04\x04\x00\x00\x00")
        builder.teardown()

        client_pkts = [p for p in builder.packets
                       if p["IP"].src == CLIENT_IP and len(bytes(p["TCP"].payload)) > 0]
        server_pkts = [p for p in builder.packets
                       if p["IP"].src == SERVER_IP and len(bytes(p["TCP"].payload)) > 0]
        assert client_pkts[0]["TCP"].seq == 1001
        assert server_pkts[0]["TCP"].seq == 5001

    def test_ack_reflects_peer_bytes(self) -> None:
        """Ack 字段反映对端已发送的字节数。"""
        builder = _make_builder()
        builder.handshake()
        payload = b"\x68\x04\x07\x00\x00\x00"
        builder.send_data(Direction.CONTROL_TO_MONITOR, payload)
        builder.teardown()

        # 被控站的 FIN-ACK，其 Ack 应为 client_isn + 1 + len(payload) + 1(FIN)
        server_pkt = next(
            p for p in builder.packets
            if p["IP"].src == SERVER_IP and "F" in str(p["TCP"].flags)
        )
        assert server_pkt["TCP"].ack == 1001 + len(payload) + 1

    def test_ack_after_peer_data(self) -> None:
        """对端发数据后，本端的 Ack 立即反映对方已发出的字节数。"""
        builder = _make_builder()
        builder.handshake()
        client_payload = b"\x68\x04\x07\x00\x00\x00"
        builder.send_data(Direction.CONTROL_TO_MONITOR, client_payload)
        builder.send_data(Direction.MONITOR_TO_CONTROL, b"\x68\x04\x04\x00\x00\x00")
        builder.teardown()

        # 被控站发数据时的 Ack = 客户端已发出的字节数
        server_pkt = next(
            p for p in builder.packets
            if p["IP"].src == SERVER_IP and len(bytes(p["TCP"].payload)) > 0
        )
        assert server_pkt["TCP"].ack == 1001 + len(client_payload)

    def test_validator_detects_seq_gap(self) -> None:
        """人为制造 Seq 跳变会被 tcp_session 维度检出。"""
        builder = _make_builder()
        builder.handshake()
        builder.send_data(Direction.CONTROL_TO_MONITOR, b"\x68\x04\x07\x00\x00\x00")
        builder.teardown()

        packets = builder.packets
        # 篡改某个包的 Seq，制造不连续
        target = next(p for p in packets if len(bytes(p["TCP"].payload)) > 0)
        original = target["TCP"].seq
        target["TCP"].seq = original + 100

        report = FlowValidator().validate_flow(packets, 0)
        assert report.rates["tcp_session"] < 1.0
        messages = [i.message for pkt in report.packets for i in pkt.issues]
        assert any("Seq 不连续" in m for m in messages)

    def test_full_scenario_tcp_session_is_compliant(self) -> None:
        """完整正常会话的 TCP 会话维度 100% 合规。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)
        report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
        assert report.rates["tcp_session"] == 1.0
        assert report.rates["checksum"] == 1.0


# ---------------------------------------------------------------------------
# 8. APDU 长度检查
# ---------------------------------------------------------------------------


class TestApduLength:
    """APDU 长度字段的校验。"""

    def test_length_field_semantics(self) -> None:
        """长度字段 = 4 字节控制域 + ASDU 长度。"""
        asdu = encode_asdu(AsduEvent(type_id=int(TypeID.M_ME_NB_1), cot=3, ca=1,
                                     ioa=1, value=1))
        frame = encode_i_frame(0, 0, asdu)
        assert frame[1] == APDU_LENGTH_FIELD_COVERAGE + len(asdu)
        assert len(frame) == 2 + frame[1]

    def test_declared_length_mismatch_detected(self) -> None:
        """长度字段与实际长度不符会被 apdu_compliance 检出。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)

        # 篡改一个 I 帧的长度字段
        target = next(p for p in packets if len(bytes(p["TCP"].payload)) > 0
                      and bytes(p["TCP"].payload)[0] == APCI_START
                      and (bytes(p["TCP"].payload)[2] & 0x01) == 0)
        raw = bytearray(bytes(target["TCP"].payload))
        raw[1] = (raw[1] + 1) & 0xFF
        target[Raw].load = bytes(raw)

        report = FlowValidator().validate_flow(packets, 0)
        assert report.rates["apdu_compliance"] < 1.0
        messages = [i.message for pkt in report.packets for i in pkt.issues]
        assert any("长度字段" in m for m in messages)

    def test_apdu_length_out_of_range_rejected(self) -> None:
        """APDU 长度越界在编码期被拒绝。"""
        huge_asdu = bytes(250)
        with pytest.raises(ApduEncodingError):
            encode_i_frame(0, 0, asdu_bytes=huge_asdu)

    def test_parse_rejects_short_length(self) -> None:
        """长度字段小于最小值时解析失败。"""
        with pytest.raises(ApduEncodingError):
            parse_apdu(b"\x68\x03\x00\x00\x00\x00")

    def test_parse_rejects_oversized_length(self) -> None:
        """长度字段大于最大值时解析失败。"""
        with pytest.raises(ApduEncodingError):
            parse_apdu(b"\x68\xfe\x00\x00\x00\x00")

    def test_parse_requires_start_byte(self) -> None:
        """缺少 0x68 起始标识时解析失败。"""
        with pytest.raises(ApduEncodingError):
            parse_apdu(b"\x00\x04\x04\x00\x00\x00")

    def test_apdu_length_bounds_are_standard(self) -> None:
        """APDU 长度合法范围为 4..253（IEC 60870-5-104 §5）。"""
        assert APDU_MIN_LEN == 4
        assert APDU_MAX_LEN == 253


# ---------------------------------------------------------------------------
# 9. IP/TCP 校验和检查
# ---------------------------------------------------------------------------


class TestChecksums:
    """IP / TCP 校验和。"""

    def test_ip_checksum_valid(self) -> None:
        """生成的包 IP 校验和正确。"""
        builder = _make_builder()
        builder.handshake()
        for pkt in builder.packets:
            ok, declared, computed = verify_ip_checksum(bytes(pkt["IP"]))
            assert ok, f"IP 校验和不匹配: {declared:#06x} != {computed:#06x}"

    def test_tcp_checksum_valid(self) -> None:
        """生成的包 TCP 校验和正确。"""
        builder = _make_builder()
        builder.handshake()
        for pkt in builder.packets:
            ok, declared, computed = verify_tcp_checksum(
                bytes(pkt), pkt["IP"].src, pkt["IP"].dst
            )
            assert ok, f"TCP 校验和不匹配: {declared:#06x} != {computed:#06x}"

    def test_checksum_detects_corruption(self) -> None:
        """篡改 IP 校验和后校验失败。"""
        builder = _make_builder()
        builder.handshake()
        pkt = builder.packets[0]
        ip_bytes = bytearray(bytes(pkt["IP"]))
        ip_bytes[10] ^= 0xFF
        ok, _, _ = verify_ip_checksum(bytes(ip_bytes))
        assert not ok

    def test_tcp_checksum_detects_corruption(self) -> None:
        """篡改 TCP 负载后 TCP 校验和校验失败。"""
        builder = _make_builder()
        builder.handshake()
        builder.send_data(Direction.CONTROL_TO_MONITOR, b"\x68\x04\x07\x00\x00\x00")
        pkt = next(p for p in builder.packets
                   if len(bytes(p["TCP"].payload)) > 0)
        raw = bytearray(bytes(pkt))
        raw[-1] ^= 0xFF
        ok, _, _ = verify_tcp_checksum(bytes(raw), pkt["IP"].src, pkt["IP"].dst)
        assert not ok

    def test_ip_length_field_consistent(self) -> None:
        """IP 长度字段与实际长度一致。"""
        builder = _make_builder()
        builder.handshake()
        builder.send_data(Direction.CONTROL_TO_MONITOR, b"\x68\x04\x07\x00\x00\x00")
        for pkt in builder.packets:
            materialized = _materialize(pkt)
            assert int(materialized["IP"].len) == len(bytes(materialized["IP"]))

    def test_tcp_segment_length_consistent(self) -> None:
        """TCP 段长度 = 头长 + 负载长度。"""
        builder = _make_builder()
        builder.handshake()
        builder.send_data(Direction.CONTROL_TO_MONITOR, b"\x68\x04\x07\x00\x00\x00")
        for pkt in builder.packets:
            materialized = _materialize(pkt)
            tcp = materialized["TCP"]
            expected = int(tcp.dataofs) * 4 + len(bytes(tcp.payload))
            assert len(bytes(tcp)) == expected


# ---------------------------------------------------------------------------
# 10. PCAP 解析与反向解码
# ---------------------------------------------------------------------------


class TestPcapRoundTrip:
    """PCAP 写出 / 读回 / 反向解码。"""

    def test_pcap_round_trip(self, tmp_path: Path) -> None:
        """PCAP 写出后可读回，包数与内容一致。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)

        pcap_path = write_pcap(packets, tmp_path / "flow.pcap")
        assert pcap_path.exists()
        assert pcap_path.stat().st_size > 0

        read_back = read_pcap(pcap_path)
        assert len(read_back) == len(packets)
        assert bytes(read_back[0]) == bytes(packets[0])

    def test_pcap_meta_extraction(self, tmp_path: Path) -> None:
        """PCAP 元数据包含每个包的五元组、序号与校验和。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)
        pcap_path = write_pcap(packets, tmp_path / "flow.pcap")

        meta = read_pcap_meta(pcap_path)
        assert len(meta) == len(packets)
        assert meta[0]["src_ip"] == CLIENT_IP
        assert meta[0]["dst_ip"] == SERVER_IP
        assert meta[0]["src_port"] == CLIENT_PORT
        assert meta[0]["dst_port"] == SERVER_PORT
        assert meta[0]["ip_checksum"] is not None
        assert meta[0]["tcp_checksum"] is not None
        assert meta[0]["flags"] == "S"

    def test_pcap_reverse_decode_all_frames(self, tmp_path: Path) -> None:
        """从 PCAP 读回的每个 IEC104 帧都能反向解析。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)
        pcap_path = write_pcap(packets, tmp_path / "flow.pcap")

        read_back = read_pcap(pcap_path)
        payloads = _apdu_payloads(read_back)
        assert len(payloads) > 0

        kinds = []
        for payload in payloads:
            assert payload[0] == APCI_START
            parsed = parse_apdu(payload)
            kinds.append(parsed.apdu_type)

        assert ApduType.U in kinds
        assert ApduType.I in kinds
        assert ApduType.S in kinds

    def test_split_flows_by_bidirectional_five_tuple(self) -> None:
        """流划分按双向五元组，两个方向归入同一条流。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)

        flows = split_flows(packets)
        assert len(flows) == 1
        flow_packets = next(iter(flows.values()))
        assert len(flow_packets) == len(packets)

        sources = {p["IP"].src for p in flow_packets}
        assert sources == {CLIENT_IP, SERVER_IP}

    def test_split_flows_separates_different_sessions(self) -> None:
        """不同端口的会话被划分为不同的流。"""
        builder_a = _make_builder()
        builder_b = TcpFlowBuilder(
            client=TcpEndpoint(ip="10.0.0.1", port=40000),
            server=TcpEndpoint(ip="10.0.0.2", port=2404),
            client_isn=1,
            server_isn=1,
        )
        packets_a = builder_a.build_scenario_flow(_load_fixture(NORMAL_FIXTURE))
        packets_b = builder_b.build_scenario_flow(_load_fixture(NORMAL_FIXTURE))
        flows = split_flows(packets_a + packets_b)
        assert len(flows) == 2


# ---------------------------------------------------------------------------
# 11. 非法字段输入的拒绝机制
# ---------------------------------------------------------------------------


class TestInvalidInputRejection:
    """非法输入必须被拒绝，且错误要能定位到具体字段。"""

    def test_schema_rejects_out_of_range_ioa(self) -> None:
        """Schema 层拒绝越界的 IOA。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][2]["asdu"]["ioa"] = 20_000_000
        errors = validate_against_schema(data)
        assert errors
        assert any("ioa" in e for e in errors)

    def test_schema_rejects_unknown_field(self) -> None:
        """Schema 层拒绝未定义字段。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][0]["unknown_key"] = 1
        errors = validate_against_schema(data)
        assert errors

    def test_schema_rejects_bad_ip(self) -> None:
        """Schema 层拒绝非法 IP。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["source_ip"] = "not-an-ip"
        errors = validate_against_schema(data)
        assert errors

    def test_semantic_validator_rejects_out_of_range_value(self) -> None:
        """语义层拒绝越界的归一化值，并定位到字段路径。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][4]["asdu"]["value"] = 5.0
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("归一化值越界" in e.message for e in result.errors)
        assert any("value" in e.field_path for e in result.errors)

    def test_semantic_validator_rejects_ioa_overflow(self) -> None:
        """语义层拒绝越界的 IOA。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][2]["asdu"]["ioa"] = 20_000_000
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("IOA 越界" in e.message for e in result.errors)

    def test_semantic_validator_rejects_unsupported_typeid(self) -> None:
        """语义层拒绝尚未实现的 TypeID。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][2]["asdu"]["type_id"] = int(TypeID.M_BO_NA_1)
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("尚未实现" in e.message for e in result.errors)

    def test_semantic_validator_rejects_unsupported_u_function(self) -> None:
        """语义层拒绝非法 U 帧功能码。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][0]["control_function"]["function"] = 99
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("U 帧功能码非法" in e.message for e in result.errors)

    def test_semantic_validator_rejects_iframe_before_startdt(self) -> None:
        """语义层拒绝 STARTDT con 之前的 I 帧。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        events = data["events"]
        iframe = next(e for e in events if e["kind"] == "control")
        events.remove(iframe)
        events.insert(0, iframe)
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("STARTDT con 之前" in e.message for e in result.errors)

    def test_semantic_validator_rejects_non_monotonic_time(self) -> None:
        """语义层拒绝非单调的时间偏移。"""
        data = _load_fixture(NORMAL_FIXTURE).to_dict()
        data["events"][3]["offset_seconds"] = 0.0
        data["events"][2]["offset_seconds"] = 5.0
        result = validate_scenario_dict(data)
        assert not result.ok
        assert any("时间非单调" in e.message for e in result.errors)

    def test_asdu_encoder_rejects_bad_ca(self) -> None:
        """编码器拒绝越界的 CA。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=70000,
                          ioa=1, value=0)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_asdu_encoder_rejects_bad_ioa(self) -> None:
        """编码器拒绝越界的 IOA。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1,
                          ioa=20_000_000, value=0)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_asdu_encoder_rejects_out_of_range_normalized_value(self) -> None:
        """编码器拒绝越界的归一化值。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NA_1), cot=3, ca=1, ioa=1,
                          value=5.0)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_asdu_encoder_rejects_out_of_range_scaled_value(self) -> None:
        """编码器拒绝越界的标度化值。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NB_1), cot=3, ca=1, ioa=1,
                          value=40000)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_asdu_encoder_rejects_bad_single_point(self) -> None:
        """编码器拒绝非 0/1 的单点值。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=3, ca=1, ioa=1,
                          value=5)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_asdu_encoder_rejects_bad_cot(self) -> None:
        """编码器拒绝越界的传送原因码。"""
        event = AsduEvent(type_id=int(TypeID.M_SP_NA_1), cot=99, ca=1, ioa=1,
                          value=0)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event)

    def test_strict_encoder_rejects_out_of_range_value(self) -> None:
        """严格模式下越界值被拒绝（非严格模式才截断）。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NA_1), cot=3, ca=1, ioa=1,
                          value=5.0)
        with pytest.raises(AsduEncodingError):
            encode_asdu(event, allow_out_of_range=False)

    def test_non_strict_encoder_truncates_but_preserves_original(self) -> None:
        """非严格模式截断编码，但**不修改**原始事件对象。"""
        event = AsduEvent(type_id=int(TypeID.M_ME_NA_1), cot=3, ca=1, ioa=1,
                          value=5.0)
        data = encode_asdu(event, allow_out_of_range=True)
        assert event.value == 5.0  # 原对象未被修改
        # 线路上是截断后的值
        assert struct.unpack("<h", data[9:11])[0] == -32768

    def test_schema_definition_is_draft7(self) -> None:
        """Schema 使用 JSON Schema draft-07。"""
        assert ATTACK_SCENARIO_SCHEMA["$schema"].endswith("draft-07/schema#")

    def test_validator_is_reusable(self) -> None:
        """EventValidator 实例可复用。"""
        validator = EventValidator()
        ok_result = validator.validate(_load_fixture(NORMAL_FIXTURE))
        assert ok_result.ok

        bad = _load_fixture(NORMAL_FIXTURE).to_dict()
        bad["events"][2]["asdu"]["ioa"] = 20_000_000
        bad_result = validator.validate_scenario_dict(bad)
        assert not bad_result.ok


# ---------------------------------------------------------------------------
# 12. 多条 Flow 的批量生成与评估
# ---------------------------------------------------------------------------


class TestBatchGenerationAndEvaluation:
    """批量生成与评估。"""

    def test_generate_multiple_flows(self, tmp_path: Path) -> None:
        """多个场景各自生成独立的流与 PCAP。"""
        for name, fixture in (
            ("normal", NORMAL_FIXTURE),
            ("replay", REPLAY_FIXTURE),
        ):
            scenario = _load_fixture(fixture)
            builder = _make_builder()
            packets = builder.build_scenario_flow(scenario)
            pcap_path = write_pcap(packets, tmp_path / name / "flow.pcap")
            assert pcap_path.exists()
            assert len(read_pcap(pcap_path)) == len(packets)

    def test_batch_evaluator_separates_categories(self) -> None:
        """协议合法型与协议异常型攻击分开统计。"""
        evaluator = Evaluator()

        valid = evaluator.evaluate_scenario(
            _load_fixture(REPLAY_FIXTURE),
            packets=_build_fixture_packets(REPLAY_FIXTURE),
        )
        invalid = evaluator.evaluate_scenario(
            _load_fixture(VIOLATION_FIXTURE),
            packets=_build_non_strict_packets(VIOLATION_FIXTURE),
        )

        batch = evaluator.evaluate_batch([valid, invalid], pcap_root=Path("output"))
        summary = batch.summary()

        assert summary["protocol_valid"]["scenario_count"] == 1
        assert summary["protocol_invalid"]["scenario_count"] == 1
        assert summary["total_scenarios"] == 2
        assert summary["protocol_valid"]["overall_rate"] > 0.9
        # 协议异常型攻击的合规率必须低于协议合法型
        assert (
            summary["protocol_invalid"]["overall_rate"]
            < summary["protocol_valid"]["overall_rate"]
        )

    def test_protocol_valid_attack_exceeds_90_percent(self) -> None:
        """协议合法型攻击的总体合规率 > 90%（核心验收指标）。"""
        evaluator = Evaluator()
        for fixture in (NORMAL_FIXTURE, REPLAY_FIXTURE):
            evaluation = evaluator.evaluate_scenario(
                _load_fixture(fixture),
                packets=_build_fixture_packets(fixture),
            )
            assert evaluation.flow.overall_rate > 0.9, (
                f"{fixture.name} 合规率 {evaluation.flow.overall_rate:.4%} 未超过 90%"
            )

    def test_protocol_invalid_attack_is_detected(self) -> None:
        """协议异常型攻击必须被检出（不得自动修复）。"""
        evaluator = Evaluator()
        evaluation = evaluator.evaluate_scenario(
            _load_fixture(VIOLATION_FIXTURE),
            packets=_build_non_strict_packets(VIOLATION_FIXTURE),
        )
        flow = evaluation.flow
        assert flow.overall_rate < 1.0

        all_issues = [i.message for i in flow.flow_issues]
        all_issues += [i.message for pkt in flow.packets for i in pkt.issues]
        # 越界 IOA 必须被检出
        assert any("IOA" in m for m in all_issues)
        # 越界业务值必须被检出
        assert any("业务值" in m for m in all_issues)
        # STARTDT 之前发送 I 帧必须被检出
        assert any("STARTDT con 之前" in m for m in all_issues)

    def test_batch_report_is_saved(self, tmp_path: Path) -> None:
        """批量报告可写入 JSON。"""
        evaluator = Evaluator()
        evaluations = [
            evaluator.evaluate_scenario(
                _load_fixture(NORMAL_FIXTURE),
                packets=_build_fixture_packets(NORMAL_FIXTURE),
            ),
            evaluator.evaluate_scenario(
                _load_fixture(REPLAY_FIXTURE),
                packets=_build_fixture_packets(REPLAY_FIXTURE),
            ),
        ]
        batch = evaluator.evaluate_batch(evaluations, pcap_root=tmp_path)
        report_path = batch.save(tmp_path / "evaluation_report.json")

        assert report_path.exists()
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload["total_scenarios"] == 2
        assert "protocol_valid" in payload
        assert "protocol_invalid" in payload
        assert "note" in payload

    def test_evaluate_pcap_splits_multiple_flows(self, tmp_path: Path) -> None:
        """评估 PCAP 时按双向五元组拆分出多条流。"""
        builder_a = _make_builder()
        builder_b = TcpFlowBuilder(
            client=TcpEndpoint(ip="10.0.0.1", port=40000),
            server=TcpEndpoint(ip="10.0.0.2", port=2404),
            client_isn=1,
            server_isn=1,
        )
        packets = builder_a.build_scenario_flow(_load_fixture(NORMAL_FIXTURE))
        packets += builder_b.build_scenario_flow(_load_fixture(NORMAL_FIXTURE))
        pcap_path = write_pcap(packets, tmp_path / "multi.pcap")

        reports = Evaluator().evaluate_pcap(pcap_path)
        assert len(reports) == 2
        for report in reports:
            assert report.rates["tcp_session"] == 1.0
            assert report.rates["checksum"] == 1.0


# ---------------------------------------------------------------------------
# 端到端综合测试
# ---------------------------------------------------------------------------


class TestEndToEnd:
    """端到端流程。"""

    def test_normal_session_is_fully_compliant(self) -> None:
        """正常会话在全部 6 个维度上 100% 合规。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)

        report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
        assert report.overall_rate == 1.0, (
            f"合规率 {report.overall_rate:.4%}，问题: "
            f"{[i.message for i in report.flow_issues]}"
        )
        for dim in FlowValidator.DIMENSIONS:
            assert report.rates[dim] == 1.0, f"{dim} 维度未达标"

    def test_normal_session_protocol_state_snapshot(self) -> None:
        """正常会话的协议状态快照符合预期。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)
        report = FlowValidator().validate_flow(packets, 0, scenario=scenario)

        state = report.protocol_state
        assert state is not None
        assert state["transfer_state"] == "stopped"
        assert state["iframe_count"] == {
            f"{CLIENT_IP}:{CLIENT_PORT}": 1,
            f"{SERVER_IP}:{SERVER_PORT}": 3,
        }

    def test_flow_has_both_directions(self) -> None:
        """生成流是双向的。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)
        sources = {p["IP"].src for p in packets}
        assert sources == {CLIENT_IP, SERVER_IP}

    def test_every_packet_has_distinct_headers(self) -> None:
        """不同方向的包使用不同的 IP/TCP 头（不是所有包共用一份 Header）。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        builder = _make_builder()
        packets = builder.build_scenario_flow(scenario)

        client_headers = {
            (p["IP"].src, p["TCP"].sport, p["IP"].dst, p["TCP"].dport)
            for p in packets if p["IP"].src == CLIENT_IP
        }
        server_headers = {
            (p["IP"].src, p["TCP"].sport, p["IP"].dst, p["TCP"].dport)
            for p in packets if p["IP"].src == SERVER_IP
        }
        assert len(client_headers) == 1
        assert len(server_headers) == 1
        assert client_headers != server_headers

    def test_scenario_json_round_trip(self, tmp_path: Path) -> None:
        """场景 JSON 写出后可读回且完全一致。"""
        scenario = _load_fixture(NORMAL_FIXTURE)
        path = scenario.save(tmp_path / "scenario.json")
        reloaded = AttackScenario.load(path)
        assert reloaded.to_dict() == scenario.to_dict()

    def test_fixture_provenance_is_marked(self) -> None:
        """Fixture 明确标记为 fixture，不冒充模型生成结果。"""
        for fixture in (NORMAL_FIXTURE, REPLAY_FIXTURE, VIOLATION_FIXTURE):
            scenario = _load_fixture(fixture)
            assert scenario.provenance == "fixture"


# ---------------------------------------------------------------------------
# 与独立第二来源（pyiec104）的交叉验证
# ---------------------------------------------------------------------------


class TestPyiec104CrossValidation:
    """本模块的协议常量必须与 pyiec104（libiec104）一致。

    pyiec104 是独立于本模块的第三方 IEC104 实现，因此二者一致即构成
    **语义级**的独立验证；配合 Wireshark dissector 的字节级验证，
    形成三角验证。
    """

    def test_type_ids_match_pyiec104(self) -> None:
        """TypeID 取值与 pyiec104 一致。"""
        failures: List[str] = []
        checked = check_type_ids(failures)[0]
        assert checked > 0, "pyiec104 未安装，本项检查被跳过"
        assert not failures, failures

    def test_cot_causes_match_pyiec104(self) -> None:
        """COT 原因码与 pyiec104 一致。"""
        failures: List[str] = []
        checked = check_cot_causes(failures)[0]
        assert checked > 0, "pyiec104 未安装，本项检查被跳过"
        assert not failures, failures

    def test_qoi_semantics_match_pyiec104(self) -> None:
        """QOI 取值语义与 pyiec104 一致。

        关键点：``C_IC_NA_1`` 的元素数据区是 1 字节 **QOI**，
        取值 20 = 总召唤，与 COT.INROGEN 语义对应；
        ``21..36`` 为组召唤。
        """
        failures: List[str] = []
        checked = check_qoi(failures)[0]
        assert checked > 0, "pyiec104 未安装，本项检查被跳过"
        assert not failures, failures

    def test_interrogation_qoi_is_20_not_cot_low_bits(self) -> None:
        """总召唤的 QOI 必须是 20，且写在 IOA 之后的独立字节。"""
        event = AsduEvent(
            type_id=int(TypeID.C_IC_NA_1),
            cot=int(CotCause.INROGEN),
            ca=1,
            ioa=0,
            value=None,
            quality=20,
        )
        encoded = encode_asdu(event)

        # ASDU 头 9 字节(TypeID/VSQ/COT/OA/CA/IOA) + 1 字节 QOI = 10 字节
        # 依据 dissector get_ASDU_header: TypeID(1) VSQ(1) COT(1)
        #   OA(1, cot_len==2 时存在) CA(2) IOA(3)
        assert len(encoded) == 10
        assert encoded[0] == int(TypeID.C_IC_NA_1)
        assert encoded[9] == 20, "QOI 应为 20（总召唤）"

        # COT 的低 6 位是原因码，QOI 不是原因码的一部分
        assert encoded[2] & 0x3F == int(CotCause.INROGEN)

    def test_cross_validation_detects_injected_defect(self, monkeypatch) -> None:
        """反向回归：篡改本模块的常量后，交叉验证必须报错。

        这保证检查不是「永远通过」的摆设。
        """
        failures: List[str] = []
        check_cot_causes(failures)
        assert not failures

        # 模拟编码器回归：把本模块的 INROGEN 改成 21（应为 20）。
        # ``CotCause`` 是 IntEnum，成员不可重新赋值，因此改为替换
        # 验证器模块内引用的常量对象。
        import iec104_generation.verify_against_pyiec104 as verifier

        # 用一个简单的属性代理：除 INROGEN 外全部转发到真实枚举
        class _Proxy:
            INROGEN = 21

            def __getattr__(self, name):
                return getattr(CotCause, name)

        monkeypatch.setattr(verifier, "CotCause", _Proxy())
        broken: List[str] = []
        verifier.check_cot_causes(broken)
        assert broken, "篡改 INROGEN 后交叉验证未能报错 —— 检查失效！"
        assert any("INROGEN" in msg for msg in broken)

    def test_qoi_check_detects_wrong_station_interrogation(self, monkeypatch) -> None:
        """反向回归：篡改总召唤语义后，QOI 检查必须报错。"""
        import iec104_generation.verify_against_pyiec104 as verifier

        class _Proxy:
            INROGEN = 21

            def __getattr__(self, name):
                return getattr(CotCause, name)

        monkeypatch.setattr(verifier, "CotCause", _Proxy())
        broken: List[str] = []
        verifier.check_qoi(broken)
        assert broken, "篡改 INROGEN 后 QOI 检查未能报错 —— 检查失效！"
        assert any("总召唤" in msg for msg in broken)

    def test_pyiec104_verifier_runs_clean(self) -> None:
        """独立验证器以退出码 0 结束。"""
        from iec104_generation.verify_against_pyiec104 import main

        assert main() == 0

    def test_dissector_verifier_runs_clean(self) -> None:
        """合并验证器（dissector + pyiec104）以退出码 0 结束。"""
        from iec104_generation.verify_against_dissector import main

        assert main() == 0


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _build_fixture_packets(fixture: Path) -> List:
    """按标准（严格）模式构造某个 fixture 对应的流。"""
    scenario = _load_fixture(fixture)
    builder = _make_builder()
    return builder.build_scenario_flow(scenario)


def _build_non_strict_packets(fixture: Path) -> List:
    """按非严格模式构造某个 fixture 对应的流。"""
    from iec104_generation.cli import _build_non_strict_flow

    scenario = _load_fixture(fixture)
    builder = _make_builder()
    return _build_non_strict_flow(scenario, builder)
