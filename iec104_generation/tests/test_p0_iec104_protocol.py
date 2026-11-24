"""P0 协议编码和状态机单元测试。

这些测试覆盖：
- U 帧控制域的实际线上字节；
- N(S) / N(R) 的 15 位回绕；
- APDU 长度边界；
- STARTDT act/con 的方向和顺序。
"""

from __future__ import annotations

import pytest

from iec104_generation.apdu_encoder import (
    ApduEncodingError,
    encode_i_frame,
    encode_s_frame,
    encode_u_frame,
    parse_apdu,
)
from iec104_generation.constants import N_SEQ_MODULO, UFrameFunction
from iec104_generation.protocol_state import (
    DataTransferState,
    ProtocolState,
    ProtocolStateError,
)


@pytest.mark.parametrize(
    ("function", "expected_hex"),
    [
        (UFrameFunction.STARTDT_ACT, "680407000000"),
        (UFrameFunction.STARTDT_CON, "68040b000000"),
        (UFrameFunction.STOPDT_ACT, "680413000000"),
        (UFrameFunction.STOPDT_CON, "680423000000"),
        (UFrameFunction.TESTFR_ACT, "680443000000"),
        (UFrameFunction.TESTFR_CON, "680483000000"),
    ],
)
def test_u_frame_wire_bytes(function: UFrameFunction, expected_hex: str) -> None:
    """U 帧枚举值必须经过 bit2..bit7 编码，不能直接写入线上控制域。"""
    apdu = encode_u_frame(int(function))
    assert apdu.hex() == expected_hex
    parsed = parse_apdu(apdu)
    assert parsed.apdu_type.name == "U"
    assert parsed.u_function == int(function)
    assert parsed.total_length == 6


def test_startdt_pair_direction_and_order() -> None:
    """STARTDT act/con 是严格的控制站 -> 被控站 -> 控制站交互。"""
    act = encode_u_frame(int(UFrameFunction.STARTDT_ACT))
    con = encode_u_frame(int(UFrameFunction.STARTDT_CON))
    assert act == bytes.fromhex("680407000000")
    assert con == bytes.fromhex("68040b000000")

    state = ProtocolState()
    state.on_startdt_act("client")
    state.on_startdt_con("server")
    assert state.transitions == ["STARTDT act", "STARTDT con"]


def test_i_frame_sequence_wraparound() -> None:
    """N(S) 从 32767 回绕到 0。"""
    state = ProtocolState()
    state.on_startdt_act("client")
    state.on_startdt_con("server")
    state.client.send_ns = N_SEQ_MODULO - 1
    assert state.next_ns_for_tx("client") == N_SEQ_MODULO - 1
    assert state.client.send_ns == 0
    assert state.next_ns_for_tx("client") == 0
    assert state.client.send_ns == 1


def test_receive_expected_nr_wraparound() -> None:
    """对端 I 帧计数推进到 32768 时 N(R) 回绕为 0。"""
    state = ProtocolState()
    state.client.receive_expected_ns = N_SEQ_MODULO - 1
    assert state.on_receive_i_frame("server") == 0
    assert state.client.receive_expected_ns == 0


def test_bidirectional_sequences_are_independent() -> None:
    """两个方向的发送序号和接收进度不能互相混用。"""
    state = ProtocolState()
    state.on_startdt_act("client")
    state.on_startdt_con("server")
    assert state.next_ns_for_tx("client") == 0
    assert state.next_ns_for_tx("client") == 1
    assert state.server.send_ns == 0
    assert state.on_receive_i_frame("server") == 1
    assert state.client.receive_expected_ns == 1
    assert state.server.receive_expected_ns == 0


def test_startdt_requires_confirmation_before_data_transfer() -> None:
    """STARTDT act 只进入等待确认状态，收到 con 后才允许 I 帧。"""
    state = ProtocolState()
    state.on_startdt_act("client")
    assert state.transfer_state == DataTransferState.STARTDT_ACT_SENT
    with pytest.raises(ProtocolStateError):
        state.next_ns_for_tx("client")
    state.on_startdt_con("server")
    assert state.transfer_state == DataTransferState.STARTED


def test_apdu_length_boundaries() -> None:
    """LL 必须覆盖 4 字节控制域加 ASDU，且最大为 253。"""
    asdu = b"\x0d" + b"\x00" * 248
    apdu = encode_i_frame(0, 0, asdu)
    assert apdu[1] == 253
    assert len(apdu) == 255
    assert parse_apdu(apdu).total_length == len(apdu)

    with pytest.raises(ApduEncodingError):
        encode_i_frame(0, 0, b"\x0d" + b"\x00" * 249)

    assert encode_s_frame(0).hex() == "680401000000"
    assert len(encode_u_frame(int(UFrameFunction.STARTDT_ACT))) == 6
