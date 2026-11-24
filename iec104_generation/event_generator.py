"""攻击场景 → IEC104 APDU 序列的编码器。

负责把 :class:`~iec104_generation.schema.AttackScenario` 中的事件序列
转换为真实的 APDU 字节序列，并在此过程中维护 N(S) / N(R) 序号状态。

本模块**不做**任何"修复"：如果场景里的字段不合法，编码会直接失败并报错，
而不是悄悄改写成合法值 —— 这是刻意的设计，协议异常型攻击必须保留其
异常特征。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from .apdu_encoder import encode_i_frame, encode_s_frame, encode_u_frame, u_function_name
from .asdu_encoder import encode_asdu
from .constants import ApduType, UFrameFunction
from .protocol_state import ProtocolState
from .schema import (
    AttackEvent,
    AttackScenario,
    Direction,
    EventKind,
)


class ScenarioEncodingError(ValueError):
    """场景编码失败。"""


@dataclass
class EncodedEvent:
    """一条已编码的事件。"""

    #: 原始事件。
    event: AttackEvent
    #: 编码后的 APDU 字节。
    apdu: bytes
    #: 消息方向。
    direction: Direction
    #: 该事件使用的 N(S)（I 帧）。
    n_s: Optional[int] = None
    #: 该事件携带的 N(R)。
    n_r: Optional[int] = None
    #: 帧类型。
    apdu_type: Optional[ApduType] = None
    #: U 帧功能码名称。
    u_function: Optional[str] = None


class ScenarioEncoder:
    """把攻击场景编码为 APDU 序列。

    序号维护规则（IEC 60870-5-104 §5）：

    * 每个方向的 I 帧独立维护 N(S)，发送一帧 +1。
    * I 帧与 S 帧中的 N(R) 表示**已成功接收**的对端 I 帧数量。
    * U 帧不携带序号。

    方向映射：
      * ``control_to_monitor`` —— 控制站 → 被控站，使用 ``tx`` 序号。
      * ``monitor_to_control`` —— 被控站 → 控制站，使用 ``rx`` 序号。
    """

    def __init__(self, scenario: AttackScenario, allow_out_of_range: bool = False) -> None:
        """初始化编码器。

        Args:
            scenario: 攻击场景。
            allow_out_of_range: ``True`` 时允许越界的数值型业务值，
                按协议位宽截断编码（用于生成协议异常型攻击样本）。
                越界的 IOA / CA 仍会被拒绝。
        """
        self.scenario = scenario
        self.allow_out_of_range = allow_out_of_range
        self.state = ProtocolState()
        #: 被控站方向独立维护的 N(S)。
        self._peer_ns = 0
        #: 控制站已发送的 I 帧数量（= 被控站应答时的 N(R)）。
        self._control_ir_count = 0
        #: 被控站已发送的 I 帧数量（= 控制站应答时的 N(R)）。
        self._monitor_ir_count = 0

    # -- 序号 -----------------------------------------------------------

    def _next_ns_control_to_monitor(self) -> int:
        """取控制站方向的下一个 N(S)。"""
        return self.state.client.take_send_ns()

    def _next_ns_monitor_to_control(self) -> int:
        """取被控站方向的下一个 N(S)。"""
        return self.state.server.take_send_ns()

    # -- 事件编码 -------------------------------------------------------

    def encode_event(self, event: AttackEvent) -> EncodedEvent:
        """编码单条事件。

        Raises:
            ScenarioEncodingError: 事件类型与内容不匹配，或协议状态不允许。
        """
        if event.kind == EventKind.CONTROL:
            if event.asdu is None:
                raise ScenarioEncodingError("kind=control 的事件缺少 asdu 字段")
            return self._encode_i_frame(event)
        if event.kind == EventKind.SUPERVISORY:
            if event.supervisory is None:
                raise ScenarioEncodingError("kind=supervisory 的事件缺少 supervisory 字段")
            return self._encode_s_frame(event)
        if event.kind == EventKind.CONTROL_FUNCTION:
            if event.control_function is None:
                raise ScenarioEncodingError(
                    "kind=control_function 的事件缺少 control_function 字段"
                )
            return self._encode_u_frame(event)
        raise ScenarioEncodingError(f"未知的事件类型: {event.kind}")

    def _encode_i_frame(self, event: AttackEvent) -> EncodedEvent:
        """编码 I 帧事件。

        N(R) 语义（IEC 60870-5-104 §5）：发送方携带的 N(R) 表示**它已经
        收到的对端 I 帧数量**。

        * 控制站 → 被控站：N(R) = 被控站已发出的 I 帧数。
        * 被控站 → 控制站：N(R) = 控制站已发出的 I 帧数。
        """
        assert event.asdu is not None
        asdu_bytes = encode_asdu(event.asdu, self.allow_out_of_range)

        # N(S) 覆盖：用于构造 N(S) 跳变这类协议异常型攻击样本
        ns_override = event.asdu.ns_override
        if ns_override is not None:
            if event.direction == Direction.CONTROL_TO_MONITOR:
                n_s = ns_override
            else:
                n_s = ns_override
        elif event.direction == Direction.CONTROL_TO_MONITOR:
            n_s = self._next_ns_control_to_monitor()
        else:
            n_s = self._next_ns_monitor_to_control()

        if event.direction == Direction.CONTROL_TO_MONITOR:
            n_r = self._monitor_ir_count
        else:
            n_r = self._control_ir_count

        apdu = encode_i_frame(n_s, n_r, asdu_bytes)

        if event.direction == Direction.CONTROL_TO_MONITOR:
            self._control_ir_count += 1
            # 控制站发出一帧后，期待对端用 N(R) 确认到该序号
            self.state.client.receive_expected_ns = (n_s + 1) % 32768
        else:
            self._monitor_ir_count += 1
            self.state.server.receive_expected_ns = (n_r + 1) % 32768

        return EncodedEvent(
            event=event,
            apdu=apdu,
            direction=event.direction,
            n_s=n_s,
            n_r=n_r,
            apdu_type=ApduType.I,
        )

    def _encode_s_frame(self, event: AttackEvent) -> EncodedEvent:
        """编码 S 帧事件。"""
        assert event.supervisory is not None
        n_r = event.supervisory.n_r
        apdu = encode_s_frame(n_r)
        return EncodedEvent(
            event=event,
            apdu=apdu,
            direction=event.direction,
            n_r=n_r,
            apdu_type=ApduType.S,
        )

    def _encode_u_frame(self, event: AttackEvent) -> EncodedEvent:
        """编码 U 帧事件。"""
        assert event.control_function is not None
        function = event.control_function.function
        apdu = encode_u_frame(function, event.control_function.test)

        # 同步更新协议状态机
        if function == UFrameFunction.STARTDT_ACT:
            self.state.on_startdt_act("client")
        elif function == UFrameFunction.STARTDT_CON:
            self.state.on_startdt_con("server")
        elif function == UFrameFunction.STOPDT_ACT:
            self.state.on_stopdt_act("client")
        elif function == UFrameFunction.STOPDT_CON:
            self.state.on_stopdt_con("server")
        elif function == UFrameFunction.TESTFR_ACT:
            self.state.on_testfr_act()
        elif function == UFrameFunction.TESTFR_CON:
            self.state.on_testfr_con()

        return EncodedEvent(
            event=event,
            apdu=apdu,
            direction=event.direction,
            u_function=u_function_name(function),
            apdu_type=ApduType.U,
        )

    # -- 批量编码 -------------------------------------------------------

    def iter_encoded_events(self) -> Iterator[Tuple[AttackEvent, bytes, Direction]]:
        """按顺序编码场景中的全部事件。

        Yields:
            ``(event, apdu_bytes, direction)`` 三元组。
        """
        for event in self.scenario.events:
            encoded = self.encode_event(event)
            yield encoded.event, encoded.apdu, encoded.direction

    def encode_all(self) -> List[EncodedEvent]:
        """编码场景中的全部事件，返回列表。"""
        return [self.encode_event(e) for e in self.scenario.events]

    def encode_to_bytes(self) -> bytes:
        """把场景编码成连续的 APDU 字节流。"""
        return b"".join(encoded.apdu for encoded in self.encode_all())