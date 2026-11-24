"""IEC 60870-5-104 双向会话协议状态机。

每个方向独立维护：

* ``send_ns``：本方向下一个发送 I 帧使用的 N(S)；
* ``receive_expected_ns``：本方向期望从对端收到的下一个 N(S)；
* ``last_advertised_nr``：本方向最近一次在 I/S 帧中通告的 N(R)。

协议状态区分请求与确认：

``STOPPED -> STARTDT_ACT_SENT -> STARTED -> STOPDT_ACT_SENT -> STOPPED``

组流器的 repair 模式由本状态机生成最终 N(S)/N(R)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .constants import N_SEQ_MODULO


class DataTransferState(str, Enum):
    STOPPED = "stopped"
    STARTDT_ACT_SENT = "startdt_act_sent"
    STARTED = "started"
    STOPDT_ACT_SENT = "stopdt_act_sent"


class ProtocolStateError(RuntimeError):
    """协议状态机违例。"""


@dataclass
class DirectionalSequenceState:
    """单方向 IEC-104 序号状态。"""

    send_ns: int = 0
    receive_expected_ns: int = 0
    last_advertised_nr: int = 0

    def take_send_ns(self) -> int:
        current = self.send_ns
        self.send_ns = (self.send_ns + 1) % N_SEQ_MODULO
        return current

    def advance_receive_expected_ns(self) -> int:
        self.receive_expected_ns = (
            self.receive_expected_ns + 1
        ) % N_SEQ_MODULO
        return self.receive_expected_ns

    def advertise_nr(self) -> int:
        self.last_advertised_nr = self.receive_expected_ns
        return self.last_advertised_nr


@dataclass
class ProtocolState:
    """双向 IEC-104 会话状态。"""

    client: DirectionalSequenceState = field(default_factory=DirectionalSequenceState)
    server: DirectionalSequenceState = field(default_factory=DirectionalSequenceState)
    transfer_state: DataTransferState = DataTransferState.STOPPED
    transitions: List[str] = field(default_factory=list)

    def state_for(self, direction: str) -> DirectionalSequenceState:
        if direction == "client":
            return self.client
        if direction == "server":
            return self.server
        raise ProtocolStateError(f"未知方向: {direction}")

    def peer_for(self, direction: str) -> str:
        if direction == "client":
            return "server"
        if direction == "server":
            return "client"
        raise ProtocolStateError(f"未知方向: {direction}")

    def on_startdt_act(self, direction: str) -> None:
        self._record(direction, "STARTDT act")
        self.transfer_state = DataTransferState.STARTDT_ACT_SENT

    def on_startdt_con(self, direction: str) -> None:
        self._record(direction, "STARTDT con")
        self.transfer_state = DataTransferState.STARTED

    def on_stopdt_act(self, direction: str) -> None:
        self._record(direction, "STOPDT act")
        self.transfer_state = DataTransferState.STOPDT_ACT_SENT

    def on_stopdt_con(self, direction: str) -> None:
        self._record(direction, "STOPDT con")
        self.transfer_state = DataTransferState.STOPPED

    def ensure_data_transfer_enabled(self) -> None:
        if self.transfer_state != DataTransferState.STARTED:
            raise ProtocolStateError(
                f"数据传输未启用（状态={self.transfer_state.value}），不能发送 I 帧"
            )

    def next_ns_for_tx(self, direction: str) -> int:
        self.ensure_data_transfer_enabled()
        return self.state_for(direction).take_send_ns()

    def on_receive_i_frame(self, direction: str) -> int:
        """记录从 direction 收到一个 I 帧，并返回发送方向的接收进度。"""
        peer = self.peer_for(direction)
        return self.state_for(peer).advance_receive_expected_ns()

    def current_nr_for_tx(self, direction: str) -> int:
        """返回本方向当前可通告的 N(R)，不立即更新 advertised 状态。"""
        return self.state_for(direction).receive_expected_ns

    def advertise_nr(self, direction: str) -> int:
        return self.state_for(direction).advertise_nr()

    def _record(self, direction: str, what: str) -> None:
        self.transitions.append(what)

    def snapshot(self) -> dict:
        return {
            "transfer_state": self.transfer_state.value,
            "client_send_ns": self.client.send_ns,
            "client_receive_expected_ns": self.client.receive_expected_ns,
            "client_last_advertised_nr": self.client.last_advertised_nr,
            "server_send_ns": self.server.send_ns,
            "server_receive_expected_ns": self.server.receive_expected_ns,
            "server_last_advertised_nr": self.server.last_advertised_nr,
            "transitions": list(self.transitions),
        }
