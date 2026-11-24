"""Session Plan 数据模型。

Session Plan 是 Session Planner 的唯一输出契约。它只描述会话事件，
不拥有最终 N(S)/N(R)、ASDU hex、TCP Seq/Ack 或最终五元组。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Set

FrameType = Literal["I", "S", "U"]
Direction = Literal["control_to_monitor", "monitor_to_control"]
TimeClass = Literal["immediate", "periodic", "response", "idle", "control"]

_ALLOWED_FRAME_TYPES = {"I", "S", "U"}
_ALLOWED_DIRECTIONS = {"control_to_monitor", "monitor_to_control"}
_ALLOWED_TIME_CLASSES = {"immediate", "periodic", "response", "idle", "control"}
_FORBIDDEN_FIELDS = {
    "n_s",
    "n_r",
    "ns",
    "nr",
    "asdu",
    "asdu_hex",
    "tcp_seq",
    "tcp_ack",
    "seq",
    "ack",
}


@dataclass(frozen=True)
class SessionPlanEvent:
    """单个会话事件。"""

    direction: Direction
    frame_type: FrameType
    time_class: TimeClass = "immediate"
    type_id: Optional[int] = None
    request_id: Optional[str] = None
    response_id: Optional[str] = None
    payload_source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.direction not in _ALLOWED_DIRECTIONS:
            raise ValueError(f"非法方向: {self.direction}")
        if self.frame_type not in _ALLOWED_FRAME_TYPES:
            raise ValueError(f"非法帧型: {self.frame_type}")
        if self.time_class not in _ALLOWED_TIME_CLASSES:
            raise ValueError(f"非法时间类别: {self.time_class}")
        if self.frame_type == "I":
            if self.type_id is None or not 1 <= int(self.type_id) <= 255:
                raise ValueError(f"I 帧必须有合法 TypeID: {self.type_id}")
        elif self.type_id is not None:
            raise ValueError(f"{self.frame_type} 帧不应包含 TypeID")
        if self.request_id is not None and self.response_id is not None:
            raise ValueError("单个事件不能同时作为请求和响应")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        return {key: value for key, value in result.items() if value is not None}


@dataclass(frozen=True)
class SessionPlan:
    """一条连接实例的事件计划。"""

    session_id: str
    events: List[SessionPlanEvent]
    source_template_id: Optional[str] = None
    mode: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id 不能为空")
        if not self.events:
            raise ValueError("Session Plan 不能为空")
        for event in self.events:
            if not isinstance(event, SessionPlanEvent):
                raise TypeError("events 只能包含 SessionPlanEvent")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "source_template_id": self.source_template_id,
            "events": [event.to_dict() for event in self.events],
            "metadata": dict(self.metadata),
        }

    def validate_contract(self) -> None:
        """确保序列化结果不包含被禁止的协议最终字段。"""
        forbidden: Set[str] = set()
        for event in self.events:
            forbidden.update(_FORBIDDEN_FIELDS.intersection(event.to_dict()))
        forbidden.update(_FORBIDDEN_FIELDS.intersection(self.metadata))
        if forbidden:
            raise ValueError(f"Session Plan 包含禁止字段: {sorted(forbidden)}")
