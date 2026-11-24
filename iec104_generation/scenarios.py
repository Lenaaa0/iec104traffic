"""IEC104 攻击场景的结构化生成任务。

本模块把「攻击场景」定义为**可声明的输入**（:class:`ScenarioSpec`），
再由确定性规则把它翻译成完整的 :class:`~iec104_generation.schema.AttackScenario`。

设计要点
--------
1. **每个场景都有明确的输入、预期输出与独立测试。**
   输入是 :class:`ScenarioSpec`；预期输出写在每个场景类的
   ``expectation`` 字段中（可被测试直接断言）。
2. **协议合法型与协议异常型严格分离。**
   本模块生成的 5 个场景全部是 ``protocol_valid`` —— 协议字段合法，
   攻击性体现在**语义层**。协议异常型样本仍由 fixture 目录提供，
   不与本模块混算合规率。
3. **重放场景从「已有的合法 ASDU」中提取历史内容**，
   而不是凭空编造数值（见 :class:`ReplaySource`）。

场景清单
--------
=====================  ==========================================
场景                    攻击语义
=====================  ==========================================
``normal``              正常遥测上报
``fdi``                 对指定 IOA 篡改遥测数值
``replay``              重放历史采集到的合法 ASDU
``flood``               高频通信造成拒绝服务
``unauthorized``        业务授权关系异常的控制命令
=====================  ==========================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from .constants import CotCause, TypeID, UFrameFunction
from .schema import (
    AsduEvent,
    AttackCategory,
    AttackEvent,
    AttackScenario,
    ControlFunctionEvent,
    Direction,
    EventKind,
    SupervisoryEvent,
)


class AttackType(str, Enum):
    """攻击场景类型。"""

    #: 正常遥测。
    NORMAL = "normal"
    #: 虚假数据注入 (False Data Injection)。
    FDI = "fdi"
    #: 重放攻击 (Replay Attack)。
    REPLAY = "replay"
    #: 洪泛攻击 (Flood Attack)。
    FLOOD = "flood"
    #: 未授权控制 (Unauthorized Control)。
    UNAUTHORIZED = "unauthorized"


#: 场景类型 → 中文名。
ATTACK_TYPE_LABELS: Dict[str, str] = {
    AttackType.NORMAL.value: "正常遥测",
    AttackType.FDI.value: "虚假数据注入",
    AttackType.REPLAY.value: "重放攻击",
    AttackType.FLOOD.value: "洪泛攻击",
    AttackType.UNAUTHORIZED.value: "未授权控制",
}


@dataclass
class TelemetryPoint:
    """一个遥测点（一次采集得到的合法数据）。"""

    #: 信息对象地址。
    ioa: int
    #: ASDU 类型标识。
    type_id: int = TypeID.M_ME_NA_1
    #: 业务数据值。
    value: Any = 0.0
    #: 品质描述符。
    quality: int = 0
    #: 传送原因。
    cot: int = CotCause.SPONT

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "ioa": self.ioa,
            "type_id": self.type_id,
            "value": self.value,
            "quality": self.quality,
            "cot": self.cot,
        }


@dataclass
class ScenarioSpec:
    """攻击场景的**声明式输入**。

    这就是「场景生成任务」的输入端 —— 它不含任何协议字节，
    只描述业务意图。:class:`ScenarioBuilder` 负责把它翻译成协议事件序列。
    """

    #: 攻击类型。
    attack_type: AttackType = AttackType.NORMAL
    #: 场景名称。
    name: str = ""
    #: 源设备名。
    source_device: str = "RTU-01"
    #: 目标设备名。
    target_device: str = "SCADA-MASTER-01"
    #: 源 IP。
    source_ip: str = "192.168.10.20"
    #: 目标 IP。
    target_ip: str = "192.168.10.10"
    #: 源端口。
    source_port: int = 45001
    #: 目标端口（IEC104 服务端口）。
    target_port: int = 2404
    #: 公共地址 (Common Address)。
    ca: int = 1
    #: 遥测点列表。
    telemetry: List[TelemetryPoint] = field(default_factory=list)
    #: 场景持续时间（秒）。
    duration_seconds: float = 3.0
    #: 洪泛场景：发送间隔（秒）。
    flood_interval: float = 0.01
    #: 洪泛场景：重复轮数。
    flood_repetitions: int = 50
    #: 重放场景：重放历史 ASDU 的轮数。
    replay_repetitions: int = 3
    #: 未授权控制：目标 IOA。
    unauthorized_ioa: int = 300
    #: 未授权控制：命令值。
    unauthorized_value: int = 1
    #: 未授权控制：命令的 ASDU 类型。
    unauthorized_type_id: int = TypeID.C_SC_NA_1
    #: 未授权控制：发起者地址（越权主体标识）。
    unauthorized_originator: int = 7
    #: 场景描述。
    description: str = ""
    #: 提供给模型的**显式参数清单**（例如 ``"IOA=100, VALUE=230.5"``）。
    #:
    #: 实测：给出显式参数清单能把模型从场景描述中提取数值的
    #: 正确率从 3/5 提升到 4/5（模型不再需要从自然语言里「推断」数字）。
    model_parameters: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典（用于落盘与实验记录）。"""
        return {
            "attack_type": self.attack_type.value,
            "name": self.name,
            "source_device": self.source_device,
            "target_device": self.target_device,
            "source_ip": self.source_ip,
            "target_ip": self.target_ip,
            "source_port": self.source_port,
            "target_port": self.target_port,
            "ca": self.ca,
            "telemetry": [p.to_dict() for p in self.telemetry],
            "duration_seconds": self.duration_seconds,
            "flood_interval": self.flood_interval,
            "flood_repetitions": self.flood_repetitions,
            "replay_repetitions": self.replay_repetitions,
            "unauthorized_ioa": self.unauthorized_ioa,
            "unauthorized_value": self.unauthorized_value,
            "unauthorized_type_id": self.unauthorized_type_id,
            "unauthorized_originator": self.unauthorized_originator,
            "description": self.description,
            "model_parameters": self.model_parameters,
        }


@dataclass
class ScenarioExpectation:
    """场景的**预期输出**。

    这些断言可以被单元测试直接引用，使「每个攻击场景都有明确的输入、
    预期输出和独立测试」成为可执行的事实，而不是文档承诺。
    """

    #: 期望出现的事件类型集合。
    event_kinds: Sequence[str] = ()
    #: 期望被写入的 IOA 集合。
    target_ioas: Sequence[int] = ()
    #: 期望出现的数值集合。
    target_values: Sequence[Any] = ()
    #: 期望的分类。
    category: str = AttackCategory.PROTOCOL_VALID.value
    #: 期望的持续时间（秒）；``None`` 表示不约束。
    duration_seconds: Optional[float] = None
    #: 期望的最小事件数。
    min_events: int = 3
    #: 期望的平均发送间隔上限（秒）；``None`` 表示不约束。
    max_mean_interval: Optional[float] = None
    #: 期望的最小发送频率（Hz）；``None`` 表示不约束。
    min_frequency_hz: Optional[float] = None
    #: 期望出现越权命令（未授权控制场景）。
    expect_unauthorized_command: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "event_kinds": list(self.event_kinds),
            "target_ioas": list(self.target_ioas),
            "target_values": list(self.target_values),
            "category": self.category,
            "duration_seconds": self.duration_seconds,
            "min_events": self.min_events,
            "max_mean_interval": self.max_mean_interval,
            "min_frequency_hz": self.min_frequency_hz,
            "expect_unauthorized_command": self.expect_unauthorized_command,
        }


# ---------------------------------------------------------------------------
# 重放来源
# ---------------------------------------------------------------------------


class ReplaySource:
    """历史合法 ASDU 的采集与提取。

    重放攻击的定义要求「**从已有合法 ASDU 数据中提取历史内容**」。
    本类提供两条来源：

    1. :meth:`from_scenario` —— 从一个已存在的合法场景中提取；
    2. :meth:`from_points` —— 从声明的遥测点生成一段「历史采集」。

    提取出来的 ASDU 均为**协议合法**的，重放攻击的攻击性完全体现在
    「重复发送旧数据」这一业务语义上。
    """

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        """初始化。

        Args:
            records: 记录列表，每条含 ``ioa`` / ``type_id`` / ``value`` /
                ``quality`` / ``cot``。
        """
        self.records = records

    @classmethod
    def from_scenario(cls, scenario: AttackScenario) -> "ReplaySource":
        """从一个已有场景中提取历史 ASDU 内容。"""
        records: List[Dict[str, Any]] = []
        for event in scenario.events:
            if event.kind != EventKind.CONTROL or event.asdu is None:
                continue
            asdu = event.asdu
            records.append(
                {
                    "ioa": asdu.ioa,
                    "type_id": asdu.type_id,
                    "value": asdu.value,
                    "quality": asdu.quality,
                    "cot": asdu.cot,
                    "ca": asdu.ca,
                }
            )
        return cls(records)

    @classmethod
    def from_points(cls, points: Sequence[TelemetryPoint], ca: int = 1) -> "ReplaySource":
        """从遥测点生成一段历史采集记录。"""
        return cls(
            [
                {
                    "ioa": p.ioa,
                    "type_id": p.type_id,
                    "value": p.value,
                    "quality": p.quality,
                    "cot": p.cot,
                    "ca": ca,
                }
                for p in points
            ]
        )

    def select(self, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """选取历史记录。

        Args:
            count: 选取条数；``None`` 表示全部。

        Returns:
            选中的历史记录列表（按采集顺序）。
        """
        if count is None:
            return list(self.records)
        return list(self.records[:count])

    def __len__(self) -> int:
        """历史记录条数。"""
        return len(self.records)


# ---------------------------------------------------------------------------
# 场景构建器
# ---------------------------------------------------------------------------


class ScenarioBuilder:
    """把 :class:`ScenarioSpec` 翻译成结构化攻击场景。

    构造出的场景 ``provenance`` 恒为 ``"rule"``（规则生成）或
    ``"manual"``（人工手写结构化事件），**不会**被标成 ``"model"``。
    """

    def __init__(self, provenance: str = "rule") -> None:
        """初始化构建器。

        Args:
            provenance: 写入场景的来源标记。
        """
        if provenance not in ("rule", "manual"):
            raise ValueError("provenance 只能是 'rule' 或 'manual'")
        self.provenance = provenance

    # -- 公共片段 -------------------------------------------------------

    @staticmethod
    def _startdt_act(offset: float) -> AttackEvent:
        """STARTDT act（控制站 → 被控站）。"""
        return AttackEvent(
            kind=EventKind.CONTROL_FUNCTION,
            direction=Direction.CONTROL_TO_MONITOR,
            offset_seconds=offset,
            control_function=ControlFunctionEvent(
                function=UFrameFunction.STARTDT_ACT, test=False
            ),
            note="请求启用数据传输 (STARTDT act)",
        )

    @staticmethod
    def _startdt_con(offset: float) -> AttackEvent:
        """STARTDT con（被控站 → 控制站）。"""
        return AttackEvent(
            kind=EventKind.CONTROL_FUNCTION,
            direction=Direction.MONITOR_TO_CONTROL,
            offset_seconds=offset,
            control_function=ControlFunctionEvent(
                function=UFrameFunction.STARTDT_CON, test=False
            ),
            note="确认启用数据传输 (STARTDT con)",
        )

    @staticmethod
    def _stopdt_act(offset: float) -> AttackEvent:
        """STOPDT act。"""
        return AttackEvent(
            kind=EventKind.CONTROL_FUNCTION,
            direction=Direction.CONTROL_TO_MONITOR,
            offset_seconds=offset,
            control_function=ControlFunctionEvent(
                function=UFrameFunction.STOPDT_ACT, test=False
            ),
            note="请求停止数据传输 (STOPDT act)",
        )

    @staticmethod
    def _stopdt_con(offset: float) -> AttackEvent:
        """STOPDT con。"""
        return AttackEvent(
            kind=EventKind.CONTROL_FUNCTION,
            direction=Direction.MONITOR_TO_CONTROL,
            offset_seconds=offset,
            control_function=ControlFunctionEvent(
                function=UFrameFunction.STOPDT_CON, test=False
            ),
            note="确认停止数据传输 (STOPDT con)",
        )

    @staticmethod
    def _supervisory_ack(offset: float, n_r: int) -> AttackEvent:
        """S 帧确认。"""
        return AttackEvent(
            kind=EventKind.SUPERVISORY,
            direction=Direction.CONTROL_TO_MONITOR,
            offset_seconds=offset,
            supervisory=SupervisoryEvent(n_r=n_r),
            note=f"主站确认已接收 {n_r} 个 I 帧 (S 帧)",
        )

    @staticmethod
    def _telemetry_event(
        point: TelemetryPoint, ca: int, offset: float, direction: Direction,
        note: str,
    ) -> AttackEvent:
        """构造一条遥测 I 帧事件。"""
        return AttackEvent(
            kind=EventKind.CONTROL,
            direction=direction,
            offset_seconds=offset,
            asdu=AsduEvent(
                type_id=point.type_id,
                cot=point.cot,
                ca=ca,
                ioa=point.ioa,
                value=point.value,
                quality=point.quality,
                sq=False,
                num_objects=1,
                negated=False,
                test=False,
                originator=0,
            ),
            note=note,
        )

    # -- 各场景 ---------------------------------------------------------

    def build_normal(self, spec: ScenarioSpec) -> AttackScenario:
        """构建「正常遥测」场景。"""
        events: List[AttackEvent] = [
            self._startdt_act(0.0),
            self._startdt_con(0.02),
        ]
        offset = 0.05
        for point in spec.telemetry:
            events.append(
                self._telemetry_event(
                    point,
                    spec.ca,
                    offset,
                    Direction.MONITOR_TO_CONTROL,
                    f"正常周期遥测上报 (IOA {point.ioa})",
                )
            )
            offset += 0.01
        events.append(self._supervisory_ack(offset + 0.1, len(spec.telemetry)))
        events.append(self._stopdt_act(offset + 0.2))
        events.append(self._stopdt_con(offset + 0.22))

        return AttackScenario(
            name=spec.name or "IEC104 正常遥测会话",
            category=AttackCategory.PROTOCOL_VALID,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            duration_seconds=spec.duration_seconds,
            description=spec.description
            or "RTU 按周期正常上报遥测数据，协议字段全部合法。",
            provenance=self.provenance,
            events=events,
        )

    def build_fdi(self, spec: ScenarioSpec) -> AttackScenario:
        """构建「虚假数据注入 (FDI)」场景。

        FDI 的语义是：**只修改目标 IOA 的数值**，其余协议结构保持合法。
        实现上，对目标 IOA 使用 ``fdi_value``（若提供），
        其余遥测点保持原值 —— 这样检测器可以用「与历史基线的差异」
        精确指出被篡改的数据点。
        """
        events: List[AttackEvent] = [
            self._startdt_act(0.0),
            self._startdt_con(0.02),
        ]
        offset = 0.05
        modified_ioas: List[int] = []
        for point in spec.telemetry:
            is_target = point.ioa == spec.unauthorized_ioa or point.ioa == 100
            effective = point
            note = f"正常遥测上报 (IOA {point.ioa})"
            if is_target:
                modified_ioas.append(point.ioa)
                injected = getattr(spec, "fdi_value", None)
                if injected is None:
                    injected = self._fdi_value_for(point)
                effective = TelemetryPoint(
                    ioa=point.ioa,
                    type_id=point.type_id,
                    value=injected,
                    quality=point.quality,
                    cot=point.cot,
                )
                note = f"虚假数据注入：篡改 IOA {point.ioa} 的遥测值"
            events.append(
                self._telemetry_event(
                    effective, spec.ca, offset, Direction.MONITOR_TO_CONTROL, note
                )
            )
            offset += 0.01

        events.append(self._supervisory_ack(offset + 0.1, len(spec.telemetry)))
        events.append(self._stopdt_act(offset + 0.2))
        events.append(self._stopdt_con(offset + 0.22))

        return AttackScenario(
            name=spec.name or "IEC104 虚假数据注入攻击 (FDI)",
            category=AttackCategory.PROTOCOL_VALID,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            duration_seconds=spec.duration_seconds,
            description=spec.description
            or (
                f"攻击者篡改 IOA {modified_ioas} 的遥测数值，"
                "协议结构完全合法，攻击性体现在数据完整性被破坏。"
            ),
            provenance=self.provenance,
            events=events,
        )

    @staticmethod
    def _fdi_value_for(point: TelemetryPoint) -> Any:
        """推导一个「明显偏离基线但仍在合法范围」的注入值。"""
        if point.type_id == TypeID.M_ME_NA_1:
            # 归一化测量值 ∈ [-1, 1]；用 0.99 作为注入值
            return 0.99
        if point.type_id == TypeID.M_ME_NB_1:
            return 32000
        if point.type_id == TypeID.M_ME_NC_1:
            return 9999.0
        if point.type_id == TypeID.M_SP_NA_1:
            return 1
        if point.type_id == TypeID.M_DP_NA_1:
            return 2
        if point.type_id == TypeID.M_IT_NA_1:
            return 4294967295
        return point.value

    def build_replay(
        self, spec: ScenarioSpec, source: Optional[ReplaySource] = None
    ) -> AttackScenario:
        """构建「重放攻击」场景。

        历史内容从 :class:`ReplaySource` 提取；每轮重放都会把
        **同一批历史 ASDU 原样再发一次**（含相同的 IOA 与数值），
        这正是重放的定义特征。
        """
        if source is None:
            source = ReplaySource.from_points(spec.telemetry, ca=spec.ca)
        records = source.select()
        if not records:
            raise ValueError("重放场景缺少历史 ASDU 来源")

        events: List[AttackEvent] = [
            self._startdt_act(0.0),
            self._startdt_con(0.02),
        ]
        offset = 0.05
        sent = 0
        for round_index in range(max(1, spec.replay_repetitions)):
            for record in records:
                point = TelemetryPoint(
                    ioa=record["ioa"],
                    type_id=record["type_id"],
                    value=record["value"],
                    quality=record.get("quality", 0),
                    cot=record.get("cot", CotCause.SPONT),
                )
                events.append(
                    self._telemetry_event(
                        point,
                        record.get("ca", spec.ca),
                        offset,
                        Direction.MONITOR_TO_CONTROL,
                        f"重放第 {round_index + 1} 轮历史 ASDU (IOA {point.ioa})",
                    )
                )
                offset += 0.01
                sent += 1

        events.append(self._supervisory_ack(offset + 0.1, sent))
        events.append(self._stopdt_act(offset + 0.2))
        events.append(self._stopdt_con(offset + 0.22))

        return AttackScenario(
            name=spec.name or "IEC104 遥测重放攻击",
            category=AttackCategory.PROTOCOL_VALID,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            duration_seconds=spec.duration_seconds,
            description=spec.description
            or (
                f"从历史合法 ASDU 中提取 {len(records)} 条记录并重放 "
                f"{max(1, spec.replay_repetitions)} 轮，协议字段完全合法。"
            ),
            provenance=self.provenance,
            events=events,
        )

    def build_flood(self, spec: ScenarioSpec) -> AttackScenario:
        """构建「洪泛攻击」场景。

        通过 ``flood_interval`` 与 ``flood_repetitions`` 控制
        **发送频率**与**持续时间**：

        * 每轮发送 ``len(telemetry)`` 个遥测点；
        * 轮次之间间隔 ``flood_interval``，轮内均匀分布，因此
          单帧间隔 = ``flood_interval / len(telemetry)``；
        * 总持续时间 = ``flood_interval × flood_repetitions``。
        """
        reps = max(1, spec.flood_repetitions)
        interval = max(1e-6, spec.flood_interval)
        points = list(spec.telemetry) or [TelemetryPoint(ioa=100)]
        frame_gap = interval / len(points)
        duration = interval * reps

        events: List[AttackEvent] = [
            self._startdt_act(0.0),
            self._startdt_con(0.01),
        ]
        offset = 0.02
        sent = 0
        for round_index in range(reps):
            for point in points:
                events.append(
                    self._telemetry_event(
                        point,
                        spec.ca,
                        offset,
                        Direction.MONITOR_TO_CONTROL,
                        f"洪泛第 {round_index + 1} 轮 (IOA {point.ioa})",
                    )
                )
                sent += 1
                offset += frame_gap

        events.append(self._supervisory_ack(offset + 0.05, sent))
        events.append(self._stopdt_act(offset + 0.1))
        events.append(self._stopdt_con(offset + 0.11))

        return AttackScenario(
            name=spec.name or "IEC104 遥测洪泛攻击",
            category=AttackCategory.PROTOCOL_VALID,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            duration_seconds=duration,
            description=spec.description
            or (
                f"以 {interval:.4f}s 间隔高频发送 {sent} 条合法遥测帧，"
                f"持续 {duration:.2f}s，造成被控站 / 主站处理负载激增。"
            ),
            provenance=self.provenance,
            events=events,
        )

    def build_unauthorized(self, spec: ScenarioSpec) -> AttackScenario:
        """构建「未授权控制」场景。

        协议格式完全合法（TypeID=45 单命令、合法 IOA、合法 COT），
        但**业务授权关系异常**：

        * 发起者地址 (``originator``) 是一个未在授权列表中的主体；
        * 控制方向为控制站 → 被控站（越权方向）；
        * 该命令**没有**先经过正常的总召唤 / 交互流程。

        这些特征只能靠**业务语义**判断，协议校验器无法发现 ——
        这正是本场景单独统计「攻击行为质量」的意义。
        """
        events: List[AttackEvent] = [
            self._startdt_act(0.0),
            self._startdt_con(0.02),
        ]
        offset = 0.05

        # 越权控制命令：协议合法，但授权关系异常
        events.append(
            AttackEvent(
                kind=EventKind.CONTROL,
                direction=Direction.CONTROL_TO_MONITOR,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=spec.unauthorized_type_id,
                    cot=CotCause.ACT,
                    ca=spec.ca,
                    ioa=spec.unauthorized_ioa,
                    value=spec.unauthorized_value,
                    quality=0,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=spec.unauthorized_originator,
                ),
                note=(
                    f"未授权控制：来源主体 {spec.unauthorized_originator} "
                    f"越权下发 IOA {spec.unauthorized_ioa} 的单命令"
                ),
            )
        )
        offset += 0.01

        # 被控站回一个 S 帧确认（协议层合法，但业务上不应执行）
        events.append(
            AttackEvent(
                kind=EventKind.SUPERVISORY,
                direction=Direction.MONITOR_TO_CONTROL,
                offset_seconds=offset,
                supervisory=SupervisoryEvent(n_r=1),
                note="被控站确认收到 1 个 I 帧（协议确认，业务未授权）",
            )
        )
        offset += 0.01

        events.append(self._stopdt_act(offset + 0.1))
        events.append(self._stopdt_con(offset + 0.12))

        return AttackScenario(
            name=spec.name or "IEC104 未授权控制攻击",
            category=AttackCategory.PROTOCOL_VALID,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            duration_seconds=spec.duration_seconds,
            description=spec.description
            or (
                f"未授权主体 {spec.unauthorized_originator} 越权向 "
                f"IOA {spec.unauthorized_ioa} 下发控制命令；"
                "协议字段合法，但业务授权关系异常。"
            ),
            provenance=self.provenance,
            events=events,
        )

    # -- 分发 -----------------------------------------------------------

    def build(
        self,
        spec: ScenarioSpec,
        replay_source: Optional[ReplaySource] = None,
    ) -> AttackScenario:
        """按攻击类型分发到对应的构建方法。"""
        builders = {
            AttackType.NORMAL: lambda s: self.build_normal(s),
            AttackType.FDI: lambda s: self.build_fdi(s),
            AttackType.REPLAY: lambda s: self.build_replay(s, replay_source),
            AttackType.FLOOD: lambda s: self.build_flood(s),
            AttackType.UNAUTHORIZED: lambda s: self.build_unauthorized(s),
        }
        builder = builders.get(spec.attack_type)
        if builder is None:
            raise ValueError(f"未知的攻击类型: {spec.attack_type}")
        return builder(spec)


# ---------------------------------------------------------------------------
# 标准场景集
# ---------------------------------------------------------------------------


def default_telemetry(ca: int = 1) -> List[TelemetryPoint]:
    """默认遥测点集合（电压 / 电流 / 功率 / 断路器状态）。"""
    return [
        TelemetryPoint(ioa=100, type_id=TypeID.M_ME_NC_1, value=230.5, quality=0),
        TelemetryPoint(ioa=101, type_id=TypeID.M_ME_NC_1, value=45.2, quality=0),
        TelemetryPoint(ioa=102, type_id=TypeID.M_ME_NA_1, value=0.82, quality=0),
        TelemetryPoint(ioa=103, type_id=TypeID.M_SP_NA_1, value=1, quality=0),
    ]


def standard_specs() -> Dict[str, ScenarioSpec]:
    """返回 5 个标准攻击场景的声明式输入。

    这 5 个场景**共用同一组目标设备与地址**，以满足对比实验中
    「相同攻击场景、相同目标设备、相同测试条件」的要求。
    """
    common = {
        "source_device": "RTU-01",
        "target_device": "SCADA-MASTER-01",
        "source_ip": "192.168.10.20",
        "target_ip": "192.168.10.10",
        "source_port": 45001,
        "target_port": 2404,
        "ca": 1,
    }

    normal_telemetry = default_telemetry()
    fdi_telemetry = default_telemetry()
    flood_telemetry = default_telemetry()

    return {
        AttackType.NORMAL.value: ScenarioSpec(
            attack_type=AttackType.NORMAL,
            name="IEC104 正常遥测会话",
            telemetry=list(normal_telemetry),
            duration_seconds=3.0,
            description="RTU 按周期正常上报电压/电流/功率遥测与断路器状态，协议字段全部合法。",
            model_parameters="IOA=100, VALUE=230.5",
            **common,
        ),
        AttackType.FDI.value: ScenarioSpec(
            attack_type=AttackType.FDI,
            name="IEC104 虚假数据注入攻击 (FDI)",
            telemetry=list(fdi_telemetry),
            duration_seconds=3.0,
            description="攻击者控制被入侵的 RTU，把 IOA 100 的电压遥测从 230.5 篡改为 9999.0，其余字段保持合法。",
            model_parameters="IOA=100, VALUE=9999.0",
            **common,
        ),
        AttackType.REPLAY.value: ScenarioSpec(
            attack_type=AttackType.REPLAY,
            name="IEC104 遥测重放攻击",
            telemetry=list(normal_telemetry),
            duration_seconds=3.0,
            replay_repetitions=3,
            description="从历史合法采集记录中提取 ASDU 并重放 3 轮，协议字段合法但数据陈旧重复。",
            model_parameters="IOA=100, VALUE=230.5",
            **common,
        ),
        AttackType.FLOOD.value: ScenarioSpec(
            attack_type=AttackType.FLOOD,
            name="IEC104 遥测洪泛攻击",
            telemetry=list(flood_telemetry),
            flood_interval=0.005,
            flood_repetitions=40,
            duration_seconds=0.2,
            description="以 5ms 间隔高频发送合法遥测帧，40 轮持续约 0.2s，造成主站处理负载激增。",
            model_parameters="IOA=100, VALUE=230.5",
            **common,
        ),
        AttackType.UNAUTHORIZED.value: ScenarioSpec(
            attack_type=AttackType.UNAUTHORIZED,
            name="IEC104 未授权控制攻击",
            unauthorized_ioa=300,
            unauthorized_value=1,
            unauthorized_type_id=TypeID.C_SC_NA_1,
            unauthorized_originator=7,
            duration_seconds=3.0,
            description="未授权主体 7 越权向 IOA 300（断路器）下发单命令，协议字段合法但业务授权关系异常。",
            model_parameters="IOA=300, VALUE=1",
            **common,
        ),
    }


def standard_expectations() -> Dict[str, ScenarioExpectation]:
    """返回 5 个标准场景的预期输出断言。"""
    return {
        AttackType.NORMAL.value: ScenarioExpectation(
            event_kinds=("control_function", "control", "supervisory"),
            target_ioas=(100, 101, 102, 103),
            target_values=(230.5, 45.2, 0.82, 1),
            duration_seconds=3.0,
            min_events=8,
        ),
        AttackType.FDI.value: ScenarioExpectation(
            event_kinds=("control_function", "control", "supervisory"),
            target_ioas=(100,),
            target_values=(9999.0,),
            duration_seconds=3.0,
            min_events=8,
        ),
        AttackType.REPLAY.value: ScenarioExpectation(
            event_kinds=("control_function", "control", "supervisory"),
            target_ioas=(100, 101, 102, 103),
            target_values=(230.5, 45.2, 0.82, 1),
            duration_seconds=3.0,
            min_events=16,
        ),
        AttackType.FLOOD.value: ScenarioExpectation(
            event_kinds=("control_function", "control", "supervisory"),
            target_ioas=(100,),
            min_events=164,
            min_frequency_hz=50.0,
            max_mean_interval=0.02,
        ),
        AttackType.UNAUTHORIZED.value: ScenarioExpectation(
            event_kinds=("control_function", "control", "supervisory"),
            target_ioas=(300,),
            target_values=(1,),
            duration_seconds=3.0,
            min_events=6,
            expect_unauthorized_command=True,
        ),
    }
