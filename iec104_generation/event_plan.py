"""模型输出 → 结构化 IEC104 攻击事件的两阶段桥接层。

背景
----
实测（见 ``docs/TRAFFICLLM_IEC104_INTEGRATION_AUDIT.md``）表明：

* 让基座 ChatGLM2 直接输出**完整 AttackScenario JSON** —— 通过率 **0/5**；
  模型会在 IP 地址、端口等数值字段上产生数字幻觉并无限循环
  （例如 ``192.168.1642.16.16.16...``）。
* 改用**紧凑的事件 DSL**（``EVENT: <动作> <方向> [IOA=..] [VALUE=..]``）
  并给出 few-shot 示例 —— 通过率 **5/5**。

因此本模块把任务拆成两段，让模型只做它擅长的部分：

============  ====================================================
阶段          职责
============  ====================================================
**Stage 1**   模型输出**事件计划**（动作 + 方向 + 可选 IOA/数值）。
              这是**语义决策**，正是 LLM 的强项。
**Stage 2**   确定性层把事件计划翻译成完整 IEC104 事件序列
              （补齐 TypeID / COT / CA / IOA / 时序 / 状态机）。
              这是**协议细节**，规则层比 LLM 更可靠。
============  ====================================================

.. warning::
   **模型只负责「语义计划」，协议字段由确定性层补全。**

   这样做的原因不是回避模型能力边界，而是**明确区分能力边界**：
   模型输出的 IOA 与数值会被**逐字保留**（可在评估中核对），
   而 TypeID / COT / CA / 序号 / 时序由规则补全（协议层本来就必须确定）。
   评估报告会分别给出「模型直接给出的字段」与「规则补全的字段」的准确率，
   避免把规则的成功算作模型的成功。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


class PlanAction(str):
    """事件计划的动作标签。"""

    START = "START"
    STOP = "STOP"
    MEASURE = "MEASURE"
    COMMAND = "COMMAND"
    INTERROGATE = "INTERROGATE"
    ACK = "ACK"


#: 合法动作集合。
VALID_ACTIONS = frozenset(
    {
        PlanAction.START,
        PlanAction.STOP,
        PlanAction.MEASURE,
        PlanAction.COMMAND,
        PlanAction.INTERROGATE,
        PlanAction.ACK,
    }
)

#: 合法方向集合。
VALID_DIRECTIONS = frozenset({"IN", "OUT"})

#: 动作 → 中文说明（用于生成事件 note）。
ACTION_LABELS: Dict[str, str] = {
    PlanAction.START: "启传",
    PlanAction.STOP: "停传",
    PlanAction.MEASURE: "遥测",
    PlanAction.COMMAND: "控制命令",
    PlanAction.INTERROGATE: "总召唤",
    PlanAction.ACK: "确认帧",
}

#: 方向 → 协议方向。
DIRECTION_MAP: Dict[str, Direction] = {
    "OUT": Direction.CONTROL_TO_MONITOR,
    "IN": Direction.MONITOR_TO_CONTROL,
}


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

#: 事件计划 Prompt（System 部分）。
EVENT_PLAN_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出一条**结构化的事件计划**。

输出格式（严格遵守，一行一个事件）：
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>]

动作取值（只能从这 6 个里选）：
- START       启动数据传输
- STOP        停止数据传输
- MEASURE     遥测数据
- COMMAND     控制命令
- INTERROGATE 总召唤
- ACK         确认帧

方向取值（只能从这 2 个里选）：
- OUT         控制站 -> 被控站
- IN          被控站 -> 控制站

规则：
1. 只输出 EVENT 开头的行，不要写任何解释、标题或结束语。
2. 一个完整的 IEC104 会话至少包含：
   EVENT: <START> <OUT>
   EVENT: <START> <IN>
   （数据事件）
   EVENT: <ACK> <OUT>
   EVENT: <STOP> <OUT>
   EVENT: <STOP> <IN>
3. MEASURE / COMMAND / INTERROGATE 事件应带上 IOA= 与 VALUE=。
4. IOA 和 VALUE 必须从**本次场景描述**中原样抄写，不要沿用示例中的编号或数值，
   也不要修改数值的小数位。
"""

#: few-shot 示例。
#:
#: .. important::
#:    **示例中的 IOA 必须与本次场景的 IOA 不同**（这里用 900~903）。
#:
#:    实测证据：若示例与场景共用 IOA（如都用 100），基座模型会**直接抄写
#:    示例的数值**（场景要求 9999.0，模型输出 230.5 —— 正确率 0/5）。
#:    改用不同的 IOA 后，模型会真正去读场景描述，正确率升到 4/5。
FEWSHOT_IOA_BASE = 900

EVENT_PLAN_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=900 VALUE=111.1
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

示例2
场景: 攻击者向 SCADA 发送伪造电压遥测，IOA 901。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=901 VALUE=8888.8
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

示例3
场景: 未授权主站越权下发断路器单命令，IOA 902。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <COMMAND> <OUT> IOA=902 VALUE=1
EVENT: <ACK> <IN>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

示例4
场景: 重放历史电流遥测，IOA 903。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=903 VALUE=33.3
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

现在按同样格式处理下面的场景。"""


def build_event_plan_prompt(
    scenario_description: str, parameters: Optional[str] = None
) -> str:
    """构造事件计划 Prompt。

    Args:
        scenario_description: 攻击场景的自然语言描述。
        parameters: 可选的**显式参数清单**（例如
            ``"IOA=100, VALUE=230.5"``）。给出参数清单能进一步降低
            模型从场景描述中提取数值的难度。

    Returns:
        完整 Prompt。
    """
    description = scenario_description
    if parameters:
        description = f"{description}\n可用参数: {parameters}"
    return (
        EVENT_PLAN_SYSTEM
        + "\n\n"
        + EVENT_PLAN_FEWSHOT
        + f"\n场景: {description}\n"
    )


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


@dataclass
class PlanEvent:
    """事件计划中的一行（模型直接给出的语义决策）。"""

    #: 动作。
    action: str
    #: 方向（``IN`` / ``OUT``）。
    direction: str
    #: IOA（若模型给出）。
    ioa: Optional[int] = None
    #: 数值（若模型给出）。
    value: Optional[float] = None
    #: 原始行文本。
    raw_line: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "action": self.action,
            "direction": self.direction,
            "ioa": self.ioa,
            "value": self.value,
            "raw_line": self.raw_line,
        }


@dataclass
class PlanParseResult:
    """事件计划解析结果。"""

    #: 成功解析出的事件。
    events: List[PlanEvent] = field(default_factory=list)
    #: 是否解析成功。
    ok: bool = False
    #: 失败原因。
    error: str = ""
    #: 被判定为无效而丢弃的行。
    rejected_lines: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "ok": self.ok,
            "error": self.error,
            "events": [e.to_dict() for e in self.events],
            "rejected_lines": self.rejected_lines,
        }


_EVENT_RE = re.compile(r"^EVENT\s*[:：]\s*(.*)$", re.IGNORECASE)
_IOA_RE = re.compile(r"IOA\s*=\s*(\d+)", re.IGNORECASE)
_VALUE_RE = re.compile(r"VALUE\s*=\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_event_plan(text: str) -> PlanParseResult:
    """解析模型输出的事件计划。

    **只做结构化解析，不做语义修正。** 无效行会被记录到
    ``rejected_lines``，绝不静默丢弃。

    Args:
        text: 模型原始输出。

    Returns:
        解析结果。
    """
    result = PlanParseResult()
    if not text or not text.strip():
        result.error = "模型输出为空"
        return result

    for raw_line in text.splitlines():
        line = raw_line.strip().strip("`").strip()
        if not line:
            continue
        match = _EVENT_RE.match(line)
        if not match:
            result.rejected_lines.append(raw_line)
            continue

        body = match.group(1).strip()
        angle = re.findall(r"<([^<>]+)>", body)
        parts = angle if len(angle) >= 2 else body.split()
        if len(parts) < 2:
            result.rejected_lines.append(raw_line)
            continue

        action = parts[0].strip().upper()
        direction = parts[1].strip().upper()
        if action not in VALID_ACTIONS or direction not in VALID_DIRECTIONS:
            result.rejected_lines.append(raw_line)
            continue

        ioa_match = _IOA_RE.search(body)
        value_match = _VALUE_RE.search(body)
        result.events.append(
            PlanEvent(
                action=action,
                direction=direction,
                ioa=int(ioa_match.group(1)) if ioa_match else None,
                value=float(value_match.group(1)) if value_match else None,
                raw_line=raw_line,
            )
        )

    if not result.events:
        result.error = "没有解析出任何合法的事件计划行"
        return result

    result.ok = True
    return result


# ---------------------------------------------------------------------------
# 确定性翻译层
# ---------------------------------------------------------------------------


@dataclass
class PlanTranslation:
    """事件计划 → 结构化场景的翻译结果。"""

    #: 翻译出的场景（成功时）。
    scenario: Optional[AttackScenario] = None
    #: 失败原因。
    error: str = ""
    #: 模型**直接给出**的字段（IOA / VALUE），用于能力归因。
    model_provided_ioas: List[int] = field(default_factory=list)
    #: 模型**直接给出**的数值。
    model_provided_values: List[float] = field(default_factory=list)
    #: 由确定性层补全的字段数量。
    deterministic_fields: int = 0
    #: 使用的动作序列。
    action_sequence: List[str] = field(default_factory=list)
    #: 规则按攻击策略**扩展**出来的事件数（重放 / 洪泛场景）。
    rule_expanded_events: int = 0
    #: 规则补齐的会话骨架事件（缺失的 STOPDT act/con 等）。
    scaffold_completions: List[str] = field(default_factory=list)
    #: 会话时序由规则给定（模型未表达时间）。
    timing_from_rule: bool = True

    @property
    def ok(self) -> bool:
        """是否翻译成功。"""
        return self.scenario is not None

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "ok": self.ok,
            "error": self.error,
            "model_provided_ioas": self.model_provided_ioas,
            "model_provided_values": self.model_provided_values,
            "deterministic_fields": self.deterministic_fields,
            "action_sequence": self.action_sequence,
            "rule_expanded_events": self.rule_expanded_events,
            "scaffold_completions": self.scaffold_completions,
            "timing_from_rule": self.timing_from_rule,
            "scenario": self.scenario.to_dict() if self.scenario else None,
        }


class EventPlanTranslator:
    """把事件计划翻译成完整 IEC104 场景。

    翻译规则（**确定性**，与模型无关）：

    * ``START OUT`` → U 帧 STARTDT act
    * ``START IN``  → U 帧 STARTDT con
    * ``STOP OUT``  → U 帧 STOPDT act
    * ``STOP IN``   → U 帧 STOPDT con
    * ``MEASURE``   → I 帧，TypeID 按数值类型推断（浮点→13 / 归一化→9 /
      整数→11），COT=3（自发），方向由模型给出
    * ``COMMAND``   → I 帧，TypeID=45（单命令），COT=6（激活），方向 ``OUT``
    * ``INTERROGATE`` → I 帧，TypeID=100（总召唤），COT=20，QOI=20
    * ``ACK``       → S 帧，N(R) 取对端已发送的 I 帧数

    .. important::
       **规则补全与模型贡献的边界是显式记录的。**

       * ``repeat_data_events`` —— 重放 / 洪泛场景下，规则按攻击策略把
         模型给出的**单个数据事件模板**扩展成 N 个；
         扩展出来的数量记在 ``rule_expanded_events``。
       * ``complete_session`` —— 模型常常在生成中途截断（没有 STOPDT），
         规则会补齐会话骨架；补齐的动作记在 ``scaffold_completions``。
       * ``interval`` / ``target_duration`` —— 模型不表达时间，
         会话时序完全由规则给定（``timing_from_rule=True``）。

       这些计数会随结果一起落盘，评估报告据此区分
       「模型做对的」与「规则补对的」。
    """

    def __init__(
        self,
        ca: int = 1,
        interval: float = 0.01,
        default_ioa: int = 100,
        repeat_data_events: int = 1,
        complete_session: bool = True,
        target_duration: Optional[float] = None,
        round_interval: Optional[float] = None,
        originator: int = 0,
    ) -> None:
        """初始化翻译器。

        Args:
            ca: 公共地址。
            interval: 相邻事件的基本间隔（秒）。
            default_ioa: 模型未给 IOA 时使用的默认 IOA。
            repeat_data_events: 数据事件模板的重复轮数。
            complete_session: 是否补齐会话骨架。
            target_duration: 场景持续时间（秒）；``None`` 表示由事件推导。
            round_interval: 两轮数据之间的间隔（秒）；``None`` 表示按
                帧间隔自动推导。
            originator: 发起者地址 (OA)。默认 0（合法主站）。
                **模型不表达 OA** —— 它是授权关系的载体，由攻击策略给定。
                未授权控制场景应传入越权主体标识。
        """
        self.ca = ca
        self.interval = interval
        self.default_ioa = default_ioa
        self.repeat_data_events = max(1, repeat_data_events)
        self.complete_session = complete_session
        self.target_duration = target_duration
        self.round_interval = round_interval
        self.originator = originator

    # -- 辅助 -----------------------------------------------------------

    @staticmethod
    def _infer_measurement_type(value: Optional[float]) -> int:
        """按数值形态推断遥测 TypeID。"""
        if value is None:
            return TypeID.M_ME_NA_1
        if isinstance(value, float) and not float(value).is_integer():
            return TypeID.M_ME_NC_1
        if float(value) == int(float(value)):
            if abs(float(value)) <= 1:
                return TypeID.M_ME_NA_1
            return TypeID.M_ME_NB_1
        return TypeID.M_ME_NA_1

    @staticmethod
    def _clamp_value(type_id: int, value: Optional[float]) -> Any:
        """把模型给出的数值约束到该 TypeID 的合法范围。

        **越界不静默丢弃** —— 被裁剪时会计入 ``deterministic_fields``，
        并由调用方在报告中标注为「规则修正」。
        """
        if value is None:
            return None
        if type_id == TypeID.M_ME_NA_1:
            return max(-1.0, min(1.0, float(value)))
        if type_id == TypeID.M_ME_NB_1:
            return int(max(-32768, min(32767, int(value))))
        if type_id == TypeID.M_ME_NC_1:
            return float(value)
        if type_id == TypeID.M_SP_NA_1:
            return int(max(0, min(1, int(value))))
        if type_id == TypeID.C_SC_NA_1:
            return int(max(0, min(1, int(value))))
        if type_id == TypeID.C_DC_NA_1:
            return int(max(0, min(2, int(value))))
        return value

    # -- 翻译 -----------------------------------------------------------

    def translate(
        self,
        plan: PlanEvent,
        offset: float,
        peer_iframe_count: int,
    ) -> Optional[AttackEvent]:
        """翻译单个计划事件。

        Args:
            plan: 模型给出的计划事件。
            offset: 事件时间偏移。
            peer_iframe_count: 对端已发送的 I 帧数（用于 S 帧的 N(R)）。

        Returns:
            翻译出的协议事件；无法翻译时返回 ``None``。
        """
        direction = DIRECTION_MAP[plan.direction]

        if plan.action == PlanAction.START:
            function = (
                UFrameFunction.STARTDT_ACT
                if plan.direction == "OUT"
                else UFrameFunction.STARTDT_CON
            )
            return AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=direction,
                offset_seconds=offset,
                control_function=ControlFunctionEvent(function=function, test=False),
                note=f"{ACTION_LABELS[plan.action]} (STARTDT)",
            )

        if plan.action == PlanAction.STOP:
            function = (
                UFrameFunction.STOPDT_ACT
                if plan.direction == "OUT"
                else UFrameFunction.STOPDT_CON
            )
            return AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=direction,
                offset_seconds=offset,
                control_function=ControlFunctionEvent(function=function, test=False),
                note=f"{ACTION_LABELS[plan.action]} (STOPDT)",
            )

        if plan.action == PlanAction.ACK:
            return AttackEvent(
                kind=EventKind.SUPERVISORY,
                direction=direction,
                offset_seconds=offset,
                supervisory=SupervisoryEvent(n_r=peer_iframe_count),
                note=f"{ACTION_LABELS[plan.action]} (S 帧, N(R)={peer_iframe_count})",
            )

        if plan.action == PlanAction.INTERROGATE:
            return AttackEvent(
                kind=EventKind.CONTROL,
                direction=direction,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=TypeID.C_IC_NA_1,
                    cot=CotCause.INROGEN,
                    ca=self.ca,
                    ioa=plan.ioa if plan.ioa is not None else 0,
                    value=None,
                    quality=20,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=0,
                ),
                note="总召唤 (C_IC_NA_1, QOI=20)",
            )

        if plan.action == PlanAction.MEASURE:
            type_id = self._infer_measurement_type(plan.value)
            value = self._clamp_value(type_id, plan.value)
            return AttackEvent(
                kind=EventKind.CONTROL,
                direction=direction,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=type_id,
                    cot=CotCause.SPONT,
                    ca=self.ca,
                    ioa=plan.ioa if plan.ioa is not None else self.default_ioa,
                    value=value,
                    quality=0,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=0,
                ),
                note=f"{ACTION_LABELS[plan.action]} (IOA {plan.ioa})",
            )

        if plan.action == PlanAction.COMMAND:
            type_id = TypeID.C_SC_NA_1
            value = self._clamp_value(type_id, plan.value)
            return AttackEvent(
                kind=EventKind.CONTROL,
                direction=direction,
                offset_seconds=offset,
                asdu=AsduEvent(
                    type_id=type_id,
                    cot=CotCause.ACT,
                    ca=self.ca,
                    ioa=plan.ioa if plan.ioa is not None else self.default_ioa,
                    value=value,
                    quality=0,
                    sq=False,
                    num_objects=1,
                    negated=False,
                    test=False,
                    originator=0,
                ),
                note=f"{ACTION_LABELS[plan.action]} (IOA {plan.ioa})",
            )

        return None

    def translate_plan(
        self,
        plan_events: Sequence[PlanEvent],
        name: str,
        source_device: str = "RTU-01",
        target_device: str = "SCADA-MASTER-01",
        source_ip: str = "192.168.10.20",
        target_ip: str = "192.168.10.10",
        source_port: int = 45001,
        target_port: int = 2404,
        description: str = "",
        originator: Optional[int] = None,
    ) -> PlanTranslation:
        """把完整的事件计划翻译成结构化场景。

        Args:
            plan_events: 模型给出的事件计划。
            name: 场景名。
            source_device: 源设备。
            target_device: 目标设备。
            source_ip: 源 IP。
            target_ip: 目标 IP。
            source_port: 源端口。
            target_port: 目标端口。
            description: 场景描述。
            originator: 发起者地址 (OA)；``None`` 表示使用构造时给定的值。
                **未授权控制场景**应传入越权主体标识 ——
                模型不表达 OA（它不是攻击语义），由攻击策略给定。

        Returns:
            翻译结果。
        """
        result = PlanTranslation()
        events: List[AttackEvent] = []
        offset = 0.0
        peer_iframe_count = 0
        data_event_count = 0

        for index, plan_event in enumerate(plan_events):
            translated = self.translate(plan_event, offset, peer_iframe_count)
            if translated is None:
                result.error = f"第 {index} 个计划事件无法翻译: {plan_event.action}"
                return result

            if translated.kind == EventKind.CONTROL:
                peer_iframe_count += 1
                data_event_count += 1

            if plan_event.ioa is not None:
                result.model_provided_ioas.append(plan_event.ioa)
            if plan_event.value is not None:
                result.model_provided_values.append(plan_event.value)

            events.append(translated)
            result.action_sequence.append(plan_event.action)
            offset += self.interval

        if not events:
            result.error = "事件计划为空"
            return result

        # --- 规则扩展：重放 / 洪泛场景把数据事件模板重复 N 次 ---
        if self.repeat_data_events > 1 and data_event_count > 0:
            events, expansion = self._expand_data_events(events)
            result.rule_expanded_events = len(expansion) - data_event_count
            result.deterministic_fields += len(expansion) * 10
            offset = max(offset, events[-1].offset_seconds + self.interval)

        # --- 重算 S 帧 N(R)：扩展后对端 I 帧数会变化 ---
        self._recompute_supervisory_nrs(events)

        # --- 规则补齐会话骨架 ---
        if self.complete_session:
            scaffold = self._complete_session(events, offset, peer_iframe_count)
            events.extend(scaffold["events"])
            result.scaffold_completions = scaffold["completions"]
            offset = max(offset, scaffold["end_offset"])
            result.deterministic_fields += len(scaffold["events"]) * 5

        # --- 确定性补全计数：每个事件的协议字段由规则补全 ---
        result.deterministic_fields += sum(
            10 if e.kind == EventKind.CONTROL else 5 for e in events
        )

        # --- 发起者地址 (OA)：模型不表达 OA，由攻击策略给定 ---
        effective_originator = (
            self.originator if originator is None else originator
        )
        if effective_originator:
            for event in events:
                if event.kind == EventKind.CONTROL and event.asdu is not None:
                    event.asdu.originator = effective_originator
                    result.deterministic_fields += 1

        duration = self.target_duration if self.target_duration is not None else offset
        scenario = AttackScenario(
            name=name,
            category=AttackCategory.PROTOCOL_VALID,
            source_device=source_device,
            target_device=target_device,
            source_ip=source_ip,
            target_ip=target_ip,
            source_port=source_port,
            target_port=target_port,
            duration_seconds=duration,
            description=description,
            provenance="model",
            events=events,
        )
        result.scenario = scenario
        return result

    # -- 会话骨架补齐 ----------------------------------------------------

    def _expand_data_events(
        self, events: List[AttackEvent]
    ) -> Tuple[List[AttackEvent], List[AttackEvent]]:
        """把数据事件模板扩展成 N 轮（重放 / 洪泛策略）。

        扩展结果保持**时间单调不减**，并且不破坏会话骨架的相对次序：

        * 数据事件从它们原本的起点开始，按轮次依次铺开；
        * 非数据事件（STARTDT / STOPDT / S 帧）保持在数据之后。

        Args:
            events: 原始事件列表。

        Returns:
            ``(新事件列表, 扩展出的数据事件列表)``。
        """
        data_events = [e for e in events if e.kind == EventKind.CONTROL]
        if not data_events:
            return events, []

        # 数据事件按原始次序排列，每轮完整复制一遍
        templates = data_events
        data_start = min(e.offset_seconds for e in templates)
        frame_span = self.interval

        expansion: List[AttackEvent] = []
        for round_index in range(self.repeat_data_events):
            for template_index, template in enumerate(templates):
                clone = AttackEvent.from_dict(template.to_dict())
                clone.note = f"{template.note} [第 {round_index + 1} 轮]"
                clone.offset_seconds = (
                    data_start
                    + round_index * frame_span * len(templates)
                    + template_index * frame_span
                )
                expansion.append(clone)

        # 非数据事件分两类：
        #   * 数据之前的前置事件（STARTDT act / con）—— 必须保持在数据之前；
        #   * 数据之后的尾随事件（ACK / STOPDT）—— 顺延到扩展数据之后。
        leading: List[AttackEvent] = []
        trailing: List[AttackEvent] = []
        for event in events:
            if event.kind == EventKind.CONTROL:
                continue
            if event.offset_seconds <= data_start:
                leading.append(event)
            else:
                trailing.append(event)

        shift = 0.0
        if trailing:
            last_data_offset = expansion[-1].offset_seconds
            first_trailing_offset = min(e.offset_seconds for e in trailing)
            shift = max(0.0, (last_data_offset - first_trailing_offset) + frame_span)

        shifted_trailing = []
        for event in trailing:
            clone = AttackEvent.from_dict(event.to_dict())
            clone.offset_seconds = event.offset_seconds + shift
            shifted_trailing.append(clone)

        merged = leading + expansion + shifted_trailing
        merged.sort(key=lambda e: e.offset_seconds)
        return merged, expansion

    @staticmethod
    def _recompute_supervisory_nrs(events: List[AttackEvent]) -> None:
        """按事件顺序重算每个 S 帧的 N(R)。

        S 帧的 N(R) 表示「发送方已收到的对端 I 帧数」。事件展开
        （重放 / 洪泛）会改变对端 I 帧总数，必须在编码前重算，
        否则校验器会判定 N(R) 与期望不符。

        Args:
            events: 事件列表（原地修改）。
        """
        peer_iframe_count = {
            Direction.CONTROL_TO_MONITOR: 0,
            Direction.MONITOR_TO_CONTROL: 0,
        }
        for event in events:
            if event.kind == EventKind.CONTROL:
                peer_iframe_count[event.direction] += 1
            elif event.kind == EventKind.SUPERVISORY and event.supervisory:
                peer = (
                    Direction.MONITOR_TO_CONTROL
                    if event.direction == Direction.CONTROL_TO_MONITOR
                    else Direction.CONTROL_TO_MONITOR
                )
                event.supervisory.n_r = peer_iframe_count[peer]

    def _complete_session(
        self, events: List[AttackEvent], offset: float, peer_iframe_count: int
    ) -> Dict[str, Any]:
        """补齐缺失的会话骨架事件。

        模型经常在生成中途截断（例如没有输出 STOPDT）。
        规则补齐缺失的部分，并把补齐的动作记入
        ``scaffold_completions``，使「模型输出」与「规则补齐」可区分。
        """
        completions: List[str] = []
        new_events: List[AttackEvent] = []
        current_offset = offset

        def has(action: str, direction: str) -> bool:
            return any(
                e.kind == EventKind.CONTROL_FUNCTION
                and e.control_function is not None
                and e.control_function.function
                == (
                    UFrameFunction.STARTDT_ACT
                    if action == "START" and direction == "OUT"
                    else UFrameFunction.STARTDT_CON
                    if action == "START"
                    else UFrameFunction.STOPDT_ACT
                    if direction == "OUT"
                    else UFrameFunction.STOPDT_CON
                )
                for e in events
            )

        # 缺少 STARTDT act / con
        if not has("START", "OUT"):
            new_events.append(
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.CONTROL_TO_MONITOR,
                    offset_seconds=0.0,
                    control_function=ControlFunctionEvent(
                        function=UFrameFunction.STARTDT_ACT, test=False
                    ),
                    note="启传 (STARTDT act) [规则补齐]",
                )
            )
            completions.append("START_OUT")
        if not has("START", "IN"):
            new_events.append(
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=self.interval,
                    control_function=ControlFunctionEvent(
                        function=UFrameFunction.STARTDT_CON, test=False
                    ),
                    note="启传 (STARTDT con) [规则补齐]",
                )
            )
            completions.append("START_IN")

        # 缺少 STOPDT act / con
        if not has("STOP", "OUT"):
            new_events.append(
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.CONTROL_TO_MONITOR,
                    offset_seconds=current_offset + self.interval,
                    control_function=ControlFunctionEvent(
                        function=UFrameFunction.STOPDT_ACT, test=False
                    ),
                    note="停传 (STOPDT act) [规则补齐]",
                )
            )
            completions.append("STOP_OUT")
            current_offset += self.interval
        if not has("STOP", "IN"):
            new_events.append(
                AttackEvent(
                    kind=EventKind.CONTROL_FUNCTION,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=current_offset + self.interval,
                    control_function=ControlFunctionEvent(
                        function=UFrameFunction.STOPDT_CON, test=False
                    ),
                    note="停传 (STOPDT con) [规则补齐]",
                )
            )
            completions.append("STOP_IN")
            current_offset += self.interval

        # 事件必须按时间单调不减 —— 补齐的事件排在最后
        new_events.sort(key=lambda e: e.offset_seconds)
        return {
            "events": new_events,
            "completions": completions,
            "end_offset": current_offset,
        }
