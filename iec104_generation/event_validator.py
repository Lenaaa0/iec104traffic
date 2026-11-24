"""结构化攻击事件的校验器。

在**编码之前**检查事件字段是否符合 IEC 60870-5-104 规范，把错误定位到
具体字段。这样可以：

* 拒绝非法输入（例如越界的 IOA、未实现的 TypeID）；
* 保证协议异常型攻击的异常**被如实保留**而不是被静默修复；
* 为模型输出提供可解释的失败原因。

校验分两层：
  1. **Schema 层** —— JSON Schema 结构性校验（见 :mod:`iec104_generation.schema`）。
  2. **语义层** —— 本模块：字段范围、类型匹配、COT/TypeID 组合、状态转换。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .constants import (
    SUPPORTED_TYPE_IDS,
    TypeID,
    UFrameFunction,
    UNSUPPORTED_TYPE_IDS,
)
from .protocol_state import DataTransferState
from .schema import (
    AttackEvent,
    AttackScenario,
    EventKind,
    validate_against_schema,
)


@dataclass
class ValidationIssue:
    """一条校验问题。"""

    #: 问题描述。
    message: str
    #: 出问题的事件序号（-1 表示场景级问题）。
    event_index: int = -1
    #: 出问题的字段路径，例如 ``events[3].asdu.ioa``。
    field_path: str = ""
    #: 严重级别：``error`` 表示拒绝，``warning`` 表示提示。
    severity: str = "error"

    def __str__(self) -> str:
        """可读表示。"""
        location = self.field_path or f"event[{self.event_index}]"
        return f"[{self.severity}] {location}: {self.message}"


@dataclass
class ValidationResult:
    """校验结果。"""

    issues: List[ValidationIssue] = field(default_factory=list)
    #: 是否通过（无 error 级别问题）。
    ok: bool = True
    #: 校验的层：``schema`` / ``semantic`` / ``both``。
    layer: str = "both"

    @property
    def errors(self) -> List[ValidationIssue]:
        """仅返回 error 级别的问题。"""
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        """仅返回 warning 级别的问题。"""
        return [i for i in self.issues if i.severity == "warning"]

    def add(self, message: str, event_index: int = -1, field_path: str = "",
            severity: str = "error") -> None:
        """追加一条问题并更新 ``ok`` 标记。"""
        self.issues.append(ValidationIssue(message, event_index, field_path, severity))
        if severity == "error":
            self.ok = False

    def to_dict(self) -> Dict:
        """转为可 JSON 序列化的字典。"""
        return {
            "ok": self.ok,
            "layer": self.layer,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [
                {
                    "severity": i.severity,
                    "event_index": i.event_index,
                    "field_path": i.field_path,
                    "message": i.message,
                }
                for i in self.issues
            ],
        }


class EventValidator:
    """攻击场景校验器。

    Args:
        strict: ``True``（默认）时，任何字段越界都会被拒绝。
            ``False`` 时，越界字段记为 ``error`` 但**允许继续生成**，
            用于构造「协议异常型攻击」样本 —— 让检测器有机会观察到这些
            异常字节。无论 strict 与否，非法字段都**不会**被自动修复。
    """

    def __init__(self, strict: bool = True) -> None:
        """初始化校验器。"""
        self.strict = strict

    def validate(self, scenario: AttackScenario) -> ValidationResult:
        """完整校验一个场景（Schema + 语义）。"""
        result = ValidationResult(layer="both")
        for message in validate_against_schema(scenario.to_dict()):
            result.add(message, field_path="<schema>")
        # 语义层**总是**执行：即使 Schema 层已报错，语义层仍能给出更
        # 具体的中文诊断（例如「IOA 越界: 20000000」），有助于定位问题。
        self._validate_semantics(scenario, result)
        if not self.strict and result.errors:
            result.layer = "non-strict"
        return result

    def validate_scenario_dict(self, data: Dict) -> ValidationResult:
        """校验场景字典（未经 ``AttackScenario`` 构造）。"""
        result = ValidationResult(layer="both")
        for message in validate_against_schema(data):
            result.add(message, field_path="<schema>")
        try:
            scenario = AttackScenario.from_dict(data)
        except (KeyError, ValueError, TypeError) as exc:
            result.add(f"场景字典无法解析: {exc}", field_path="<root>")
            return result
        # 与 :meth:`validate` 一致：Schema 失败也继续跑语义层以给出更具体的诊断
        self._validate_semantics(scenario, result)
        return result

    # -- 语义校验 -------------------------------------------------------

    def _validate_semantics(self, scenario: AttackScenario,
                            result: ValidationResult) -> None:
        """语义层校验。"""
        if not 1 <= scenario.source_port <= 65535:
            result.add(f"源端口越界: {scenario.source_port}",
                       field_path="source_port")
        if not 1 <= scenario.target_port <= 65535:
            result.add(f"目标端口越界: {scenario.target_port}",
                       field_path="target_port")
        if scenario.source_ip == scenario.target_ip:
            result.add(f"源 IP 与目标 IP 相同: {scenario.source_ip}",
                       field_path="source_ip", severity="warning")
        if not scenario.events:
            result.add("事件序列为空", field_path="events")
            return

        transfer_state = DataTransferState.STOPPED
        for idx, event in enumerate(scenario.events):
            base = f"events[{idx}]"
            self._validate_event(event, idx, base, result)
            if event.kind == EventKind.CONTROL_FUNCTION:
                assert event.control_function is not None
                fn = event.control_function.function
                if fn == UFrameFunction.STARTDT_CON:
                    transfer_state = DataTransferState.STARTED
                elif fn == UFrameFunction.STOPDT_CON:
                    transfer_state = DataTransferState.STOPPED
            elif event.kind == EventKind.CONTROL:
                if transfer_state != DataTransferState.STARTED:
                    result.add(
                        "在 STARTDT con 之前发送 I 帧，违反 IEC 60870-5-104 "
                        "§5.2 数据传输启动要求",
                        event_index=idx, field_path=f"{base}.kind")

        offsets = [e.offset_seconds for e in scenario.events]
        for i in range(1, len(offsets)):
            if offsets[i] < offsets[i - 1]:
                result.add(
                    f"事件时间非单调: 第 {i} 个偏移 {offsets[i]} "
                    f"小于第 {i-1} 个的 {offsets[i-1]}",
                    event_index=i, field_path=f"events[{i}].offset_seconds")

    def _validate_event(self, event: AttackEvent, idx: int, base: str,
                        result: ValidationResult) -> None:
        """校验单条事件。"""
        if event.kind == EventKind.CONTROL:
            if event.asdu is None:
                result.add("kind=control 的事件缺少 asdu", event_index=idx,
                           field_path=f"{base}.asdu")
                return
            self._validate_asdu(event.asdu, idx, f"{base}.asdu", result)
        elif event.kind == EventKind.SUPERVISORY:
            if event.supervisory is None:
                result.add("kind=supervisory 的事件缺少 supervisory",
                           event_index=idx, field_path=f"{base}.supervisory")
                return
            if not 0 <= event.supervisory.n_r <= 32767:
                result.add(f"N(R) 越界: {event.supervisory.n_r} (应在 0..32767)",
                           event_index=idx,
                           field_path=f"{base}.supervisory.n_r")
        elif event.kind == EventKind.CONTROL_FUNCTION:
            if event.control_function is None:
                result.add("kind=control_function 的事件缺少 control_function",
                           event_index=idx,
                           field_path=f"{base}.control_function")
                return
            fn = event.control_function.function
            valid_u = {int(x) for x in UFrameFunction}
            if fn not in valid_u:
                result.add(
                    f"U 帧功能码非法: {fn}（合法值: {sorted(valid_u)}）",
                    event_index=idx,
                    field_path=f"{base}.control_function.function")

    def _validate_asdu(self, asdu, idx: int, base: str,
                       result: ValidationResult) -> None:
        """校验 ASDU 字段。"""
        if not 1 <= asdu.type_id <= 255:
            result.add(f"TypeID 越界: {asdu.type_id} (应在 1..255)",
                       event_index=idx, field_path=f"{base}.type_id")
        elif asdu.type_id in UNSUPPORTED_TYPE_IDS:
            result.add(
                f"TypeID {asdu.type_id} ({UNSUPPORTED_TYPE_IDS[asdu.type_id]}) "
                f"尚未实现，无法编码",
                event_index=idx, field_path=f"{base}.type_id")
        elif asdu.type_id not in SUPPORTED_TYPE_IDS:
            result.add(f"TypeID {asdu.type_id} 不是本模块支持的类型",
                       event_index=idx, field_path=f"{base}.type_id")

        if not 0 <= asdu.cot <= 63:
            result.add(f"COT 原因码越界: {asdu.cot} (应在 0..63)",
                       event_index=idx, field_path=f"{base}.cot")
        if not 0 <= asdu.ca <= 65535:
            result.add(f"CA 越界: {asdu.ca} (应在 0..65535)",
                       event_index=idx, field_path=f"{base}.ca")
        if not 0 <= asdu.ioa <= 16777215:
            result.add(f"IOA 越界: {asdu.ioa} (应在 0..16777215)",
                       event_index=idx, field_path=f"{base}.ioa")
        if not 0 <= asdu.originator <= 255:
            result.add(f"OA 越界: {asdu.originator} (应在 0..255)",
                       event_index=idx, field_path=f"{base}.originator")
        if not 0 <= asdu.num_objects <= 255:
            result.add(f"对象数越界: {asdu.num_objects} (应在 0..255)",
                       event_index=idx, field_path=f"{base}.num_objects")
        if asdu.sq and asdu.num_objects == 0:
            result.add("SQ=1 但对象数为 0", event_index=idx,
                       field_path=f"{base}.num_objects", severity="warning")
        self._validate_value(asdu, idx, base, result)

    def _validate_value(self, asdu, idx: int, base: str,
                        result: ValidationResult) -> None:
        """校验业务数据值的类型与范围是否与 TypeID 匹配。"""
        value = asdu.value
        vpath = f"{base}.value"
        is_bool = isinstance(value, bool)
        is_num = isinstance(value, (int, float))

        if asdu.type_id == TypeID.M_SP_NA_1:
            if not (is_bool or (isinstance(value, int) and value in (0, 1))):
                result.add(f"单点信息值必须是 0/1/bool，实际 {value!r}",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.M_DP_NA_1:
            if not (is_bool or (isinstance(value, int) and 0 <= value <= 3)):
                result.add(f"双点信息值必须是 0..3/bool，实际 {value!r}",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.M_ME_NA_1:
            if is_bool or not is_num:
                result.add(f"归一化值必须是数值，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            elif not -1.0 <= float(value) <= 1.0:
                result.add(f"归一化值越界: {value} (应在 -1.0..1.0)",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.M_ME_NB_1:
            if is_bool or not isinstance(value, int):
                result.add(f"标度化值必须是整数，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            elif not -32768 <= value <= 32767:
                result.add(f"标度化值越界: {value} (应在 -32768..32767)",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.M_ME_NC_1:
            if is_bool or not is_num:
                result.add(f"短浮点值必须是数值，实际 {value!r}",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.M_IT_NA_1:
            if is_bool or not isinstance(value, int):
                result.add(f"累计量必须是整数，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            elif not 0 <= value <= 0xFFFFFFFF:
                result.add(f"累计量越界: {value} (应在 0..4294967295)",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id in (TypeID.C_SC_NA_1, TypeID.C_DC_NA_1):
            allowed = (0, 1) if asdu.type_id == TypeID.C_SC_NA_1 else (0, 1, 2)
            if not (is_bool or (isinstance(value, int) and value in allowed)):
                result.add(f"命令值必须是 {allowed} 或 bool，实际 {value!r}",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.C_SE_NA_1:
            if is_bool or not is_num:
                result.add(f"归一化设定值必须是数值，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            elif not -1.0 <= float(value) <= 1.0:
                result.add(f"归一化设定值越界: {value} (应在 -1.0..1.0)",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.C_SE_NB_1:
            if is_bool or not isinstance(value, int):
                result.add(f"标度化设定值必须是整数，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            elif not -32768 <= value <= 32767:
                result.add(f"标度化设定值越界: {value} (应在 -32768..32767)",
                           event_index=idx, field_path=vpath)
        elif asdu.type_id == TypeID.C_IC_NA_1:
            # 总召唤命令 (C_IC_NA_1) 不携带业务值；
            # 召唤限定词 QOI 位于 IOA 之后的独立 1 字节，用 ``quality`` 表达。
            if value is not None:
                result.add(f"总召唤命令不应携带业务值，实际 {value!r}",
                           event_index=idx, field_path=vpath)
            if not 0 <= asdu.quality <= 255:
                result.add(f"QOI 越界: {asdu.quality} (应在 0..255)",
                           event_index=idx, field_path=f"{base}.quality")


def validate_scenario(scenario: AttackScenario) -> ValidationResult:
    """便捷函数：校验一个场景。"""
    return EventValidator().validate(scenario)


def validate_scenario_dict(data: Dict) -> ValidationResult:
    """便捷函数：校验一个场景字典。"""
    return EventValidator().validate_scenario_dict(data)