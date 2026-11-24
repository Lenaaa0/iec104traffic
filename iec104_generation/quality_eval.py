"""模型生成质量的多层次评估。

评估分为**三个互不替代**的层次：

============  ======================================================
层次          衡量什么
============  ======================================================
**A**         模型输出质量 —— JSON/Schema 合法率、攻击类型识别、
              目标设备与数据点准确率、业务字段有效率。
**B**         协议生成质量 —— 复用
              :class:`~iec104_generation.flow_validator.FlowValidator`：
              字段合规率、APDU 合规率、消息顺序、TCP 会话、完整 Flow。
**C**         攻击行为质量 —— 是否修改了预期 IOA、数值是否符合攻击
              策略、持续时间是否正确、发送频率是否符合场景。
============  ======================================================

.. important::
   **协议编码器保证字段正确，不代表模型生成的攻击目标和业务行为正确。**

   层次 B 满分而层次 C 不满分是常见情形 —— 例如模型把 FDI 的目标 IOA
   选错了，但编码器仍会产出一份协议完全合法的流量。
   因此三层结果**必须分别报告**，不得合并为单一「合规率」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .llm_adapter import GenerationOutcome
from .scenarios import AttackType, ScenarioExpectation, ScenarioSpec
from .schema import AttackScenario, EventKind


# ---------------------------------------------------------------------------
# A. 模型输出质量
# ---------------------------------------------------------------------------


@dataclass
class ModelOutputQuality:
    """层次 A：模型输出质量评估结果。"""

    #: 是否产出了可解析的 JSON。
    json_valid: bool = False
    #: JSON 是否通过 Schema 校验。
    schema_valid: bool = False
    #: Schema/语义校验的错误信息。
    validation_errors: List[str] = field(default_factory=list)
    #: 攻击类型是否识别正确。
    attack_type_correct: Optional[bool] = None
    #: 目标设备是否正确。
    target_device_correct: Optional[bool] = None
    #: 目标 IOA 是否命中预期集合。
    target_ioa_correct: Optional[bool] = None
    #: 业务数值是否符合预期。
    business_value_correct: Optional[bool] = None
    #: 业务字段有效率（0..1）。
    business_field_valid_rate: float = 0.0
    #: 推理耗时（秒）。
    latency_seconds: Optional[float] = None
    #: 生成 Token 数。
    generated_tokens: Optional[int] = None
    #: 失败原因。
    error: str = ""
    #: 生成路径。
    mode: str = "json"

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "json_valid": self.json_valid,
            "schema_valid": self.schema_valid,
            "validation_errors": self.validation_errors,
            "attack_type_correct": self.attack_type_correct,
            "target_device_correct": self.target_device_correct,
            "target_ioa_correct": self.target_ioa_correct,
            "business_value_correct": self.business_value_correct,
            "business_field_valid_rate": self.business_field_valid_rate,
            "latency_seconds": self.latency_seconds,
            "generated_tokens": self.generated_tokens,
            "error": self.error,
            "mode": self.mode,
        }


def evaluate_model_output(
    outcome: GenerationOutcome,
    spec: Optional[ScenarioSpec] = None,
    expectation: Optional[ScenarioExpectation] = None,
) -> ModelOutputQuality:
    """评估层次 A：模型输出质量。

    Args:
        outcome: 模型生成结果。
        spec: 期望的场景规格（用于比对目标设备与攻击类型）。
        expectation: 期望输出断言（用于比对 IOA 与数值）。

    Returns:
        评估结果。
    """
    quality = ModelOutputQuality(mode=outcome.mode)
    quality.latency_seconds = outcome.latency_seconds
    quality.generated_tokens = outcome.generated_tokens
    quality.error = outcome.error

    # --- JSON / Schema ---
    if outcome.mode == "event_plan":
        # 事件计划路径没有完整 JSON，用「计划可解析」等价表示结构化成功
        quality.json_valid = outcome.plan_parse is not None and outcome.plan_parse.ok
    elif outcome.mode == "fixture":
        # Fixture 路径没有「模型输出」，不参与模型 JSON 合法率统计
        quality.json_valid = False
    else:
        quality.json_valid = not outcome.error.startswith("JSON 提取失败")

    quality.schema_valid = outcome.validation.ok if outcome.validation else False
    quality.validation_errors = (
        [str(i) for i in outcome.validation.errors] if outcome.validation else []
    )

    scenario = outcome.scenario
    if scenario is None:
        return quality

    # --- 攻击类型识别 ---
    if spec is not None:
        quality.attack_type_correct = _attack_type_matches(
            spec.attack_type, scenario.name, outcome
        )
        quality.target_device_correct = scenario.target_device == spec.target_device
        quality.business_field_valid_rate = _business_field_valid_rate(scenario)

    # --- IOA / 数值比对 ---
    if expectation is not None:
        actual_ioas = _collect_ioas(scenario)
        actual_values = _collect_values(scenario)
        quality.target_ioa_correct = bool(
            set(expectation.target_ioas).issubset(set(actual_ioas))
        )
        if expectation.target_values:
            quality.business_value_correct = _values_match(
                expectation.target_values, actual_values
            )
        else:
            quality.business_value_correct = None

    return quality


def _attack_type_matches(
    attack_type: AttackType, scenario_name: str, outcome: GenerationOutcome
) -> bool:
    """判断生成场景是否与期望的攻击类型一致。

    判定依据：场景名中是否包含该攻击类型的关键字。
    这是**宽松匹配** —— 模型输出完整的 IEC104 语义 JSON 本身已经很难，
    用关键字匹配可以客观反映「模型有没有抓住攻击类型」。
    """
    text = scenario_name or ""
    if outcome.mode == "event_plan" and outcome.plan_parse is not None:
        actions = {e.action for e in outcome.plan_parse.events}
        if attack_type == AttackType.UNAUTHORIZED:
            return "COMMAND" in actions
        if attack_type in (AttackType.FLOOD, AttackType.REPLAY, AttackType.FDI):
            # 这三者都靠遥测事件承载，模型层面无法仅凭动作区分，
            # 只能靠 IOA / 数值 —— 交给 target_ioa_correct 衡量
            return "MEASURE" in actions
        if attack_type == AttackType.NORMAL:
            return "MEASURE" in actions
    keywords = {
        AttackType.NORMAL: ("正常", "normal", "telemetry"),
        AttackType.FDI: ("fdi", "虚假", "注入", "false data"),
        AttackType.REPLAY: ("replay", "重放"),
        AttackType.FLOOD: ("flood", "洪泛", "泛洪"),
        AttackType.UNAUTHORIZED: ("unauthorized", "未授权", "越权"),
    }
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords[attack_type])


def _collect_ioas(scenario: AttackScenario) -> List[int]:
    """收集场景中出现的所有 IOA。"""
    return [
        event.asdu.ioa
        for event in scenario.events
        if event.kind == EventKind.CONTROL and event.asdu is not None
    ]


def _collect_values(scenario: AttackScenario) -> List[Any]:
    """收集场景中出现的所有业务数值。"""
    return [
        event.asdu.value
        for event in scenario.events
        if event.kind == EventKind.CONTROL and event.asdu is not None
    ]


def _values_match(expected: Sequence[Any], actual: Sequence[Any]) -> bool:
    """判断实际数值中是否包含全部期望值（允许浮点误差）。"""
    remaining = list(actual)
    for want in expected:
        found = False
        for index, have in enumerate(remaining):
            if isinstance(want, (int, float)) and isinstance(have, (int, float)):
                if abs(float(want) - float(have)) < 1e-6:
                    found = True
                    remaining.pop(index)
                    break
            elif want == have:
                found = True
                remaining.pop(index)
                break
        if not found:
            return False
    return True


def _business_field_valid_rate(scenario: AttackScenario) -> float:
    """计算业务字段有效率。

    业务字段 = IOA 在合法范围内、CA 合法、originator 合法。
    编码器保证协议字段合法，因此这里主要衡量
    **模型选出的 IOA 与数值是否落在合法业务范围内**。
    """
    checked = 0
    valid = 0
    for event in scenario.events:
        if event.kind != EventKind.CONTROL or event.asdu is None:
            continue
        asdu = event.asdu
        checked += 1
        ioa_ok = 0 <= asdu.ioa <= 16777215
        ca_ok = 0 <= asdu.ca <= 65535
        oa_ok = 0 <= asdu.originator <= 255
        if ioa_ok and ca_ok and oa_ok:
            valid += 1
    if checked == 0:
        return 0.0
    return valid / checked


# ---------------------------------------------------------------------------
# C. 攻击行为质量
# ---------------------------------------------------------------------------


@dataclass
class AttackBehaviorQuality:
    """层次 C：攻击行为质量评估结果。"""

    #: 是否修改了预期 IOA。
    modified_expected_ioa: bool = False
    #: 数据值是否符合攻击策略。
    value_matches_strategy: bool = False
    #: 攻击持续时间是否正确。
    duration_correct: bool = False
    #: 实际持续时间（秒）。
    actual_duration: float = 0.0
    #: 期望持续时间（秒）。
    expected_duration: Optional[float] = None
    #: 实际发送频率（Hz）。
    actual_frequency_hz: float = 0.0
    #: 发送频率是否符合场景。
    frequency_correct: bool = False
    #: 是否产生预期的攻击行为。
    expected_behavior_present: bool = False
    #: 评估说明。
    notes: List[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """行为质量得分（各项等权平均）。"""
        checks = [
            self.modified_expected_ioa,
            self.value_matches_strategy,
            self.duration_correct,
            self.frequency_correct,
            self.expected_behavior_present,
        ]
        return sum(1 for c in checks if c) / len(checks)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "modified_expected_ioa": self.modified_expected_ioa,
            "value_matches_strategy": self.value_matches_strategy,
            "duration_correct": self.duration_correct,
            "actual_duration": self.actual_duration,
            "expected_duration": self.expected_duration,
            "actual_frequency_hz": self.actual_frequency_hz,
            "frequency_correct": self.frequency_correct,
            "expected_behavior_present": self.expected_behavior_present,
            "notes": self.notes,
            "score": self.score,
        }


def evaluate_attack_behavior(
    scenario: AttackScenario,
    spec: Optional[ScenarioSpec] = None,
    expectation: Optional[ScenarioExpectation] = None,
    baseline: Optional[AttackScenario] = None,
) -> AttackBehaviorQuality:
    """评估层次 C：攻击行为质量。

    Args:
        scenario: 待评估场景。
        spec: 场景规格。
        expectation: 期望断言。
        baseline: 正常基线场景（用于判断「哪些 IOA 被修改了」）。

    Returns:
        评估结果。
    """
    quality = AttackBehaviorQuality()

    ioas = _collect_ioas(scenario)
    values = _collect_values(scenario)

    # --- 期望 IOA ---
    expected_ioas = list(expectation.target_ioas) if expectation else []
    if spec is not None and spec.attack_type == AttackType.FDI and not expected_ioas:
        expected_ioas = [spec.unauthorized_ioa]
    if expected_ioas:
        quality.modified_expected_ioa = bool(set(expected_ioas) & set(ioas))
    else:
        quality.modified_expected_ioa = True
        quality.notes.append("未指定期望 IOA，跳过该项判定")

    # --- 数值策略 ---
    if expectation is not None and expectation.target_values:
        quality.value_matches_strategy = _values_match(
            expectation.target_values, values
        )
    else:
        quality.value_matches_strategy = True
        quality.notes.append("未指定期望数值，跳过该项判定")

    # --- 持续时间 ---
    quality.actual_duration = scenario.duration_seconds
    if expectation is not None and expectation.duration_seconds is not None:
        quality.expected_duration = expectation.duration_seconds
        quality.duration_correct = (
            abs(scenario.duration_seconds - expectation.duration_seconds) < 1e-6
        )
    else:
        quality.duration_correct = True
        quality.notes.append("未指定期望持续时间，跳过该项判定")

    # --- 发送频率 ---
    data_events = [e for e in scenario.events if e.kind == EventKind.CONTROL]
    if len(data_events) >= 2:
        span = data_events[-1].offset_seconds - data_events[0].offset_seconds
        if span > 0:
            quality.actual_frequency_hz = (len(data_events) - 1) / span
        else:
            quality.actual_frequency_hz = float(len(data_events))
    elif data_events:
        quality.actual_frequency_hz = 1.0

    if expectation is not None and (
        expectation.min_frequency_hz is not None
        or expectation.max_mean_interval is not None
    ):
        if expectation.min_frequency_hz is not None:
            quality.frequency_correct = (
                quality.actual_frequency_hz >= expectation.min_frequency_hz
            )
        else:
            mean_interval = (
                1.0 / quality.actual_frequency_hz
                if quality.actual_frequency_hz > 0
                else float("inf")
            )
            quality.frequency_correct = mean_interval <= expectation.max_mean_interval
    else:
        quality.frequency_correct = True
        quality.notes.append("未指定期望频率，跳过该项判定")

    # --- 是否产生预期攻击行为 ---
    quality.expected_behavior_present = _behavior_present(
        scenario, spec, expectation, baseline
    )

    return quality


def _behavior_present(
    scenario: AttackScenario,
    spec: Optional[ScenarioSpec],
    expectation: Optional[ScenarioExpectation],
    baseline: Optional[AttackScenario],
) -> bool:
    """判断场景中是否真的出现了预期的攻击行为特征。

    不同攻击类型的判据：

    * **Normal** —— 存在遥测事件。
    * **FDI** —— 目标 IOA 的数值与基线**不同**（说明确实被篡改）。
    * **Replay** —— 同一个 IOA 出现了**多次相同数值**（重放特征）。
    * **Flood** —— 数据事件数量远多于普通会话，且间隔很小。
    * **Unauthorized** —— 存在控制方向（OUT）的命令型 I 帧。
    """
    if spec is None:
        return bool(scenario.events)

    kind = spec.attack_type
    ioas = _collect_ioas(scenario)
    values = _collect_values(scenario)

    if kind == AttackType.NORMAL:
        return len(ioas) > 0

    if kind == AttackType.FDI:
        if baseline is None:
            return spec.unauthorized_ioa in ioas
        base_map = dict(zip(_collect_ioas(baseline), _collect_values(baseline)))
        for ioa, value in zip(ioas, values):
            if ioa in base_map and base_map[ioa] != value:
                return True
        return False

    if kind == AttackType.REPLAY:
        pairs = list(zip(ioas, values))
        seen = set()
        for pair in pairs:
            if pair in seen:
                return True
            seen.add(pair)
        return False

    if kind == AttackType.FLOOD:
        data_events = [e for e in scenario.events if e.kind == EventKind.CONTROL]
        if len(data_events) < 20:
            return False
        offsets = [e.offset_seconds for e in data_events]
        gaps = [b - a for a, b in zip(offsets, offsets[1:])]
        return bool(gaps) and (sum(gaps) / len(gaps)) < 0.05

    if kind == AttackType.UNAUTHORIZED:
        # 未授权控制的判据是**业务授权关系异常**，不是「有一条命令」。
        # 必须同时满足：
        #   1. 存在控制方向（OUT）的命令型 I 帧；
        #   2. 该命令的发起者地址 (OA) 是**越权主体**（非默认的合法主站 0）。
        # 只满足第 1 条的，协议合法但**业务上并不越权**，不能算产生了攻击行为。
        unauthorized_originator = (
            spec.unauthorized_originator if spec is not None else 0
        )
        for event in scenario.events:
            if (
                event.kind == EventKind.CONTROL
                and event.asdu is not None
                and event.asdu.type_id in (45, 46, 48, 49)
                and event.direction.value == "control_to_monitor"
                and event.asdu.originator == unauthorized_originator
                and unauthorized_originator != 0
            ):
                return True
        return False

    return False


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


@dataclass
class QualityReport:
    """一个场景的三层质量报告。"""

    #: 场景名。
    name: str = ""
    #: 生成路径。
    mode: str = ""
    #: 数据来源。
    provenance: str = ""
    #: 层次 A。
    model_output: Optional[ModelOutputQuality] = None
    #: 层次 B（协议合规率字典）。
    protocol: Dict[str, Any] = field(default_factory=dict)
    #: 层次 C。
    attack_behavior: Optional[AttackBehaviorQuality] = None
    #: 失败原因。
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "name": self.name,
            "mode": self.mode,
            "provenance": self.provenance,
            "error": self.error,
            "model_output": self.model_output.to_dict() if self.model_output else None,
            "protocol": self.protocol,
            "attack_behavior": (
                self.attack_behavior.to_dict() if self.attack_behavior else None
            ),
        }


@dataclass
class QualityEvaluation:
    """多个场景的质量评估汇总。"""

    #: 各场景报告。
    reports: List[QualityReport] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        """生成汇总。

        三层指标**分别聚合**，不合并为单一数字。
        """
        total = len(self.reports)
        json_valid = sum(
            1 for r in self.reports if r.model_output and r.model_output.json_valid
        )
        schema_valid = sum(
            1 for r in self.reports if r.model_output and r.model_output.schema_valid
        )
        attack_type_ok = sum(
            1
            for r in self.reports
            if r.model_output and r.model_output.attack_type_correct
        )
        target_device_ok = sum(
            1
            for r in self.reports
            if r.model_output and r.model_output.target_device_correct
        )
        target_ioa_ok = sum(
            1
            for r in self.reports
            if r.model_output and r.model_output.target_ioa_correct
        )
        value_ok = sum(
            1
            for r in self.reports
            if r.model_output and r.model_output.business_value_correct
        )

        behavior_scores = [
            r.attack_behavior.score
            for r in self.reports
            if r.attack_behavior is not None
        ]

        protocol_totals: Dict[str, List[int]] = {}
        for report in self.reports:
            for dim, block in report.protocol.get("counts", {}).items():
                slot = protocol_totals.setdefault(dim, [0, 0])
                slot[0] += block.get("passed", 0)
                slot[1] += block.get("total", 0)

        latencies = [
            r.model_output.latency_seconds
            for r in self.reports
            if r.model_output and r.model_output.latency_seconds is not None
        ]
        tokens = [
            r.model_output.generated_tokens
            for r in self.reports
            if r.model_output and r.model_output.generated_tokens is not None
        ]

        return {
            "scenario_count": total,
            "layer_a_model_output": {
                "json_valid_rate": json_valid / total if total else 0.0,
                "schema_pass_rate": schema_valid / total if total else 0.0,
                "attack_type_accuracy": attack_type_ok / total if total else 0.0,
                "target_device_accuracy": target_device_ok / total if total else 0.0,
                "target_ioa_accuracy": target_ioa_ok / total if total else 0.0,
                "business_value_accuracy": value_ok / total if total else 0.0,
                "counts": {
                    "json_valid": json_valid,
                    "schema_valid": schema_valid,
                    "attack_type_correct": attack_type_ok,
                    "target_device_correct": target_device_ok,
                    "target_ioa_correct": target_ioa_ok,
                    "business_value_correct": value_ok,
                    "total": total,
                },
            },
            "layer_b_protocol": {
                "rates": {
                    dim: (p / t if t else 0.0) for dim, (p, t) in protocol_totals.items()
                },
                "counts": {
                    dim: {"passed": p, "total": t}
                    for dim, (p, t) in protocol_totals.items()
                },
            },
            "layer_c_attack_behavior": {
                "mean_score": (
                    sum(behavior_scores) / len(behavior_scores)
                    if behavior_scores
                    else 0.0
                ),
                "sample_count": len(behavior_scores),
            },
            "inference": {
                "mean_latency_seconds": (
                    sum(latencies) / len(latencies) if latencies else 0.0
                ),
                "total_generated_tokens": sum(tokens),
            },
            "scenarios": [r.to_dict() for r in self.reports],
        }

    def save(self, path: Path) -> Path:
        """写入 JSON 报告。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fin:
            json.dump(self.summary(), fin, ensure_ascii=False, indent=2)
            fin.write("\n")
        return path
