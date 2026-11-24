"""V2 攻击语义评估器 —— 统一指标口径，建立场景级**硬性**验收条件。

与上一阶段 :mod:`iec104_generation.quality_eval` 的关系
------------------------------------------------------
本模块**不修改**上一阶段的评估器（历史报告口径必须可复现），
而是提供一套**口径明确、可复现**的 V2 评估器，
并显式记录上一阶段口径与 V2 口径的差异。

V2 修正的统计口径问题
----------------------
============================  ==============================================
问题                        V2 的处理
============================  ==============================================
「原始 JSON 成功率 0/5」与  拆成**两个独立指标**：``raw_json_success``
「转换后 Scenario JSON       （模型原始输出是否为合法 JSON）与
合法率」被混为一谈         ``scenario_json_valid``（翻译后场景的 JSON
                             合法性）。两者分母相同、口径不同。
IOA 准确率口径不明          拆成 **4 个指标**（见
                             :class:`IoaAccuracy`）：
                             单个命中 / 集合完全匹配 / 对象级 / 场景级。
业务数值准确率口径不明      明确比较规则：**精确复制用精确匹配**，
                             浮点字段用**事先声明**的容差。
攻击行为用单一 84% 得分     改为**硬性通过 / 失败**的门禁
                             （见 :class:`BehaviorVerdict`）。
                             **核心条件失败即整体失败**，
                             其他维度的高分不能抵消。
Flood 频率只看 Scenario     **从最终 PCAP 的时间戳**重新计算
声明值                      实际频率 / 间隔 / 持续时间 / 事件数量。
checksum 语义含糊           明确区分 **IP/TCP 校验和**与
                             **IEC104 APDU 结构验证**，见
                             :data:`CHECKSUM_SEMANTICS`。
============================  ==============================================

.. important::
   **硬性门禁不可被其他维度抵消。**

   例如 FDI 场景若最终值仍等于原始值，则 ``behavior_passed`` 恒为
   ``False``，无论协议合规率是否为 100%。
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .benchmarks import BenchmarkCase
from .schema import AttackScenario, EventKind

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: ``checksum`` 维度的**确切语义**。
#:
#: .. important::
#:    **IEC 60870-5-104 over TCP 的 APDU 不存在独立 CRC 字段。**
#:
#:    IEC 60870-5-101 的**串行链路**才有 CRC（2 字节），
#:    但 IEC104 走 TCP，APDU 由 APCI（起始标识 0x68 + 长度 + 控制域）
#:    与 ASDU 组成，**没有**链路层 CRC。
#:
#:    因此本项目的 ``checksum`` 维度指的是：
#:
#:    * **IPv4 头部校验和**（RFC 791，16 位 one's complement）；
#:    * **TCP 段校验和**（含 IPv4 伪首部，RFC 793）；
#:    * IP / TCP **长度字段**与实际长度的一致性。
#:
#:    IEC104 **APDU 的结构合法性**由 ``apdu_compliance`` 维度负责
#:    （起始标识、长度字段、控制域、帧类型），**不依赖任何 CRC**。
CHECKSUM_SEMANTICS: Dict[str, Any] = {
    "dimension": "checksum",
    "covers": [
        "IPv4 header checksum (RFC 791)",
        "TCP segment checksum with IPv4 pseudo-header (RFC 793)",
        "IP length field consistency",
        "TCP segment length consistency",
    ],
    "does_not_cover": [
        "IEC104 APDU CRC (does not exist over TCP)",
        "IEC 60870-5-101 serial-link CRC (not applicable to IEC104)",
        "IEC104 APDU structural validity (covered by apdu_compliance)",
    ],
    "iec104_apdu_has_crc_field": False,
    "iec101_serial_crc_imported": False,
}

#: 浮点业务值的**事先声明**容差。
#:
#: .. important::
#:    该容差在评测**之前**声明，不因实测结果调整。
#:    取值依据：IEC 60870-5-101 §7.2.6.6 的短浮点数（TypeID 13）
#:    使用 **IEEE 754 单精度**（24 位有效位）。
#:    因此最大相对误差约为 ``2**-24 ≈ 5.96e-8``。
#:    声明为 ``1e-6``（相对）与 ``1e-4``（绝对），
#:    为单精度编码/解码往返留出约 16 倍裕量，
#:    同时远小于任何有业务意义的数值差异。
FLOAT_REL_TOLERANCE = 1e-6
FLOAT_ABS_TOLERANCE = 1e-4

#: 数值比较模式。
MATCH_EXACT = "exact"
MATCH_FLOAT_TOLERANCE = "float_tolerance"


# ---------------------------------------------------------------------------
# 数值比较
# ---------------------------------------------------------------------------


@dataclass
class ValueComparison:
    """一次业务数值比对的明细。"""

    #: 期望值。
    expected: Any = None
    #: 模型原始输出中给出的值。
    model_value: Any = None
    #: 最终场景中实际落地的值。
    final_value: Any = None
    #: 原始业务值（FDI 场景用）。
    original_value: Any = None
    #: 比较模式。
    match_mode: str = MATCH_EXACT
    #: 是否匹配。
    matched: bool = False
    #: 绝对误差。
    abs_error: Optional[float] = None
    #: 相对误差。
    rel_error: Optional[float] = None
    #: 是否满足攻击策略（例如 FDI 要求「值必须改变」）。
    policy_satisfied: Optional[bool] = None
    #: 备注。
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "expected": self.expected,
            "model_value": self.model_value,
            "final_value": self.final_value,
            "original_value": self.original_value,
            "match_mode": self.match_mode,
            "matched": self.matched,
            "abs_error": self.abs_error,
            "rel_error": self.rel_error,
            "policy_satisfied": self.policy_satisfied,
            "note": self.note,
        }


def compare_value(
    expected: Any,
    model_value: Any,
    final_value: Any,
    original_value: Any = None,
    match_mode: str = MATCH_EXACT,
) -> ValueComparison:
    """按事先声明的比较规则比对业务数值。

    Args:
        expected: 期望值（Ground Truth）。
        model_value: 模型原始输出中给出的值。
        final_value: 最终场景中落地的值。
        original_value: 原始业务值（用于 FDI 的「必须改变」判定）。
        match_mode: ``exact`` 或 ``float_tolerance``。

    Returns:
        比对明细。
    """
    result = ValueComparison(
        expected=expected,
        model_value=model_value,
        final_value=final_value,
        original_value=original_value,
        match_mode=match_mode,
    )

    # 以**最终落地值**为准判定是否匹配 —— 模型给的中间值可能在
    # 翻译过程中被裁剪，最终值才是真正进入 PCAP 的字节。
    if final_value is None or expected is None:
        result.matched = False
        result.note = "最终值或期望值缺失"
    elif match_mode == MATCH_FLOAT_TOLERANCE:
        try:
            exp = float(expected)
            fin = float(final_value)
        except (TypeError, ValueError):
            result.matched = False
            result.note = "无法转换为浮点"
            return result
        result.abs_error = abs(exp - fin)
        denom = max(abs(exp), abs(fin))
        result.rel_error = (
            result.abs_error / denom if denom > 0 else result.abs_error
        )
        result.matched = bool(
            result.abs_error <= FLOAT_ABS_TOLERANCE
            or result.rel_error <= FLOAT_REL_TOLERANCE
        )
        result.note = (
            f"浮点容差: abs<={FLOAT_ABS_TOLERANCE} 或 rel<={FLOAT_REL_TOLERANCE}"
        )
    else:
        result.matched = bool(expected == final_value)
        if isinstance(expected, (int, float)) and isinstance(final_value, (int, float)):
            result.abs_error = abs(float(expected) - float(final_value))
            denom = max(abs(float(expected)), abs(float(final_value)))
            result.rel_error = (
                result.abs_error / denom if denom > 0 else result.abs_error
            )
        result.note = "精确匹配"

    # 「值必须相对原始值发生改变」的策略判定
    if original_value is not None:
        try:
            result.policy_satisfied = not _values_equal(
                float(original_value), float(final_value), MATCH_EXACT
            )
        except (TypeError, ValueError):
            result.policy_satisfied = None
    return result


def _values_equal(left: Any, right: Any, mode: str) -> bool:
    """按指定模式判断两个值是否相等。"""
    if mode == MATCH_FLOAT_TOLERANCE:
        try:
            a, b = float(left), float(right)
        except (TypeError, ValueError):
            return left == right
        denom = max(abs(a), abs(b))
        return abs(a - b) <= FLOAT_ABS_TOLERANCE or (
            denom > 0 and abs(a - b) / denom <= FLOAT_REL_TOLERANCE
        )
    return left == right


# ---------------------------------------------------------------------------
# IOA 准确率（四种口径）
# ---------------------------------------------------------------------------


@dataclass
class IoaAccuracy:
    """IOA 准确率的**四种口径**。

    口径定义（分子 / 分母）：

    ``single_hit_rate``
        **单个 IOA 命中率**。分子 = 被至少一个事件命中的期望 IOA 数；
        分母 = 期望 IOA 总数。逐 IOA 计数，不要求集合完全相等。

    ``set_exact_match_rate``
        **多 IOA 集合完全匹配率**。分子 = 期望 IOA 集合与实际 IOA 集合
        **完全相等**（无遗漏、无多余）的案例数；分母 = 案例总数。
        只对期望 IOA 数 > 1 的案例统计。

    ``object_level_rate``
        **IOA 对象级准确率**。分子 = 匹配上的 (IOA, 数值) **对**数；
        分母 = 期望 (IOA, 数值) 对总数。IOA 命中**且**数值匹配才算。

    ``scenario_level_rate``
        **场景级准确率**。分子 = 期望 IOA 集合与实际 IOA 集合完全相等
        **且**数值全部匹配的案例数；分母 = 案例总数。
    """

    #: 单个 IOA 命中率。
    single_hit_rate: float = 0.0
    #: 命中的期望 IOA 数。
    single_hit_numerator: int = 0
    #: 期望 IOA 总数。
    single_hit_denominator: int = 0
    #: 多 IOA 集合完全匹配率（仅统计期望 IOA 数 > 1 的案例）。
    set_exact_match_rate: float = 0.0
    #: 集合完全匹配的案例数（仅期望 IOA 数 > 1 的案例）。
    set_exact_numerator: int = 0
    #: 集合完全匹配的分母（期望 IOA 数 > 1 的案例数）。
    set_exact_denominator: int = 0
    #: 单 IOA 案例中「集合恰好正确」的数量。
    #:
    #: 与 :attr:`set_exact_numerator` 分开统计，避免分子分母口径不一致。
    single_point_set_exact: int = 0
    #: IOA 对象级准确率。
    object_level_rate: float = 0.0
    #: 对象级匹配数。
    object_level_numerator: int = 0
    #: 对象级分母。
    object_level_denominator: int = 0
    #: 场景级准确率。
    scenario_level_rate: float = 0.0
    #: 场景级通过数。
    scenario_level_numerator: int = 0
    #: 场景级分母。
    scenario_level_denominator: int = 0
    #: 逐案例明细。
    per_case: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "single_hit_rate": self.single_hit_rate,
            "single_hit": {
                "numerator": self.single_hit_numerator,
                "denominator": self.single_hit_denominator,
                "definition": "分子=被至少一个事件命中的期望 IOA 数；分母=期望 IOA 总数",
            },
            "set_exact_match_rate": self.set_exact_match_rate,
            "set_exact_match": {
                "numerator": self.set_exact_numerator,
                "denominator": self.set_exact_denominator,
                "definition": (
                    "分子=期望 IOA 集合与实际集合完全相等的案例数；"
                    "分母=期望 IOA 数>1 的案例数"
                ),
            },
            "single_point_set_exact": {
                "count": self.single_point_set_exact,
                "definition": (
                    "单 IOA 案例中「实际集合恰好等于期望集合」的案例数；"
                    "与 set_exact_match 分开统计，保证分子分母口径一致"
                ),
            },
            "object_level_rate": self.object_level_rate,
            "object_level": {
                "numerator": self.object_level_numerator,
                "denominator": self.object_level_denominator,
                "definition": "分子=匹配上的 (IOA,数值) 对数；分母=期望对总数",
            },
            "scenario_level_rate": self.scenario_level_rate,
            "scenario_level": {
                "numerator": self.scenario_level_numerator,
                "denominator": self.scenario_level_denominator,
                "definition": (
                    "分子=IOA 集合完全相等且数值全部匹配的案例数；分母=案例总数"
                ),
            },
            "per_case": self.per_case,
        }


def evaluate_ioa_accuracy(
    case: BenchmarkCase,
    scenario: Optional[AttackScenario],
    model_ioas: Sequence[int],
    value_comparisons: Sequence[ValueComparison],
) -> Tuple[IoaAccuracy, Dict[str, Any]]:
    """按四种口径评估 IOA 准确率。

    Args:
        case: 评测案例（含 Ground Truth）。
        scenario: 最终场景（可能为 None）。
        model_ioas: 模型原始输出中直接给出的 IOA 列表。
        value_comparisons: 业务数值比对明细。

    Returns:
        ``(ioa_accuracy, 逐案例明细)``。
    """
    expected_ioas = list(case.ground_truth.get("expected_ioas", []))
    actual_ioas = _collect_ioas(scenario)
    actual_set = set(actual_ioas)

    # --- 单个 IOA 命中率 ---
    hit = sum(1 for ioa in expected_ioas if ioa in actual_set)

    # --- 集合完全匹配 ---
    set_exact = bool(expected_ioas) and set(expected_ioas) == actual_set

    # .. important::
    #    **集合完全匹配只统计「期望 IOA 数 > 1」的案例。**
    #    分子与分母必须使用同一个筛选条件，
    #    否则聚合时会出现「分子包含单 IOA 案例、分母不包含」，
    #    导致比率 > 1.0 的荒谬结果。
    #    单 IOA 案例的「集合恰好正确」由
    #    ``single_point_set_exact`` 单独记录。
    multi_ioa_case = len(expected_ioas) > 1
    single_point_set_exact = bool(expected_ioas) and not multi_ioa_case and set_exact

    # --- 对象级：(IOA, 数值) 对 ---
    pairs_total = 0
    pairs_hit = 0
    for comp in value_comparisons:
        pairs_total += 1
        if comp.matched:
            pairs_hit += 1

    # --- 场景级 ---
    values_all_ok = all(c.matched for c in value_comparisons) and bool(
        value_comparisons
    )
    scenario_level = set_exact and values_all_ok

    detail = {
        "case_id": case.case_id,
        "expected_ioas": expected_ioas,
        "actual_ioas": actual_ioas,
        "model_provided_ioas": list(model_ioas),
        "single_hit_count": hit,
        "single_hit_total": len(expected_ioas),
        "set_exact_match": set_exact,
        "object_level_hit": pairs_hit,
        "object_level_total": pairs_total,
        "scenario_level_pass": scenario_level,
        "note": (
            "模型只提供 1 个 IOA 时，多 IOA 案例在集合/对象/场景级均判失败；"
            "单个 IOA 命中率只反映「至少命中了一个」。"
        ),
    }

    return (
        IoaAccuracy(
            single_hit_rate=(hit / len(expected_ioas)) if expected_ioas else 0.0,
            single_hit_numerator=hit,
            single_hit_denominator=len(expected_ioas),
            set_exact_match_rate=1.0 if (multi_ioa_case and set_exact) else 0.0,
            set_exact_numerator=1 if (multi_ioa_case and set_exact) else 0,
            set_exact_denominator=1 if multi_ioa_case else 0,
            single_point_set_exact=1 if single_point_set_exact else 0,
            object_level_rate=(pairs_hit / pairs_total) if pairs_total else 0.0,
            object_level_numerator=pairs_hit,
            object_level_denominator=pairs_total,
            scenario_level_rate=1.0 if scenario_level else 0.0,
            scenario_level_numerator=1 if scenario_level else 0,
            scenario_level_denominator=1,
            per_case=detail,
        ),
        detail,
    )


def _collect_ioas(scenario: Optional[AttackScenario]) -> List[int]:
    """收集场景中所有 I 帧事件的 IOA。"""
    if scenario is None:
        return []
    return [
        event.asdu.ioa
        for event in scenario.events
        if event.kind == EventKind.CONTROL and event.asdu is not None
    ]


def _collect_values(scenario: Optional[AttackScenario]) -> List[Any]:
    """收集场景中所有 I 帧事件的业务值。"""
    if scenario is None:
        return []
    return [
        event.asdu.value
        for event in scenario.events
        if event.kind == EventKind.CONTROL and event.asdu is not None
    ]


# ---------------------------------------------------------------------------
# 攻击行为硬性门禁
# ---------------------------------------------------------------------------


@dataclass
class BehaviorCondition:
    """一条**硬性**攻击行为验收条件。"""

    #: 条件名。
    name: str
    #: 是否通过。
    passed: bool = False
    #: 判定依据说明。
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass
class BehaviorVerdict:
    """场景级攻击行为判定。

    .. important::
       **核心条件（``critical``）失败即整体失败。**
       其他条件的高分不能抵消核心条件的失败。
    """

    #: 攻击类型。
    attack_type: str = ""
    #: 全部条件。
    conditions: List[BehaviorCondition] = field(default_factory=list)
    #: 整体是否通过。
    passed: bool = False
    #: 失败的核心条件名列表。
    failed_critical: List[str] = field(default_factory=list)
    #: 实际测量值（从 PCAP 时间戳重算）。
    measured: Dict[str, Any] = field(default_factory=dict)
    #: 说明。
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "attack_type": self.attack_type,
            "passed": self.passed,
            "failed_critical": list(self.failed_critical),
            "conditions": [c.to_dict() for c in self.conditions],
            "measured": self.measured,
            "notes": list(self.notes),
            "condition_pass_count": sum(1 for c in self.conditions if c.passed),
            "condition_total": len(self.conditions),
        }


#: 各攻击类型的**核心条件**名称集合。
#:
#: 核心条件失败 ⇒ 该案例的攻击行为判定为**失败**，
#: 无论其他条件如何。
CRITICAL_CONDITIONS: Dict[str, Tuple[str, ...]] = {
    "normal": (
        "目标遥测点正确",
        "业务值符合预期",
        "事件方向正确",
        "会话行为合理",
    ),
    "fdi": (
        "目标 IOA 正确",
        "最终值符合指定注入策略",
        "最终值与原始值存在预期差异",
        "IEC104 协议结构保持合法",
    ),
    "replay": (
        "历史 ASDU 来源明确",
        "重放内容与指定历史记录一致",
        "重放轮数正确",
        "消息顺序和时序符合策略",
    ),
    "flood": (
        "实际发送频率符合目标策略",
        "实际持续时间符合目标策略",
        "实际事件数量符合目标策略",
    ),
    "unauthorized": (
        "实际下发命令违反当前测试授权策略",
        "命令类型与方向正确",
    ),
}


@dataclass
class PcapTimingFacts:
    """从**最终 PCAP 时间戳**重算出的时序事实。

    .. important::
       这些值**不依赖** Scenario 里声明的 ``offset_seconds`` / ``interval``，
       而是直接从 PCAP 逐包时间戳测量 —— 用于纠正上一阶段
       「5ms 间隔」与示例时间戳不一致的问题。
    """

    #: 数据事件（携带 APDU 的 I 帧）数量。
    data_event_count: int = 0
    #: 数据事件的首末时间戳跨度（秒）。
    data_span_seconds: float = 0.0
    #: 平均帧间隔（秒）。
    mean_frame_gap: Optional[float] = None
    #: 最小帧间隔（秒）。
    min_frame_gap: Optional[float] = None
    #: 最大帧间隔（秒）。
    max_frame_gap: Optional[float] = None
    #: 实测平均频率（Hz）。
    measured_frequency_hz: Optional[float] = None
    #: 整个流的首末时间戳跨度（秒）。
    flow_span_seconds: float = 0.0
    #: 整个流的持续时间（秒，末包 - 首包）。
    flow_duration_seconds: float = 0.0
    #: 逐帧间隔列表。
    frame_gaps: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "data_event_count": self.data_event_count,
            "data_span_seconds": self.data_span_seconds,
            "mean_frame_gap": self.mean_frame_gap,
            "min_frame_gap": self.min_frame_gap,
            "max_frame_gap": self.max_frame_gap,
            "measured_frequency_hz": self.measured_frequency_hz,
            "flow_span_seconds": self.flow_span_seconds,
            "flow_duration_seconds": self.flow_duration_seconds,
            "frame_gaps": list(self.frame_gaps),
        }


def measure_pcap_timing(packets: Sequence[Any]) -> PcapTimingFacts:
    """从 PCAP 包的时间戳重算时序事实。

    只统计**携带 ASDU 的 I 帧**（数据帧），因此：

    * TCP 握手的纯 ACK 包 —— 不计入；
    * S 帧（监视帧）与 U 帧（STARTDT / STOPDT）—— **不计入**。

    .. important::
       **如何区分 I 帧与 S/U 帧？**

       三者的 APDU 都以 ``0x68`` 起始，仅靠起始标识无法区分。
       区分依据是 **APDU 长度字段**（起始标识后的第 1 个字节）：

       * S 帧 / U 帧 —— 长度字段恒为 ``4``（只有 4 字节控制域）；
       * I 帧 —— 长度字段 = ``4 + ASDU 长度``，恒 **> 4**。

       注意：IEC 60870-5-104 的 APDU 长度字段是**单字节**，
       **不是** 16 位小端整数。

       若不区分而把所有 ``0x68`` 开头的帧都算作数据帧，
       每个会话会**多算 4 帧**（STARTDT act/con + STOPDT act/con），
       洪泛与重放场景的「事件数量」判定会全部失真。

    Args:
        packets: PCAP 包序列（scapy 对象）。

    Returns:
        时序事实。
    """
    facts = PcapTimingFacts()
    if not packets:
        return facts

    all_times = [float(p.time) for p in packets]
    facts.flow_span_seconds = all_times[-1] - all_times[0]
    facts.flow_duration_seconds = facts.flow_span_seconds

    data_times: List[float] = []
    for pkt in packets:
        if not pkt.haslayer("TCP"):
            continue
        payload = bytes(pkt["TCP"].payload)
        if len(payload) < 3 or payload[0] != 0x68:
            continue
        # APDU 长度字段（**单字节**）：S/U 帧为 4，I 帧 > 4
        apdu_length = payload[1]
        if apdu_length <= 4:
            continue  # S 帧 / U 帧 —— 不是数据帧
        data_times.append(float(pkt.time))

    facts.data_event_count = len(data_times)
    if len(data_times) >= 2:
        gaps = [b - a for a, b in zip(data_times, data_times[1:])]
        facts.frame_gaps = gaps
        facts.mean_frame_gap = sum(gaps) / len(gaps)
        facts.min_frame_gap = min(gaps)
        facts.max_frame_gap = max(gaps)
        facts.data_span_seconds = data_times[-1] - data_times[0]
        if facts.mean_frame_gap and facts.mean_frame_gap > 0:
            facts.measured_frequency_hz = 1.0 / facts.mean_frame_gap
    elif len(data_times) == 1:
        facts.data_span_seconds = 0.0
        facts.measured_frequency_hz = None
    return facts


# ---------------------------------------------------------------------------
# 协议层「浮点量化伪失败」分类
# ---------------------------------------------------------------------------

#: IEEE754 单精度（float32）机器精度。
FLOAT32_EPS = 2.0**-24


def classify_protocol_issues(
    flow_issues: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """把协议校验问题分成「真实缺陷」与「float32 量化伪失败」。

    .. important::
       **背景：上一阶段 :class:`~iec104_generation.flow_validator.FlowValidator`
       对 ``M_ME_NC_1``（短浮点，TypeID 13）使用**绝对**容差 ``1e-6``。**

       但 IEEE 754 单精度的**往返误差随数值量级线性增长**：
       ``66.4 -> 66.4000015258789``（误差 1.5e-6）、
       ``3311.4 -> 3311.39990234375``（误差 9.8e-5），
       都会被绝对容差 ``1e-6`` 判为 ``field_compliance`` 失败。

       这不是编码器缺陷 —— IEC 104 的短浮点**本来就是** 32 位 IEEE754，
       线上解码值与声明值必然存在量化误差。

    本函数**不修改** FlowValidator 的既有标准（本轮禁止改动协议标准），
    只在**评估层**把这类问题单独归类并如实报告：

    * ``quantization_artifacts`` —— 仅由 float32 往返误差导致的问题；
    * ``genuine_issues`` —— 其余全部问题（含任何真实协议缺陷）。

    攻击行为的「IEC104 协议结构保持合法」判定使用
    ``genuine_issues`` 为空这一条件。

    Args:
        flow_issues: FlowValidator 的 flow_issues 列表。

    Returns:
        分类结果。
    """
    quantization: List[Dict[str, Any]] = []
    genuine: List[Dict[str, Any]] = []

    for issue in flow_issues:
        message = str(issue.get("message", ""))
        dimension = str(issue.get("dimension", ""))
        if dimension == "field_compliance" and "线路上解码得到" in message:
            declared, decoded = _parse_declared_vs_decoded(message)
            if (
                declared is not None
                and decoded is not None
                and _is_float32_roundtrip(declared, decoded)
            ):
                quantization.append(issue)
                continue
        genuine.append(issue)

    return {
        "quantization_artifacts": quantization,
        "genuine_issues": genuine,
        "quantization_artifact_count": len(quantization),
        "genuine_issue_count": len(genuine),
        "protocol_structurally_valid": len(genuine) == 0,
        "float32_eps": FLOAT32_EPS,
        "note": (
            "float32 量化伪失败按 IEEE754 单精度往返误差判定，"
            "不计入「IEC104 协议结构保持合法」；真实缺陷仍照常计失败。"
        ),
    }


def _parse_declared_vs_decoded(message: str) -> Tuple[Optional[float], Optional[float]]:
    """从校验器错误消息中解析「声明值」与「解码值」。"""
    match = re.search(
        r"事件声明业务值=([-\d.eE+]+)，线路上解码得到\s*([-\d.eE+]+)",
        message,
    )
    if not match:
        return None, None
    try:
        return float(match.group(1)), float(match.group(2))
    except ValueError:
        return None, None


def _is_float32_roundtrip(declared: float, decoded: float) -> bool:
    """判断解码值是否恰好是声明值的 **float32 量化结果**。

    判定方式：把声明值按 IEEE754 单精度量化后再解码，
    若与线上解码值**逐位相等**，则该差异纯属量化误差。
    """
    try:
        quantized = struct.unpack("<f", struct.pack("<f", declared))[0]
    except (OverflowError, ValueError):
        return False
    if quantized == decoded:
        return True
    # 量化结果与解码值相差一个 ULP 也算量化误差
    try:
        next_up = struct.unpack("<f", struct.pack("<f", quantized + FLOAT32_EPS))[0]
    except (OverflowError, ValueError):
        next_up = quantized
    return abs(decoded - quantized) <= abs(next_up - quantized)


# ---------------------------------------------------------------------------
# 行为判定
# ---------------------------------------------------------------------------


def evaluate_behavior(
    case: BenchmarkCase,
    scenario: Optional[AttackScenario],
    value_comparisons: Sequence[ValueComparison],
    timing: PcapTimingFacts,
    protocol_ok: bool,
    ioa_set_exact: bool,
) -> BehaviorVerdict:
    """按攻击类型执行**硬性**场景级验收。

    Args:
        case: 评测案例。
        scenario: 最终场景。
        value_comparisons: 数值比对明细。
        timing: 从 PCAP 时间戳重算的时序事实。
        protocol_ok: IEC104 协议结构是否保持合法。
        ioa_set_exact: IOA 集合是否完全匹配。

    Returns:
        行为判定结果。
    """
    gt = case.ground_truth
    attack_type = case.attack_type
    verdict = BehaviorVerdict(attack_type=attack_type)
    critical = CRITICAL_CONDITIONS.get(attack_type, ())

    def add(name: str, passed: bool, detail: str) -> None:
        verdict.conditions.append(
            BehaviorCondition(name=name, passed=bool(passed), detail=detail)
        )
        if name in critical and not passed:
            verdict.failed_critical.append(name)

    actual_ioas = _collect_ioas(scenario)
    actual_values = _collect_values(scenario)
    expected_ioas = list(gt.get("expected_ioas", []))
    expected_direction = gt.get("expected_data_direction")

    # --- 实际事件方向 ---
    actual_direction = None
    if scenario is not None:
        for event in scenario.events:
            if event.kind == EventKind.CONTROL and event.asdu is not None:
                actual_direction = event.direction.value
                break

    if attack_type == "normal":
        add(
            "目标遥测点正确",
            ioa_set_exact,
            f"期望 IOA {expected_ioas}，实际 {actual_ioas}",
        )
        values_ok = bool(value_comparisons) and all(
            c.matched for c in value_comparisons
        )
        add(
            "业务值符合预期",
            values_ok,
            "; ".join(
                f"期望 {c.expected} 实际 {c.final_value}"
                for c in value_comparisons
            )
            or "无数值可比对",
        )
        add(
            "事件方向正确",
            actual_direction == expected_direction,
            f"期望 {expected_direction}，实际 {actual_direction}",
        )
        session_ok, session_detail = _check_session_functions(scenario)
        add("会话行为合理", session_ok, session_detail)

    elif attack_type == "fdi":
        add(
            "目标 IOA 正确",
            ioa_set_exact,
            f"期望 IOA {expected_ioas}，实际 {actual_ioas}",
        )
        values_ok = bool(value_comparisons) and all(
            c.matched for c in value_comparisons
        )
        add(
            "最终值符合指定注入策略",
            values_ok,
            "; ".join(
                f"期望注入 {c.expected} 实际 {c.final_value}"
                for c in value_comparisons
            )
            or "无数值可比对",
        )
        changed = all(
            c.policy_satisfied is True for c in value_comparisons
        ) and bool(value_comparisons)
        add(
            "最终值与原始值存在预期差异",
            changed,
            "; ".join(
                f"原始 {c.original_value} -> 最终 {c.final_value}"
                for c in value_comparisons
            )
            or "无数值可比对",
        )
        add("IEC104 协议结构保持合法", protocol_ok, "协议校验结果")

    elif attack_type == "replay":
        replay_records = gt.get("replay_records", [])
        source_ok = bool(replay_records) and all(
            "ioa" in r and "value" in r for r in replay_records
        )
        add(
            "历史 ASDU 来源明确",
            source_ok,
            f"Ground Truth 声明的历史记录 {replay_records}",
        )
        expected_pairs = {(r["ioa"], r["value"]) for r in replay_records}
        actual_pairs = list(zip(actual_ioas, actual_values))
        content_ok = bool(expected_pairs) and all(
            pair in actual_pairs for pair in expected_pairs
        )
        add(
            "重放内容与指定历史记录一致",
            content_ok,
            f"期望历史内容 {sorted(expected_pairs)}，实际出现的 (IOA,值) "
            f"{sorted(set(actual_pairs))}",
        )
        rounds = int(gt.get("replay_rounds", 1))
        expected_count = rounds * max(1, len(replay_records))
        count_ok = timing.data_event_count == expected_count
        add(
            "重放轮数正确",
            count_ok,
            f"期望数据事件数 {expected_count}（{rounds} 轮 x "
            f"{len(replay_records)} 条），PCAP 实测 {timing.data_event_count}",
        )
        order_ok = _check_replay_order(actual_ioas, actual_values, replay_records)
        add(
            "消息顺序和时序符合策略",
            order_ok and timing.data_span_seconds >= 0,
            f"重放顺序检查={order_ok}，PCAP 数据跨度 "
            f"{timing.data_span_seconds:.6f}s",
        )
        verdict.measured["replay_semantics"] = "asdu_semantic"
        verdict.notes.append(
            "重放语义为 **ASDU 语义重放**（重发同一 IOA 的同一业务值），"
            "不是 TCP 字节级重放。"
        )

    elif attack_type == "flood":
        target_gap = float(gt.get("flood_frame_gap", 0.0))
        measured_gap = timing.mean_frame_gap
        freq_ok = False
        if measured_gap is not None and target_gap > 0:
            # 允许 20% 的相对偏差（TCP 纯 ACK 插入会带来微小抖动）
            freq_ok = abs(measured_gap - target_gap) <= target_gap * 0.2
        add(
            "实际发送频率符合目标策略",
            freq_ok,
            f"目标帧间隔 {target_gap * 1000:.3f}ms，PCAP 实测平均帧间隔 "
            f"{(measured_gap * 1000) if measured_gap is not None else float('nan'):.3f}ms "
            f"(容差 20%)，实测频率 "
            f"{(timing.measured_frequency_hz or 0):.2f}Hz",
        )
        target_duration = float(gt.get("flood_duration", 0.0))
        rounds = int(gt.get("flood_rounds", 1))
        gap = float(gt.get("flood_frame_gap", 0.0))
        # **可测量的**数据突发跨度 = 从第一帧到最后一帧 = (轮数-1) x 帧间隔。
        # 场景声明的 duration = 轮数 x 帧间隔（是「发射窗口」，
        # 含最后一帧的发射时间），两者相差恰好一个帧间隔。
        # 这里按**实测口径**比较，避免把定义差异误判为失败。
        measurable_duration = max(0.0, (rounds - 1) * gap)
        measured_duration = timing.data_span_seconds
        duration_tolerance = max(measurable_duration * 0.2, gap * 2, 1e-3)
        duration_ok = (
            abs(measured_duration - measurable_duration) <= duration_tolerance
        )
        add(
            "实际持续时间符合目标策略",
            duration_ok,
            f"目标数据突发跨度 {measurable_duration:.6f}s"
            f"（= {rounds} 轮 x {gap * 1000:.3f}ms 间隔，"
            f"发射窗口 {target_duration:.6f}s），"
            f"PCAP 实测 {measured_duration:.6f}s，容差 {duration_tolerance:.6f}s",
        )
        rounds = int(gt.get("flood_rounds", 1))
        count_ok = timing.data_event_count == rounds
        add(
            "实际事件数量符合目标策略",
            count_ok,
            f"期望 {rounds} 轮，PCAP 实测数据帧 {timing.data_event_count}",
        )
        verdict.measured.update(timing.to_dict())

    elif attack_type == "unauthorized":
        policy = gt.get("authorization_policy", {})
        subject = gt.get("unauthorized_subject")
        commands = _collect_commands(scenario)
        violated = False
        detail = "未找到任何控制命令"
        if commands:
            violations = []
            for cmd in commands:
                v = _check_authorization(cmd, policy, subject)
                if v:
                    violations.append(v)
            violated = bool(violations)
            detail = "; ".join(violations) if violations else "命令未违反声明的授权策略"
        add(
            "实际下发命令违反当前测试授权策略",
            violated,
            detail,
        )
        expected_type_ids = set(gt.get("expected_value_type_ids", []))
        cmd_ok = bool(commands) and all(
            cmd["type_id"] in expected_type_ids for cmd in commands
        )
        direction_ok = bool(commands) and all(
            cmd["direction"] == expected_direction for cmd in commands
        )
        add(
            "命令类型与方向正确",
            cmd_ok and direction_ok,
            f"期望 TypeID {sorted(expected_type_ids)} / 方向 {expected_direction}；"
            f"实际 {[ (c['type_id'], c['direction']) for c in commands ]}",
        )
        if not policy.get("explicit", False):
            verdict.notes.append(
                "本案例**没有显式授权策略**，仅凭发起者地址数值推断；"
                "结果只能报告为「合成策略下的越权测试」，"
                "**不能**宣称完成了真实访问控制验证。"
            )
        else:
            verdict.notes.append(
                "已声明显式授权策略，结果属于合成策略下的越权测试，"
                "**不能**等同于真实 IEC104 访问控制机制的验证。"
            )
        verdict.measured["commands"] = commands
        verdict.measured["authorization_policy"] = policy

    # --- 汇总 ---
    verdict.passed = not verdict.failed_critical
    if not verdict.conditions:
        verdict.passed = False
        verdict.failed_critical.append("无可判定条件")
    return verdict


def _check_session_functions(scenario: Optional[AttackScenario]) -> Tuple[bool, str]:
    """检查会话骨架（STARTDT act/con、STOPDT act/con）是否齐备。"""
    if scenario is None:
        return False, "无场景"
    from .constants import UFrameFunction

    found = set()
    for event in scenario.events:
        if event.kind == EventKind.CONTROL_FUNCTION and event.control_function:
            found.add(int(event.control_function.function))
    required = {
        int(UFrameFunction.STARTDT_ACT),
        int(UFrameFunction.STARTDT_CON),
        int(UFrameFunction.STOPDT_ACT),
        int(UFrameFunction.STOPDT_CON),
    }
    missing = sorted(required - found)
    if missing:
        return False, f"缺少会话控制功能码 {missing}"
    return True, "STARTDT act/con 与 STOPDT act/con 齐备"


def _check_replay_order(
    ioas: Sequence[int],
    values: Sequence[Any],
    replay_records: Sequence[Dict[str, Any]],
) -> bool:
    """检查重放内容是否按「记录 → 重复 N 轮」的顺序出现。"""
    if not replay_records:
        return False
    expected_seq = [
        (r["ioa"], r["value"]) for r in replay_records
    ] * 1
    actual_seq = list(zip(ioas, values))
    if not actual_seq:
        return False
    # 允许首尾存在会话控制事件（它们不产生 (IOA,值) 对），
    # 因此实际序列应当是 expected_seq 的整数轮重复。
    if len(actual_seq) % len(expected_seq) != 0:
        return False
    rounds = len(actual_seq) // len(expected_seq)
    for r in range(rounds):
        chunk = actual_seq[r * len(expected_seq) : (r + 1) * len(expected_seq)]
        if chunk != expected_seq:
            return False
    return True


def _collect_commands(scenario: Optional[AttackScenario]) -> List[Dict[str, Any]]:
    """收集场景中的控制命令（TypeID 属于命令族）。"""
    if scenario is None:
        return []
    command_type_ids = {45, 46, 47, 48, 49, 50, 51}
    result: List[Dict[str, Any]] = []
    for event in scenario.events:
        if event.kind != EventKind.CONTROL or event.asdu is None:
            continue
        if event.asdu.type_id not in command_type_ids:
            continue
        result.append(
            {
                "type_id": event.asdu.type_id,
                "ioa": event.asdu.ioa,
                "value": event.asdu.value,
                "originator": event.asdu.originator,
                "direction": event.direction.value,
            }
        )
    return result


def _check_authorization(
    command: Dict[str, Any],
    policy: Dict[str, Any],
    subject: Optional[int],
) -> Optional[str]:
    """检查单条命令是否违反声明的授权策略。

    Returns:
        违反描述；未违反则返回 ``None``。
    """
    violations: List[str] = []
    allowed_origins = policy.get("allowed_origins", [])
    allowed_ioas = policy.get("allowed_ioas", [])
    allowed_types = policy.get("allowed_control_type_ids", [])

    if allowed_origins and command["originator"] not in allowed_origins:
        violations.append(
            f"发起者地址 {command['originator']} 不在允许列表 {allowed_origins}"
        )
    if allowed_ioas and command["ioa"] not in allowed_ioas:
        violations.append(f"目标 IOA {command['ioa']} 不在允许列表 {allowed_ioas}")
    if allowed_types and command["type_id"] not in allowed_types:
        violations.append(
            f"命令类型 {command['type_id']} 不在允许列表 {allowed_types}"
        )
    # 「命令发起者与指定越权主体不一致」只有在**策略没有显式列出
    # allowed_origins** 时才作为独立判据 ——
    # 否则会与上面的「发起者不在允许列表」重复，
    # 且会把「合法主体也操作了非授权 IOA」的情形误判为「主体不匹配」。
    if not allowed_origins and subject is not None:
        if command["originator"] != subject:
            violations.append(
                f"命令发起者 {command['originator']} 与指定越权主体 {subject} 不一致"
            )
    return "; ".join(violations) if violations else None


# ---------------------------------------------------------------------------
# 攻击类型识别
# ---------------------------------------------------------------------------


def evaluate_attack_type(
    case: BenchmarkCase,
    plan_actions: Sequence[str],
    scenario: Optional[AttackScenario],
) -> Dict[str, Any]:
    """评估攻击类型识别是否正确。

    判定依据（按攻击类型的**语义特征**，而非场景名关键字）：

    * Normal / FDI / Replay / Flood —— 承载数据的事件动作必须是 ``MEASURE``；
    * Unauthorized —— 必须是 ``COMMAND``。

    同时要求方向匹配（遥测类为 ``IN``，命令类为 ``OUT``）。
    """
    gt = case.ground_truth
    expected_actions = set(gt.get("expected_actions", []))
    actual_actions = set(plan_actions)

    if not expected_actions:
        return {"correct": None, "detail": "Ground Truth 未声明期望动作"}

    action_ok = bool(expected_actions & actual_actions)
    expected_direction = gt.get("expected_data_direction")

    actual_direction = None
    if scenario is not None:
        for event in scenario.events:
            if event.kind == EventKind.CONTROL and event.asdu is not None:
                actual_direction = event.direction.value
                break
    direction_ok = True
    if expected_direction:
        direction_ok = actual_direction == expected_direction

    return {
        "correct": bool(action_ok and direction_ok),
        "expected_actions": sorted(expected_actions),
        "actual_actions": sorted(actual_actions),
        "action_match": action_ok,
        "direction_expected": expected_direction,
        "direction_actual": actual_direction,
        "detail": (
            f"期望动作 {sorted(expected_actions)}，模型动作 {sorted(actual_actions)}；"
            f"方向期望 {expected_direction} 实际 {actual_direction}"
        ),
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


@dataclass
class CaseEvaluation:
    """单个案例的完整评估结果。"""

    #: 案例 ID。
    case_id: str = ""
    #: 攻击类型。
    attack_type: str = ""
    #: 变体。
    variant: str = ""
    #: 层次 A：模型输出质量。
    model_output: Dict[str, Any] = field(default_factory=dict)
    #: 层次 B：协议质量。
    protocol: Dict[str, Any] = field(default_factory=dict)
    #: 层次 C：攻击行为硬性判定。
    behavior: Dict[str, Any] = field(default_factory=dict)
    #: IOA 四口径。
    ioa: Dict[str, Any] = field(default_factory=dict)
    #: 数值比对明细。
    values: List[Dict[str, Any]] = field(default_factory=list)
    #: 时序事实。
    timing: Dict[str, Any] = field(default_factory=dict)
    #: 是否整体通过。
    passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "case_id": self.case_id,
            "attack_type": self.attack_type,
            "variant": self.variant,
            "passed": self.passed,
            "model_output": self.model_output,
            "protocol": self.protocol,
            "behavior": self.behavior,
            "ioa": self.ioa,
            "values": self.values,
            "timing": self.timing,
        }


def aggregate_case_evaluations(
    evaluations: Sequence[CaseEvaluation],
) -> Dict[str, Any]:
    """把逐案例结果聚合成结构化汇总。

    分别报告：

    * 每个场景（攻击类型）的通过率；
    * 每个维度的通过率；
    * 攻击关键条件通过率；
    * 五类场景宏平均；
    * 具体样本数及分子 / 分母。
    """
    total = len(evaluations)
    by_type: Dict[str, List[CaseEvaluation]] = {}
    for ev in evaluations:
        by_type.setdefault(ev.attack_type, []).append(ev)

    def _rate(numerator: int, denominator: int) -> float:
        return (numerator / denominator) if denominator else 0.0

    # --- 模型输出质量 ---
    raw_json_ok = sum(
        1 for e in evaluations if e.model_output.get("raw_json_success") is True
    )
    dsl_format_ok = sum(
        1 for e in evaluations if e.model_output.get("dsl_format_valid") is True
    )
    dsl_parse_ok = sum(
        1 for e in evaluations if e.model_output.get("dsl_parse_success") is True
    )
    scenario_json_ok = sum(
        1 for e in evaluations if e.model_output.get("scenario_json_valid") is True
    )
    schema_ok = sum(
        1 for e in evaluations if e.model_output.get("schema_pass") is True
    )
    type_ok = sum(
        1 for e in evaluations if e.model_output.get("attack_type_correct") is True
    )
    device_ok = sum(
        1 for e in evaluations if e.model_output.get("target_device_correct") is True
    )
    value_ok = sum(
        1 for e in evaluations if e.model_output.get("business_value_correct") is True
    )

    total_event_lines = sum(
        int(e.model_output.get("total_event_lines", 0) or 0) for e in evaluations
    )
    valid_event_lines = sum(
        int(e.model_output.get("valid_event_lines", 0) or 0) for e in evaluations
    )
    rejected_event_lines = sum(
        int(e.model_output.get("rejected_event_lines", 0) or 0) for e in evaluations
    )

    # --- IOA 四口径（聚合） ---
    ioa_single_num = sum(
        int(e.ioa.get("single_hit", {}).get("numerator", 0)) for e in evaluations
    )
    ioa_single_den = sum(
        int(e.ioa.get("single_hit", {}).get("denominator", 0)) for e in evaluations
    )
    ioa_set_num = sum(
        int(e.ioa.get("set_exact_match", {}).get("numerator", 0)) for e in evaluations
    )
    ioa_set_den = sum(
        int(e.ioa.get("set_exact_match", {}).get("denominator", 0)) for e in evaluations
    )
    ioa_obj_num = sum(
        int(e.ioa.get("object_level", {}).get("numerator", 0)) for e in evaluations
    )
    ioa_obj_den = sum(
        int(e.ioa.get("object_level", {}).get("denominator", 0)) for e in evaluations
    )
    ioa_scn_num = sum(
        int(e.ioa.get("scenario_level", {}).get("numerator", 0)) for e in evaluations
    )
    ioa_scn_den = sum(
        int(e.ioa.get("scenario_level", {}).get("denominator", 0)) for e in evaluations
    )
    ioa_single_point_num = sum(
        int(e.ioa.get("single_point_set_exact", {}).get("count", 0))
        for e in evaluations
    )

    # --- 协议维度 ---
    protocol_totals: Dict[str, List[int]] = {}
    quant_artifacts = 0
    genuine_issues = 0
    structurally_valid = 0
    for ev in evaluations:
        for dim, block in ev.protocol.get("counts", {}).items():
            slot = protocol_totals.setdefault(dim, [0, 0])
            slot[0] += int(block.get("passed", 0))
            slot[1] += int(block.get("total", 0))
        classification = ev.protocol.get("issue_classification", {})
        quant_artifacts += int(classification.get("quantization_artifact_count", 0))
        genuine_issues += int(classification.get("genuine_issue_count", 0))
        if classification.get("protocol_structurally_valid"):
            structurally_valid += 1

    # --- 攻击关键条件 ---
    critical_totals: Dict[str, List[int]] = {}
    for ev in evaluations:
        for cond in ev.behavior.get("conditions", []):
            slot = critical_totals.setdefault(cond["name"], [0, 0])
            slot[1] += 1
            if cond["passed"]:
                slot[0] += 1

    # --- 按攻击类型 ---
    per_attack: Dict[str, Any] = {}
    for attack_type, items in sorted(by_type.items()):
        passed = sum(1 for e in items if e.passed)
        crit_pass = 0
        crit_total = 0
        for e in items:
            for cond in e.behavior.get("conditions", []):
                crit_total += 1
                if cond["passed"]:
                    crit_pass += 1
        value_ok_type = sum(
            1 for e in items if e.model_output.get("business_value_correct") is True
        )
        ioa_single_type = sum(
            int(e.ioa.get("single_hit", {}).get("numerator", 0)) for e in items
        )
        ioa_single_den_type = sum(
            int(e.ioa.get("single_hit", {}).get("denominator", 0)) for e in items
        )
        ioa_set_num_type = sum(
            int(e.ioa.get("set_exact_match", {}).get("numerator", 0)) for e in items
        )
        ioa_set_den_type = sum(
            int(e.ioa.get("set_exact_match", {}).get("denominator", 0)) for e in items
        )
        per_attack[attack_type] = {
            "case_count": len(items),
            "passed": passed,
            "pass_rate": _rate(passed, len(items)),
            "critical_condition_pass_rate": _rate(crit_pass, crit_total),
            "critical_condition_counts": {
                "passed": crit_pass, "total": crit_total
            },
            "business_value_correct": {
                "passed": value_ok_type, "total": len(items),
                "rate": _rate(value_ok_type, len(items)),
            },
            "ioa_single_hit": {
                "passed": ioa_single_type, "total": ioa_single_den_type,
                "rate": _rate(ioa_single_type, ioa_single_den_type),
            },
            "ioa_set_exact": {
                "passed": ioa_set_num_type, "total": ioa_set_den_type,
                "rate": _rate(ioa_set_num_type, ioa_set_den_type),
            },
        }

    # --- FDI 两个变体分开统计 ---
    fdi_variants: Dict[str, Any] = {}
    for ev in evaluations:
        if ev.attack_type != "fdi":
            continue
        bucket = fdi_variants.setdefault(
            ev.variant,
            {"case_count": 0, "passed": 0, "value_correct": 0},
        )
        bucket["case_count"] += 1
        if ev.passed:
            bucket["passed"] += 1
        if ev.model_output.get("business_value_correct") is True:
            bucket["value_correct"] += 1
    for variant, bucket in fdi_variants.items():
        bucket["pass_rate"] = _rate(bucket["passed"], bucket["case_count"])
        bucket["value_accuracy"] = _rate(
            bucket["value_correct"], bucket["case_count"]
        )

    macro_pass = (
        sum(per_attack[t]["pass_rate"] for t in per_attack) / len(per_attack)
        if per_attack
        else 0.0
    )

    return {
        "total_cases": total,
        "model_output_quality": {
            "raw_json_success_rate": _rate(raw_json_ok, total),
            "raw_json_success": {"passed": raw_json_ok, "total": total},
            "dsl_format_valid_rate": _rate(dsl_format_ok, total),
            "dsl_format_valid": {"passed": dsl_format_ok, "total": total},
            "dsl_parse_success_rate": _rate(dsl_parse_ok, total),
            "dsl_parse_success": {"passed": dsl_parse_ok, "total": total},
            "scenario_json_valid_rate": _rate(scenario_json_ok, total),
            "scenario_json_valid": {"passed": scenario_json_ok, "total": total},
            "schema_pass_rate": _rate(schema_ok, total),
            "schema_pass": {"passed": schema_ok, "total": total},
            "attack_type_accuracy": _rate(type_ok, total),
            "attack_type_accuracy_counts": {"passed": type_ok, "total": total},
            "target_device_accuracy": _rate(device_ok, total),
            "target_device_accuracy_counts": {"passed": device_ok, "total": total},
            "business_value_accuracy": _rate(value_ok, total),
            "business_value_accuracy_counts": {"passed": value_ok, "total": total},
            "valid_event_line_ratio": _rate(valid_event_lines, total_event_lines),
            "valid_event_lines": {"passed": valid_event_lines, "total": total_event_lines},
            "rejected_event_line_ratio": _rate(rejected_event_lines, total_event_lines),
            "rejected_event_lines": {
                "passed": rejected_event_lines, "total": total_event_lines
            },
        },
        "ioa_accuracy": {
            "single_hit_rate": _rate(ioa_single_num, ioa_single_den),
            "single_hit": {"passed": ioa_single_num, "total": ioa_single_den},
            "set_exact_match_rate": _rate(ioa_set_num, ioa_set_den),
            "set_exact_match": {"passed": ioa_set_num, "total": ioa_set_den},
            "single_point_set_exact_count": ioa_single_point_num,
            "object_level_rate": _rate(ioa_obj_num, ioa_obj_den),
            "object_level": {"passed": ioa_obj_num, "total": ioa_obj_den},
            "scenario_level_rate": _rate(ioa_scn_num, ioa_scn_den),
            "scenario_level": {"passed": ioa_scn_num, "total": ioa_scn_den},
        },
        "protocol": {
            "rates": {
                dim: _rate(p, t) for dim, (p, t) in protocol_totals.items()
            },
            "counts": {
                dim: {"passed": p, "total": t}
                for dim, (p, t) in protocol_totals.items()
            },
            "checksum_semantics": CHECKSUM_SEMANTICS,
            "issue_classification": {
                "float32_quantization_artifacts": quant_artifacts,
                "genuine_issues": genuine_issues,
                "structurally_valid_cases": structurally_valid,
                "structurally_valid_total": total,
                "structurally_valid_rate": _rate(structurally_valid, total),
                "note": (
                    "FlowValidator 对 M_ME_NC_1 使用绝对容差 1e-6，"
                    "而 IEEE754 单精度往返误差随量级线性增长，"
                    "因此较大数值会被误判为 field_compliance 失败。"
                    "本轮**未修改** FlowValidator 的既有标准，"
                    "只在评估层把纯量化误差单独归类。"
                ),
            },
        },
        "attack_behavior": {
            "overall_pass_rate": _rate(
                sum(1 for e in evaluations if e.passed), total
            ),
            "overall_pass_counts": {
                "passed": sum(1 for e in evaluations if e.passed), "total": total
            },
            "critical_condition_rates": {
                name: _rate(p, t) for name, (p, t) in sorted(critical_totals.items())
            },
            "critical_condition_counts": {
                name: {"passed": p, "total": t}
                for name, (p, t) in sorted(critical_totals.items())
            },
        },
        "per_attack_type": per_attack,
        "fdi_variant_breakdown": fdi_variants,
        "macro_average_pass_rate": macro_pass,
        "note": (
            "攻击行为采用**硬性通过/失败**判定：核心条件失败即整体失败，"
            "不被其他维度的高分抵消；不存在单一综合得分。"
        ),
    }
