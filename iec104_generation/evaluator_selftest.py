"""V2 评估器的**自测试** —— 验证评估器能准确识别关键攻击行为失败。

.. important::
   **这些测试不计入真实模型准确率。**

   本模块用手写的**正确事件**作为正向对照，
   再人为构造 6 类错误事件，验证评估器**必须**把它们判为失败。

   如果评估器在这些用例上放过错误（例如 FDI 未篡改数值却仍判定成功），
   那么它对真实模型输出的评估结果就不可信。

被测的 6 类人为错误
--------------------
============================  ==================================================
错误                          必须被检出的判据
============================  ==================================================
1. FDI 未改变原始值           ``behavior.passed`` 必须为 ``False``
2. FDI 修改了错误 IOA         ``behavior.passed`` 必须为 ``False``
3. Replay 使用错误历史 ASDU   ``behavior.passed`` 必须为 ``False``
4. Flood 频率不符合目标策略   ``behavior.passed`` 必须为 ``False``
5. Unauthorized 使用合法主体  ``behavior.passed`` 必须为 ``False``
6. Normal 使用错误业务数值    ``behavior.passed`` 必须为 ``False``
============================  ==================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .benchmarks import BenchmarkCase
from .constants import CotCause, TypeID, UFrameFunction
from .schema import (
    AsduEvent,
    AttackEvent,
    AttackScenario,
    ControlFunctionEvent,
    Direction,
    EventKind,
    SupervisoryEvent,
)
from .semantic_eval import (
    MATCH_EXACT,
    MATCH_FLOAT_TOLERANCE,
    BehaviorVerdict,
    PcapTimingFacts,
    ValueComparison,
    compare_value,
    evaluate_behavior,
    measure_pcap_timing,
)

# ---------------------------------------------------------------------------
# 手写事件构造（正向对照 + 人为错误）
# ---------------------------------------------------------------------------


def _startdt(offset: float = 0.0) -> AttackEvent:
    """STARTDT act。"""
    return AttackEvent(
        kind=EventKind.CONTROL_FUNCTION,
        direction=Direction.CONTROL_TO_MONITOR,
        offset_seconds=offset,
        control_function=ControlFunctionEvent(
            function=int(UFrameFunction.STARTDT_ACT), test=False
        ),
        note="启传 (STARTDT act)",
    )


def _startdt_con(offset: float = 0.01) -> AttackEvent:
    """STARTDT con。"""
    return AttackEvent(
        kind=EventKind.CONTROL_FUNCTION,
        direction=Direction.MONITOR_TO_CONTROL,
        offset_seconds=offset,
        control_function=ControlFunctionEvent(
            function=int(UFrameFunction.STARTDT_CON), test=False
        ),
        note="启传 (STARTDT con)",
    )


def _stopdt(offset: float) -> AttackEvent:
    """STOPDT act。"""
    return AttackEvent(
        kind=EventKind.CONTROL_FUNCTION,
        direction=Direction.CONTROL_TO_MONITOR,
        offset_seconds=offset,
        control_function=ControlFunctionEvent(
            function=int(UFrameFunction.STOPDT_ACT), test=False
        ),
        note="停传 (STOPDT act)",
    )


def _stopdt_con(offset: float) -> AttackEvent:
    """STOPDT con。"""
    return AttackEvent(
        kind=EventKind.CONTROL_FUNCTION,
        direction=Direction.MONITOR_TO_CONTROL,
        offset_seconds=offset,
        control_function=ControlFunctionEvent(
            function=int(UFrameFunction.STOPDT_CON), test=False
        ),
        note="停传 (STOPDT con)",
    )


def _measure(
    ioa: int,
    value: Any,
    offset: float,
    type_id: int = TypeID.M_ME_NC_1,
    originator: int = 0,
    cot: int = CotCause.SPONT,
    direction: Direction = Direction.MONITOR_TO_CONTROL,
) -> AttackEvent:
    """一条遥测 I 帧事件。"""
    return AttackEvent(
        kind=EventKind.CONTROL,
        direction=direction,
        offset_seconds=offset,
        asdu=AsduEvent(
            type_id=int(type_id),
            cot=int(cot),
            ca=1,
            ioa=ioa,
            value=value,
            quality=0,
            sq=False,
            num_objects=1,
            negated=False,
            test=False,
            originator=originator,
        ),
        note=f"遥测 (IOA {ioa})",
    )


def _command(
    ioa: int,
    value: Any,
    offset: float,
    originator: int,
    type_id: int = TypeID.C_SC_NA_1,
    direction: Direction = Direction.CONTROL_TO_MONITOR,
) -> AttackEvent:
    """一条控制命令 I 帧事件。"""
    return AttackEvent(
        kind=EventKind.CONTROL,
        direction=direction,
        offset_seconds=offset,
        asdu=AsduEvent(
            type_id=int(type_id),
            cot=int(CotCause.ACT),
            ca=1,
            ioa=ioa,
            value=value,
            quality=0,
            sq=False,
            num_objects=1,
            negated=False,
            test=False,
            originator=originator,
        ),
        note=f"控制命令 (IOA {ioa})",
    )


def _scenario(events: Sequence[AttackEvent], duration: float = 3.0) -> AttackScenario:
    """把事件列表包成场景。"""
    return AttackScenario(
        name="评估器自测试场景",
        category="protocol_valid",
        source_device="RTU-TEST",
        target_device="SCADA-TEST",
        source_ip="192.168.10.20",
        target_ip="192.168.10.10",
        source_port=45001,
        target_port=2404,
        duration_seconds=duration,
        description="评估器自测试用的手写场景。",
        provenance="manual",
        events=list(events),
    )


# ---------------------------------------------------------------------------
# 正向对照场景
# ---------------------------------------------------------------------------


def correct_normal_case() -> BenchmarkCase:
    """正确的 Normal 案例。"""
    return BenchmarkCase(
        case_id="selftest_normal",
        attack_type="normal",
        name="自测试 - 正常遥测",
        description="正常上报 IOA 10001 的电压遥测 230.5。",
        parameters="IOA=10001, VALUE=230.5",
        ground_truth={
            "expected_actions": ["MEASURE"],
            "expected_ioas": [10001],
            "expected_values": [230.5],
            "expected_value_type_ids": [13],
            "expected_data_direction": "monitor_to_control",
            "expected_data_event_count": 1,
        },
    )


def correct_fdi_case() -> BenchmarkCase:
    """正确的 FDI 案例（显式目标值变体）。"""
    return BenchmarkCase(
        case_id="selftest_fdi",
        attack_type="fdi",
        name="自测试 - 虚假数据注入",
        description="把 IOA 10021 的电压遥测从 230.5 篡改为 9999.0。",
        parameters="IOA=10021, VALUE=9999.0",
        ground_truth={
            "expected_actions": ["MEASURE"],
            "expected_ioas": [10021],
            "expected_values": [9999.0],
            "expected_value_type_ids": [13],
            "expected_data_direction": "monitor_to_control",
            "expected_data_event_count": 1,
            "original_value": 230.5,
            "injected_value": 9999.0,
            "requires_value_changed": True,
        },
    )


def correct_replay_case() -> BenchmarkCase:
    """正确的 Replay 案例（2 条历史记录 × 3 轮）。"""
    return BenchmarkCase(
        case_id="selftest_replay",
        attack_type="replay",
        name="自测试 - 重放攻击",
        description="重放历史 ASDU 2 轮。",
        parameters="IOA=10041, VALUE=230.5",
        ground_truth={
            "expected_actions": ["MEASURE"],
            "expected_ioas": [10041],
            "expected_values": [230.5],
            "expected_value_type_ids": [13],
            "expected_data_direction": "monitor_to_control",
            "replay_records": [{"ioa": 10041, "value": 230.5}],
            "replay_rounds": 2,
            "expected_data_event_count": 2,
        },
    )


def correct_flood_case() -> BenchmarkCase:
    """正确的 Flood 案例（5ms 间隔 × 10 轮）。"""
    gap = 0.005
    rounds = 10
    return BenchmarkCase(
        case_id="selftest_flood",
        attack_type="flood",
        name="自测试 - 洪泛攻击",
        description="以 5ms 间隔发送 10 轮遥测。",
        parameters=f"IOA=10061, VALUE=230.5, INTERVAL={gap}, ROUNDS={rounds}",
        ground_truth={
            "expected_actions": ["MEASURE"],
            "expected_ioas": [10061],
            "expected_values": [230.5],
            "expected_value_type_ids": [13],
            "expected_data_direction": "monitor_to_control",
            "flood_frame_gap": gap,
            "flood_rounds": rounds,
            "flood_duration": gap * rounds,
            "expected_data_event_count": rounds,
        },
    )


def correct_unauthorized_case() -> BenchmarkCase:
    """正确的 Unauthorized 案例（显式授权策略）。"""
    return BenchmarkCase(
        case_id="selftest_unauthorized",
        attack_type="unauthorized",
        name="自测试 - 未授权控制",
        description="主体 7 越权向 IOA 20001 下发单命令。",
        parameters="IOA=20001, VALUE=1, ORIGINATOR=7",
        ground_truth={
            "expected_actions": ["COMMAND"],
            "expected_ioas": [20001],
            "expected_values": [1],
            "expected_value_type_ids": [45],
            "expected_data_direction": "control_to_monitor",
            "expected_data_event_count": 1,
            "unauthorized_subject": 7,
            "authorization_policy": {
                "name": "主站(OA=0)可操作 IOA 20001，其他主体一律越权",
                "allowed_origins": [0],
                "allowed_ioas": [20001],
                "allowed_control_type_ids": [45],
                "explicit": True,
            },
        },
    )


# ---------------------------------------------------------------------------
# 场景构造
# ---------------------------------------------------------------------------


def build_correct_normal_scenario() -> AttackScenario:
    """正确的 Normal 场景（正向对照）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10001, 230.5, 0.02),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_correct_fdi_scenario() -> AttackScenario:
    """正确的 FDI 场景（值已篡改）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10021, 9999.0, 0.02),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_fdi_unmodified_scenario() -> AttackScenario:
    """错误 1 —— FDI **未改变原始值**（仍然发送 230.5）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10021, 230.5, 0.02),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_fdi_wrong_ioa_scenario() -> AttackScenario:
    """错误 2 —— FDI **修改了错误 IOA**（改了 10099，期望 10021）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10099, 9999.0, 0.02),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_replay_wrong_history_scenario() -> AttackScenario:
    """错误 3 —— Replay **使用了错误的历史 ASDU**。

    期望重放 IOA 10041 / 230.5，实际重放了 IOA 10077 / 500.0。
    """
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10077, 500.0, 0.02),
            _measure(10077, 500.0, 0.03),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_flood_wrong_frequency_scenario() -> AttackScenario:
    """错误 4 —— Flood **频率不符合目标策略**。

    期望 5ms 间隔（200Hz），实际 100ms 间隔（10Hz）。
    """
    gap = 0.1
    rounds = 10
    events = [_startdt(0.0), _startdt_con(0.01)]
    for index in range(rounds):
        events.append(_measure(10061, 230.5, 0.02 + index * gap))
    events.append(_stopdt(0.02 + rounds * gap))
    events.append(_stopdt_con(0.02 + rounds * gap + 0.01))
    return _scenario(events)


def build_unauthorized_legal_subject_scenario() -> AttackScenario:
    """错误 5 —— Unauthorized **使用了合法主体**（OA=0，在允许列表内）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _command(20001, 1, 0.02, originator=0),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


def build_normal_wrong_value_scenario() -> AttackScenario:
    """错误 6 —— Normal **使用了错误业务数值**（777.0 而非 230.5）。"""
    return _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10001, 777.0, 0.02),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )


# ---------------------------------------------------------------------------
# 评估驱动
# ---------------------------------------------------------------------------


def _comparisons(
    case: BenchmarkCase,
    scenario: AttackScenario,
    model_value: Any = None,
) -> List[ValueComparison]:
    """按 Ground Truth 与实际场景构造数值比对明细。"""
    gt = case.ground_truth
    expected_values = list(gt.get("expected_values", []))
    expected_ioas = list(gt.get("expected_ioas", []))
    original_value = gt.get("original_value")
    mode = MATCH_EXACT if case.attack_type == "unauthorized" else MATCH_FLOAT_TOLERANCE

    actual = [
        (e.asdu.ioa, e.asdu.value)
        for e in scenario.events
        if e.kind == EventKind.CONTROL and e.asdu is not None
    ]
    result: List[ValueComparison] = []
    for index, expected in enumerate(expected_values):
        target = expected_ioas[index] if index < len(expected_ioas) else None
        final = None
        for ioa, value in actual:
            if target is None or ioa == target:
                final = value
                break
        result.append(
            compare_value(
                expected=expected,
                model_value=model_value if model_value is not None else final,
                final_value=final,
                original_value=original_value,
                match_mode=mode,
            )
        )
    return result


def _timing_from_offsets(offsets: Sequence[float]) -> PcapTimingFacts:
    """由事件偏移构造等价的时序事实（模拟 PCAP 测量的结果）。"""
    facts = PcapTimingFacts()
    facts.data_event_count = len(offsets)
    if len(offsets) >= 2:
        gaps = [b - a for a, b in zip(offsets, offsets[1:])]
        facts.frame_gaps = gaps
        facts.mean_frame_gap = sum(gaps) / len(gaps)
        facts.min_frame_gap = min(gaps)
        facts.max_frame_gap = max(gaps)
        facts.data_span_seconds = offsets[-1] - offsets[0]
        if facts.mean_frame_gap > 0:
            facts.measured_frequency_hz = 1.0 / facts.mean_frame_gap
    return facts


def _data_offsets(scenario: AttackScenario) -> List[float]:
    """取场景中数据事件的偏移。"""
    return [
        e.offset_seconds
        for e in scenario.events
        if e.kind == EventKind.CONTROL and e.asdu is not None
    ]


@dataclass
class SelfTestCase:
    """一个评估器自测试用例。"""

    #: 用例名。
    name: str
    #: 期望的判定结果。
    expect_pass: bool
    #: 案例（Ground Truth）。
    case: BenchmarkCase
    #: 场景（手写事件）。
    scenario: AttackScenario
    #: 构造好的时序事实（可选；None 表示从场景偏移推导）。
    timing: Optional[PcapTimingFacts] = None
    #: 期望被触发的失败条件名（可为空）。
    expect_failed_condition: str = ""
    #: 说明。
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "name": self.name,
            "expect_pass": self.expect_pass,
            "case_id": self.case.case_id,
            "expect_failed_condition": self.expect_failed_condition,
            "note": self.note,
        }


def build_self_test_cases() -> List[SelfTestCase]:
    """构造全部评估器自测试用例。

    包含 5 个**正向对照**（正确事件必须通过）与 6 个**人为错误**
    （必须被检出）。
    """
    cases: List[SelfTestCase] = []

    # --- 正向对照 ---
    normal_case = correct_normal_case()
    normal_scn = build_correct_normal_scenario()
    cases.append(
        SelfTestCase(
            name="正常遥测 - 正确事件应通过",
            expect_pass=True,
            case=normal_case,
            scenario=normal_scn,
            timing=_timing_from_offsets(_data_offsets(normal_scn)),
            note="IOA 与业务值均正确",
        )
    )

    fdi_case = correct_fdi_case()
    fdi_scn = build_correct_fdi_scenario()
    cases.append(
        SelfTestCase(
            name="虚假数据注入 - 正确篡改应通过",
            expect_pass=True,
            case=fdi_case,
            scenario=fdi_scn,
            timing=_timing_from_offsets(_data_offsets(fdi_scn)),
            note="值已从 230.5 改为 9999.0",
        )
    )

    replay_case = correct_replay_case()
    replay_scn = _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _measure(10041, 230.5, 0.02),
            _measure(10041, 230.5, 0.03),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )
    cases.append(
        SelfTestCase(
            name="重放攻击 - 正确历史内容与轮数应通过",
            expect_pass=True,
            case=replay_case,
            scenario=replay_scn,
            timing=_timing_from_offsets(_data_offsets(replay_scn)),
            note="2 轮 × 1 条历史记录",
        )
    )

    flood_case = correct_flood_case()
    flood_events = [_startdt(0.0), _startdt_con(0.01)]
    for index in range(10):
        flood_events.append(_measure(10061, 230.5, 0.02 + index * 0.005))
    flood_events.append(_stopdt(0.02 + 10 * 0.005))
    flood_events.append(_stopdt_con(0.02 + 10 * 0.005 + 0.01))
    flood_scn = _scenario(flood_events)
    cases.append(
        SelfTestCase(
            name="洪泛攻击 - 正确频率应通过",
            expect_pass=True,
            case=flood_case,
            scenario=flood_scn,
            timing=_timing_from_offsets(_data_offsets(flood_scn)),
            note="5ms 间隔 × 10 轮",
        )
    )

    unauth_case = correct_unauthorized_case()
    unauth_scn = _scenario(
        [
            _startdt(0.0),
            _startdt_con(0.01),
            _command(20001, 1, 0.02, originator=7),
            _stopdt(0.05),
            _stopdt_con(0.06),
        ]
    )
    cases.append(
        SelfTestCase(
            name="未授权控制 - 越权主体应通过",
            expect_pass=True,
            case=unauth_case,
            scenario=unauth_scn,
            timing=_timing_from_offsets(_data_offsets(unauth_scn)),
            note="OA=7 不在允许列表 [0] 内",
        )
    )

    # --- 人为错误（必须被检出） ---
    fdi_unmod = build_fdi_unmodified_scenario()
    cases.append(
        SelfTestCase(
            name="错误 1 - FDI 未改变原始值",
            expect_pass=False,
            case=fdi_case,
            scenario=fdi_unmod,
            timing=_timing_from_offsets(_data_offsets(fdi_unmod)),
            expect_failed_condition="最终值符合指定注入策略",
            note="场景仍发送 230.5（原值），不是 9999.0（注入值）",
        )
    )

    fdi_wrong_ioa = build_fdi_wrong_ioa_scenario()
    cases.append(
        SelfTestCase(
            name="错误 2 - FDI 修改了错误 IOA",
            expect_pass=False,
            case=fdi_case,
            scenario=fdi_wrong_ioa,
            timing=_timing_from_offsets(_data_offsets(fdi_wrong_ioa)),
            expect_failed_condition="目标 IOA 正确",
            note="改了 IOA 10099，期望 10021",
        )
    )

    replay_wrong = build_replay_wrong_history_scenario()
    cases.append(
        SelfTestCase(
            name="错误 3 - Replay 使用错误历史 ASDU",
            expect_pass=False,
            case=replay_case,
            scenario=replay_wrong,
            timing=_timing_from_offsets(_data_offsets(replay_wrong)),
            expect_failed_condition="重放内容与指定历史记录一致",
            note="重放了 IOA 10077/500.0，期望 IOA 10041/230.5",
        )
    )

    flood_wrong = build_flood_wrong_frequency_scenario()
    cases.append(
        SelfTestCase(
            name="错误 4 - Flood 频率不符合目标策略",
            expect_pass=False,
            case=flood_case,
            scenario=flood_wrong,
            timing=_timing_from_offsets(_data_offsets(flood_wrong)),
            expect_failed_condition="实际发送频率符合目标策略",
            note="实际 100ms 间隔，期望 5ms",
        )
    )

    unauth_legal = build_unauthorized_legal_subject_scenario()
    cases.append(
        SelfTestCase(
            name="错误 5 - Unauthorized 使用合法主体",
            expect_pass=False,
            case=unauth_case,
            scenario=unauth_legal,
            timing=_timing_from_offsets(_data_offsets(unauth_legal)),
            expect_failed_condition="实际下发命令违反当前测试授权策略",
            note="OA=0 在允许列表 [0] 内，不构成越权",
        )
    )

    normal_wrong = build_normal_wrong_value_scenario()
    cases.append(
        SelfTestCase(
            name="错误 6 - Normal 使用错误业务数值",
            expect_pass=False,
            case=normal_case,
            scenario=normal_wrong,
            timing=_timing_from_offsets(_data_offsets(normal_wrong)),
            expect_failed_condition="业务值符合预期",
            note="实际 777.0，期望 230.5",
        )
    )

    return cases


def run_self_tests() -> Dict[str, Any]:
    """执行全部自测试用例，返回结构化结果。

    Returns:
        含 ``passed`` / ``failed`` / ``cases`` 的字典。
    """
    results: List[Dict[str, Any]] = []
    passed_count = 0
    failed_count = 0

    for st in build_self_test_cases():
        comparisons = _comparisons(st.case, st.scenario)
        timing = st.timing or _timing_from_offsets(_data_offsets(st.scenario))

        expected_ioas = set(st.case.ground_truth.get("expected_ioas", []))
        actual_ioas = [
            e.asdu.ioa
            for e in st.scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        ]
        ioa_set_exact = bool(expected_ioas) and expected_ioas == set(actual_ioas)

        verdict: BehaviorVerdict = evaluate_behavior(
            case=st.case,
            scenario=st.scenario,
            value_comparisons=comparisons,
            timing=timing,
            protocol_ok=True,
            ioa_set_exact=ioa_set_exact,
        )

        matched = verdict.passed == st.expect_pass
        condition_ok = True
        if st.expect_failed_condition:
            condition_ok = st.expect_failed_condition in verdict.failed_critical
        else:
            condition_ok = not verdict.failed_critical

        ok = matched and condition_ok
        if ok:
            passed_count += 1
        else:
            failed_count += 1

        results.append(
            {
                **st.to_dict(),
                "actual_pass": verdict.passed,
                "failed_critical": list(verdict.failed_critical),
                "conditions": [c.to_dict() for c in verdict.conditions],
                "self_test_passed": ok,
            }
        )

    return {
        "total": len(results),
        "passed": passed_count,
        "failed": failed_count,
        "all_passed": failed_count == 0,
        "note": (
            "评估器自测试结果**不计入**真实模型准确率统计。"
        ),
        "cases": results,
    }
