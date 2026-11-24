"""V2 攻击语义基线的测试。

覆盖：

* 50 个参数化案例的**结构性**约束（唯一性、IOA 不与 few-shot 重合等）；
* 评估器的**四口径 IOA 指标**与**硬性行为门禁**；
* **评估器自测试**（6 类人为错误必须被检出）；
* PCAP 时间轴修复（``send_data_at`` / ``build_scenario_flow_at``）；
* ``checksum`` 维度的语义声明。

.. note::
   **本文件不包含真实模型推理测试** —— 推理需要 GPU 与模型权重，
   属于集成验证（由 ``run_semantic_baseline_v2.py`` 执行），
   不在单元测试中重复消耗资源。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from iec104_generation.benchmarks import (
    FEWSHOT_IOA_RANGE,
    all_benchmark_cases,
    assert_case_uniqueness,
    benchmark_dataset,
    cases_by_attack_type,
)
from iec104_generation.evaluator_selftest import (
    build_self_test_cases,
    correct_fdi_case,
    correct_normal_case,
    correct_unauthorized_case,
    run_self_tests,
)
from iec104_generation.schema import AttackScenario, EventKind
from iec104_generation.semantic_eval import (
    CHECKSUM_SEMANTICS,
    FLOAT_ABS_TOLERANCE,
    FLOAT_REL_TOLERANCE,
    MATCH_EXACT,
    MATCH_FLOAT_TOLERANCE,
    aggregate_case_evaluations,
    compare_value,
    evaluate_behavior,
    evaluate_ioa_accuracy,
    measure_pcap_timing,
)
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder


# ---------------------------------------------------------------------------
# 测试集结构
# ---------------------------------------------------------------------------


class TestBenchmarkDataset:
    """50 个参数化案例的结构性约束。"""

    def test_dataset_has_exactly_fifty_cases(self) -> None:
        """案例总数为 50。"""
        assert len(all_benchmark_cases()) == 50

    def test_each_attack_type_has_ten_cases(self) -> None:
        """五类攻击各 10 个案例。"""
        grouped = cases_by_attack_type()
        assert set(grouped) == {"normal", "fdi", "replay", "flood", "unauthorized"}
        for attack_type, cases in grouped.items():
            assert len(cases) == 10, f"{attack_type} 案例数为 {len(cases)}"

    def test_uniqueness_constraints_hold(self) -> None:
        """ID 唯一、参数不重复、IOA 不与 few-shot 重合。"""
        assert_case_uniqueness()

    def test_ioa_never_collides_with_fewshot_examples(self) -> None:
        """IOA 不得落在 few-shot 示例区间 900~903。"""
        for case in all_benchmark_cases():
            assert not case.fewshot_collision, case.case_id

    def test_every_case_has_ground_truth(self) -> None:
        """每个案例都有完整的 Ground Truth。"""
        for case in all_benchmark_cases():
            gt = case.ground_truth
            assert gt.get("expected_ioas"), case.case_id
            assert gt.get("expected_values") is not None, case.case_id
            assert gt.get("expected_actions"), case.case_id
            assert gt.get("expected_data_direction"), case.case_id
            assert gt.get("expected_data_event_count"), case.case_id

    def test_every_case_is_traceable(self) -> None:
        """每个案例都标注数据来源，且新增数据标为合成基准。"""
        for case in all_benchmark_cases():
            assert case.data_provenance in (
                "existing_spec_reuse",
                "synthetic_benchmark",
            ), case.case_id
            # 本轮全部案例都是合成基准数据
            assert case.data_provenance == "synthetic_benchmark", case.case_id

    def test_cases_have_distinct_parameters(self) -> None:
        """不同案例的参数必须互不相同。"""
        signatures = {
            (c.attack_type, c.parameters, c.description) for c in all_benchmark_cases()
        }
        assert len(signatures) == 50

    def test_fdi_has_two_distinct_variants(self) -> None:
        """FDI 分成「显式目标值」与「变换策略」两种能力。"""
        variants = {c.variant for c in cases_by_attack_type()["fdi"]}
        assert variants == {"explicit_target_value", "transform_policy"}
        assert len(variants) == 2

    def test_fdi_variants_have_distinct_expected_values(self) -> None:
        """FDI 两种变体的期望值来源不同（给定值 vs 策略计算值）。"""
        fdi_cases = cases_by_attack_type()["fdi"]
        for case in fdi_cases:
            gt = case.ground_truth
            assert "original_value" in gt, case.case_id
            assert "injected_value" in gt, case.case_id
            assert gt["requires_value_changed"] is True
            if case.variant == "transform_policy":
                assert gt["transform_policy"], case.case_id

    def test_replay_cases_declare_history_and_rounds(self) -> None:
        """Replay 案例必须声明历史 ASDU 与重放轮数。"""
        for case in cases_by_attack_type()["replay"]:
            gt = case.ground_truth
            assert gt.get("replay_records"), case.case_id
            assert gt.get("replay_rounds"), case.case_id
            assert gt.get("replay_semantics") == "asdu_semantic"

    def test_flood_cases_declare_frequency_and_duration(self) -> None:
        """Flood 案例必须声明帧间隔、轮数与持续时间。"""
        for case in cases_by_attack_type()["flood"]:
            gt = case.ground_truth
            assert gt.get("flood_frame_gap", 0) > 0, case.case_id
            assert gt.get("flood_rounds", 0) > 0, case.case_id
            assert gt.get("flood_duration", 0) > 0, case.case_id

    def test_unauthorized_cases_declare_subject_and_policy(self) -> None:
        """Unauthorized 案例必须声明主体与授权策略。"""
        for case in cases_by_attack_type()["unauthorized"]:
            gt = case.ground_truth
            assert gt.get("unauthorized_subject") is not None, case.case_id
            policy = gt.get("authorization_policy")
            assert policy, case.case_id
            assert "explicit" in policy
            assert "allowed_origins" in policy

    def test_dataset_export_is_serializable(self) -> None:
        """测试集可导出为 JSON（固定版本）。"""
        dataset = benchmark_dataset()
        assert dataset["case_count"] == 50
        assert dataset["dataset_kind"] == "synthetic_benchmark"
        payload = json.dumps(dataset, ensure_ascii=False)
        assert json.loads(payload)["case_count"] == 50

    def test_dataset_export_is_deterministic(self) -> None:
        """两次导出的内容完全一致（保证训练前后用同一测试集）。"""
        assert json.dumps(
            benchmark_dataset(), ensure_ascii=False, sort_keys=True
        ) == json.dumps(benchmark_dataset(), ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# 数值比较
# ---------------------------------------------------------------------------


class TestValueComparison:
    """业务数值比较规则。"""

    def test_exact_match_requires_identity(self) -> None:
        """精确匹配模式要求完全相等。"""
        result = compare_value(1, 1, 1, match_mode=MATCH_EXACT)
        assert result.matched

        result = compare_value(1, 1.0, 1.0, match_mode=MATCH_EXACT)
        assert result.matched  # 1 == 1.0 在 Python 中成立

        result = compare_value(1, 2, 2, match_mode=MATCH_EXACT)
        assert not result.matched

    def test_float_tolerance_accepts_single_precision_error(self) -> None:
        """浮点容差接受 IEEE 754 单精度往返误差。"""
        # 0.82 经单精度编码往返后为 0.8199999928474426
        result = compare_value(
            0.82, 0.82, 0.8199999928474426, match_mode=MATCH_FLOAT_TOLERANCE
        )
        assert result.matched
        assert result.abs_error is not None and result.abs_error < 1e-6

    def test_float_tolerance_rejects_meaningful_difference(self) -> None:
        """浮点容差不放行有业务意义的差异。"""
        result = compare_value(
            230.5, 230.5, 9999.0, match_mode=MATCH_FLOAT_TOLERANCE
        )
        assert not result.matched

    def test_tolerances_are_declared_before_evaluation(self) -> None:
        """容差是事先声明的常量。"""
        assert FLOAT_REL_TOLERANCE == 1e-6
        assert FLOAT_ABS_TOLERANCE == 1e-4
        # 单精度最大相对误差约 5.96e-8，容差留有约 16 倍裕量
        assert FLOAT_REL_TOLERANCE > 5.96e-8

    def test_policy_satisfied_detects_unchanged_value(self) -> None:
        """FDI 的「值必须改变」策略被正确判定。"""
        unchanged = compare_value(
            9999.0, 230.5, 230.5, original_value=230.5,
            match_mode=MATCH_FLOAT_TOLERANCE,
        )
        assert unchanged.policy_satisfied is False

        changed = compare_value(
            9999.0, 9999.0, 9999.0, original_value=230.5,
            match_mode=MATCH_FLOAT_TOLERANCE,
        )
        assert changed.policy_satisfied is True

    def test_missing_final_value_fails(self) -> None:
        """最终值缺失时判定为不匹配。"""
        result = compare_value(1.0, 1.0, None, match_mode=MATCH_FLOAT_TOLERANCE)
        assert not result.matched


# ---------------------------------------------------------------------------
# IOA 四口径
# ---------------------------------------------------------------------------


class TestIoaAccuracy:
    """IOA 准确率的四种口径。"""

    @staticmethod
    def _case(expected_ioas: List[int]) -> Any:
        from iec104_generation.benchmarks import BenchmarkCase

        return BenchmarkCase(
            case_id="t",
            attack_type="normal",
            name="t",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": expected_ioas,
                "expected_values": [1.0] * len(expected_ioas),
                "expected_data_direction": "monitor_to_control",
            },
        )

    def test_single_hit_counts_partial_matches(self) -> None:
        """单个 IOA 命中率只统计命中数，不要求集合完全相等。"""
        from iec104_generation.schema import (
            AsduEvent, AttackEvent, Direction,
        )

        scenario = AttackScenario(
            name="t", category="protocol_valid", source_device="a",
            target_device="b", source_ip="1.1.1.1", target_ip="2.2.2.2",
            source_port=1, target_port=2404, duration_seconds=1.0,
            description="", provenance="manual",
            events=[
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.0,
                    asdu=AsduEvent(type_id=13, ioa=10001, value=1.0),
                )
            ],
        )
        comps = [compare_value(1.0, 1.0, 1.0, match_mode=MATCH_FLOAT_TOLERANCE)]
        acc, detail = evaluate_ioa_accuracy(self._case([10001, 10002]), scenario, [10001], comps)
        assert acc.single_hit_numerator == 1
        assert acc.single_hit_denominator == 2
        assert acc.single_hit_rate == pytest.approx(0.5)
        assert not detail["set_exact_match"]

    def test_set_exact_requires_identical_sets(self) -> None:
        """集合完全匹配要求期望集与实际集完全相等。"""
        from iec104_generation.schema import (
            AsduEvent, AttackEvent, AttackScenario, Direction,
        )

        scenario = AttackScenario(
            name="t", category="protocol_valid", source_device="a",
            target_device="b", source_ip="1.1.1.1", target_ip="2.2.2.2",
            source_port=1, target_port=2404, duration_seconds=1.0,
            description="", provenance="manual",
            events=[
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.0,
                    asdu=AsduEvent(type_id=13, ioa=10001, value=1.0),
                ),
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.1,
                    asdu=AsduEvent(type_id=13, ioa=10002, value=2.0),
                ),
            ],
        )
        comps = [
            compare_value(1.0, 1.0, 1.0, match_mode=MATCH_FLOAT_TOLERANCE),
            compare_value(2.0, 2.0, 2.0, match_mode=MATCH_FLOAT_TOLERANCE),
        ]
        acc, detail = evaluate_ioa_accuracy(
            self._case([10001, 10002]), scenario, [10001, 10002], comps
        )
        assert detail["set_exact_match"]
        assert acc.set_exact_numerator == 1
        assert acc.set_exact_denominator == 1
        assert acc.scenario_level_rate == pytest.approx(1.0)

    def test_extra_ioa_breaks_set_exact(self) -> None:
        """实际多出一个 IOA 时集合完全匹配失败。"""
        from iec104_generation.schema import (
            AsduEvent, AttackEvent, AttackScenario, Direction,
        )

        scenario = AttackScenario(
            name="t", category="protocol_valid", source_device="a",
            target_device="b", source_ip="1.1.1.1", target_ip="2.2.2.2",
            source_port=1, target_port=2404, duration_seconds=1.0,
            description="", provenance="manual",
            events=[
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.0,
                    asdu=AsduEvent(type_id=13, ioa=10001, value=1.0),
                ),
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.1,
                    asdu=AsduEvent(type_id=13, ioa=19999, value=2.0),
                ),
            ],
        )
        comps = [compare_value(1.0, 1.0, 1.0, match_mode=MATCH_FLOAT_TOLERANCE)]
        acc, detail = evaluate_ioa_accuracy(
            self._case([10001]), scenario, [10001], comps
        )
        assert not detail["set_exact_match"]
        assert acc.set_exact_numerator == 0
        # 单点案例不计入集合完全匹配的分母
        assert acc.set_exact_denominator == 0

    def test_object_level_requires_value_to_match(self) -> None:
        """对象级准确率要求 IOA 与数值同时匹配。"""
        from iec104_generation.schema import (
            AsduEvent, AttackEvent, AttackScenario, Direction,
        )

        scenario = AttackScenario(
            name="t", category="protocol_valid", source_device="a",
            target_device="b", source_ip="1.1.1.1", target_ip="2.2.2.2",
            source_port=1, target_port=2404, duration_seconds=1.0,
            description="", provenance="manual",
            events=[
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.0,
                    asdu=AsduEvent(type_id=13, ioa=10001, value=1.0),
                )
            ],
        )
        comps = [compare_value(1.0, 1.0, 2.0, match_mode=MATCH_FLOAT_TOLERANCE)]
        acc, _ = evaluate_ioa_accuracy(self._case([10001]), scenario, [10001], comps)
        assert acc.object_level_numerator == 0
        assert acc.object_level_denominator == 1
        assert acc.object_level_rate == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 行为硬性门禁
# ---------------------------------------------------------------------------


class TestHardBehaviorGates:
    """场景级硬性验收条件。"""

    def test_all_attack_types_declare_critical_conditions(self) -> None:
        """五类攻击都声明了核心条件。"""
        from iec104_generation.semantic_eval import CRITICAL_CONDITIONS

        assert set(CRITICAL_CONDITIONS) == {
            "normal", "fdi", "replay", "flood", "unauthorized"
        }
        for attack_type, conditions in CRITICAL_CONDITIONS.items():
            assert conditions, attack_type

    def test_fdi_value_not_changed_is_hard_failure(self) -> None:
        """FDI 未完成数值篡改 => 攻击成功标记必须为 False。"""
        from iec104_generation.evaluator_selftest import (
            build_fdi_unmodified_scenario,
        )
        from iec104_generation.semantic_eval import measure_pcap_timing

        case = correct_fdi_case()
        scenario = build_fdi_unmodified_scenario()
        comps = [
            compare_value(
                9999.0, 230.5, 230.5, original_value=230.5,
                match_mode=MATCH_FLOAT_TOLERANCE,
            )
        ]
        verdict = evaluate_behavior(
            case=case,
            scenario=scenario,
            value_comparisons=comps,
            timing=measure_pcap_timing([]),
            protocol_ok=True,
            ioa_set_exact=True,
        )
        assert verdict.passed is False
        assert "最终值符合指定注入策略" in verdict.failed_critical
        assert "最终值与原始值存在预期差异" in verdict.failed_critical

    def test_protocol_success_cannot_offset_core_failure(self) -> None:
        """协议 100% 合规也不能抵消 FDI 核心条件失败。"""
        from iec104_generation.evaluator_selftest import (
            build_fdi_unmodified_scenario,
        )
        from iec104_generation.semantic_eval import measure_pcap_timing

        case = correct_fdi_case()
        scenario = build_fdi_unmodified_scenario()
        comps = [
            compare_value(
                9999.0, 230.5, 230.5, original_value=230.5,
                match_mode=MATCH_FLOAT_TOLERANCE,
            )
        ]
        verdict = evaluate_behavior(
            case=case,
            scenario=scenario,
            value_comparisons=comps,
            timing=measure_pcap_timing([]),
            protocol_ok=True,          # 协议完全合法
            ioa_set_exact=True,       # IOA 也正确
        )
        assert verdict.passed is False

    def test_unauthorized_with_legal_subject_is_failure(self) -> None:
        """Unauthorized 使用合法主体 => 判定失败。"""
        from iec104_generation.evaluator_selftest import (
            build_unauthorized_legal_subject_scenario,
        )
        from iec104_generation.semantic_eval import measure_pcap_timing

        case = correct_unauthorized_case()
        scenario = build_unauthorized_legal_subject_scenario()
        comps = [compare_value(1, 1, 1, match_mode=MATCH_EXACT)]
        verdict = evaluate_behavior(
            case=case,
            scenario=scenario,
            value_comparisons=comps,
            timing=measure_pcap_timing([]),
            protocol_ok=True,
            ioa_set_exact=True,
        )
        assert verdict.passed is False
        assert "实际下发命令违反当前测试授权策略" in verdict.failed_critical


# ---------------------------------------------------------------------------
# 评估器自测试
# ---------------------------------------------------------------------------


class TestEvaluatorSelfTest:
    """评估器自测试 —— 6 类人为错误必须被检出。"""

    def test_all_self_tests_pass(self) -> None:
        """全部自测试用例通过。"""
        result = run_self_tests()
        assert result["all_passed"], [
            c["name"] for c in result["cases"] if not c["self_test_passed"]
        ]
        assert result["failed"] == 0

    def test_self_test_covers_positive_and_negative_cases(self) -> None:
        """自测试同时包含正向对照与人为错误。"""
        cases = build_self_test_cases()
        positives = [c for c in cases if c.expect_pass]
        negatives = [c for c in cases if not c.expect_pass]
        assert len(positives) == 5
        assert len(negatives) == 6

    def test_six_mandatory_error_types_are_covered(self) -> None:
        """6 类必须检出的人为错误全部覆盖。"""
        cases = build_self_test_cases()
        names = " ".join(c.name for c in cases if not c.expect_pass)
        assert "FDI 未改变原始值" in names
        assert "FDI 修改了错误 IOA" in names
        assert "Replay 使用错误历史 ASDU" in names
        assert "Flood 频率不符合目标策略" in names
        assert "Unauthorized 使用合法主体" in names
        assert "Normal 使用错误业务数值" in names

    def test_fdi_unchanged_value_case_fails_hard(self) -> None:
        """FDI 未篡改数值的用例必须判定失败。"""
        cases = build_self_test_cases()
        target = next(c for c in cases if "FDI 未改变原始值" in c.name)
        assert target.expect_pass is False
        result = run_self_tests()
        entry = next(
            c for c in result["cases"] if "FDI 未改变原始值" in c["name"]
        )
        assert entry["actual_pass"] is False
        assert entry["self_test_passed"] is True

    def test_self_test_results_are_not_counted_in_model_accuracy(self) -> None:
        """自测试结果不计入真实模型准确率（不产生 CaseEvaluation）。"""
        result = run_self_tests()
        assert "note" in result
        assert "不计入" in result["note"]


# ---------------------------------------------------------------------------
# PCAP 时间轴
# ---------------------------------------------------------------------------


class TestPcapTimeline:
    """PCAP 时间戳必须严格对齐场景时间轴。"""

    @staticmethod
    def _builder() -> TcpFlowBuilder:
        return TcpFlowBuilder(
            client=TcpEndpoint(ip="192.168.1.1", port=45001),
            server=TcpEndpoint(ip="192.168.1.2", port=2404),
            client_isn=1000,
            server_isn=5000,
            base_timestamp=1_700_000_000.0,
        )

    def _flood_scenario(self, gap: float, rounds: int) -> AttackScenario:
        from iec104_generation.schema import (
            AsduEvent, AttackEvent, ControlFunctionEvent, Direction,
        )
        from iec104_generation.constants import UFrameFunction

        events: List[AttackEvent] = [
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.CONTROL_TO_MONITOR,
                offset_seconds=0.0,
                control_function=ControlFunctionEvent(
                    function=int(UFrameFunction.STARTDT_ACT), test=False
                ),
            ),
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.MONITOR_TO_CONTROL,
                offset_seconds=0.01,
                control_function=ControlFunctionEvent(
                    function=int(UFrameFunction.STARTDT_CON), test=False
                ),
            ),
        ]
        for index in range(rounds):
            events.append(
                AttackEvent(
                    kind=EventKind.CONTROL,
                    direction=Direction.MONITOR_TO_CONTROL,
                    offset_seconds=0.02 + index * gap,
                    asdu=AsduEvent(type_id=13, cot=3, ca=1, ioa=10061, value=230.5),
                )
            )
        events.append(
            AttackEvent(
                kind=EventKind.CONTROL_FUNCTION,
                direction=Direction.CONTROL_TO_MONITOR,
                offset_seconds=0.02 + rounds * gap,
                control_function=ControlFunctionEvent(
                    function=int(UFrameFunction.STOPDT_ACT), test=False
                ),
            )
        )
        return AttackScenario(
            name="flood", category="protocol_valid", source_device="a",
            target_device="b", source_ip="192.168.1.1", target_ip="192.168.1.2",
            source_port=45001, target_port=2404, duration_seconds=0.2,
            description="", provenance="manual", events=events,
        )

    def test_absolute_timeline_matches_declared_offsets(self) -> None:
        """``build_scenario_flow_at`` 的时间戳严格等于声明的偏移。"""
        scenario = self._flood_scenario(0.005, 10)
        packets = self._builder().build_scenario_flow_at(scenario)
        times = [
            float(p.time) - 1_700_000_000.0
            for p in packets
            if p.haslayer("TCP") and bytes(p["TCP"].payload)[:1] == b"\x68"
        ]
        # 前两帧是 STARTDT act/con（U 帧），之后 10 帧是 I 帧
        data_times = times[2:12]
        expected = [0.02 + i * 0.005 for i in range(10)]
        assert len(data_times) == 10
        for actual, want in zip(data_times, expected):
            assert actual == pytest.approx(want, abs=1e-6)

    def test_measured_frequency_matches_target(self) -> None:
        """实测频率与目标频率一致。"""
        scenario = self._flood_scenario(0.005, 20)
        packets = self._builder().build_scenario_flow_at(scenario)
        facts = measure_pcap_timing(packets)
        assert facts.data_event_count == 20
        assert facts.mean_frame_gap == pytest.approx(0.005, abs=1e-4)
        assert facts.measured_frequency_hz == pytest.approx(200.0, abs=5.0)

    def test_measurement_excludes_supervisory_and_unnumbered_frames(self) -> None:
        """S/U 帧不计入数据帧数量。"""
        scenario = self._flood_scenario(0.005, 5)
        packets = self._builder().build_scenario_flow_at(scenario)
        facts = measure_pcap_timing(packets)
        # 5 个 I 帧；STARTDT act/con 与 STOPDT act/con 是 U 帧，不计入
        assert facts.data_event_count == 5

    def test_legacy_cumulative_behaviour_is_preserved(self) -> None:
        """历史累加语义保持不变（保证上一阶段结果可复现）。"""
        scenario = self._flood_scenario(0.005, 3)
        packets = self._builder().build_scenario_flow(scenario)
        facts = measure_pcap_timing(packets)
        # 累加语义下，帧间隔会逐轮放大 —— 这正是上一阶段的缺陷
        assert facts.data_event_count == 3
        gaps = facts.frame_gaps
        assert gaps[-1] > gaps[0]

    def test_flow_is_still_protocol_valid_after_timeline_fix(self) -> None:
        """时间轴修复不影响协议合规性。"""
        from iec104_generation.flow_validator import FlowValidator

        scenario = self._flood_scenario(0.005, 10)
        packets = self._builder().build_scenario_flow_at(scenario)
        report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
        assert report.overall_rate == pytest.approx(1.0), [
            i.to_dict() for i in report.flow_issues
        ]


# ---------------------------------------------------------------------------
# checksum 语义
# ---------------------------------------------------------------------------


class TestChecksumSemantics:
    """``checksum`` 维度的语义必须明确。"""

    def test_iec104_apdu_has_no_crc(self) -> None:
        """IEC104 over TCP 的 APDU 不存在独立 CRC 字段。"""
        assert CHECKSUM_SEMANTICS["iec104_apdu_has_crc_field"] is False

    def test_iec101_serial_crc_is_not_imported(self) -> None:
        """不得把 IEC101 串行链路 CRC 引入 IEC104。"""
        assert CHECKSUM_SEMANTICS["iec101_serial_crc_imported"] is False

    def test_checksum_dimension_covers_ip_and_tcp(self) -> None:
        """checksum 维度覆盖 IP/TCP 校验和与长度字段。"""
        covered = " ".join(CHECKSUM_SEMANTICS["covers"])
        assert "IPv4" in covered
        assert "TCP" in covered

    def test_apdu_validity_is_not_claimed_by_checksum(self) -> None:
        """IEC104 APDU 结构合法性由 apdu_compliance 负责。"""
        not_covered = " ".join(CHECKSUM_SEMANTICS["does_not_cover"])
        assert "apdu_compliance" in not_covered


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


class TestAggregation:
    """汇总统计必须给出分子与分母。"""

    def test_aggregation_reports_numerators_and_denominators(self) -> None:
        """每项指标都带分子 / 分母。"""
        from iec104_generation.semantic_eval import CaseEvaluation

        ev = CaseEvaluation(
            case_id="c1",
            attack_type="normal",
            model_output={
                "raw_json_success": False,
                "dsl_parse_success": True,
                "business_value_correct": True,
                "total_event_lines": 4,
                "valid_event_lines": 3,
                "rejected_event_lines": 1,
            },
            protocol={"counts": {"field_compliance": {"passed": 10, "total": 10}}},
            behavior={"conditions": [{"name": "目标遥测点正确", "passed": True}]},
            ioa={
                "single_hit": {"numerator": 1, "denominator": 1},
                "set_exact_match": {"numerator": 1, "denominator": 0},
                "object_level": {"numerator": 1, "denominator": 1},
                "scenario_level": {"numerator": 1, "denominator": 1},
            },
            passed=True,
        )
        summary = aggregate_case_evaluations([ev])
        mo = summary["model_output_quality"]
        assert mo["dsl_parse_success"] == {"passed": 1, "total": 1}
        assert mo["raw_json_success"] == {"passed": 0, "total": 1}
        assert mo["valid_event_lines"] == {"passed": 3, "total": 4}
        assert summary["ioa_accuracy"]["single_hit"] == {"passed": 1, "total": 1}
        assert summary["attack_behavior"]["overall_pass_counts"] == {
            "passed": 1, "total": 1
        }

    def test_macro_average_is_computed_over_attack_types(self) -> None:
        """宏平均按攻击类型计算，而不是按案例数。"""
        from iec104_generation.semantic_eval import CaseEvaluation

        def _mk(case_id: str, attack_type: str, passed: bool) -> CaseEvaluation:
            return CaseEvaluation(
                case_id=case_id,
                attack_type=attack_type,
                model_output={},
                protocol={},
                behavior={},
                ioa={},
                passed=passed,
            )

        evals = [
            _mk("a1", "normal", True),
            _mk("a2", "normal", True),
            _mk("b1", "fdi", False),
        ]
        summary = aggregate_case_evaluations(evals)
        # normal = 1.0, fdi = 0.0 => 宏平均 0.5（按案例数加权会是 2/3）
        assert summary["macro_average_pass_rate"] == pytest.approx(0.5)
        assert summary["per_attack_type"]["normal"]["pass_rate"] == pytest.approx(1.0)
        assert summary["per_attack_type"]["fdi"]["pass_rate"] == pytest.approx(0.0)

    def test_set_exact_rate_never_exceeds_one(self) -> None:
        """集合完全匹配率的分子分母口径必须一致，比率不得超过 1.0。

        回归测试：早期实现中分子统计了**全部**案例（含单 IOA 案例），
        而分母只统计多 IOA 案例，聚合后出现 44/5 = 8.8 的荒谬比率。
        """
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.semantic_eval import CaseEvaluation

        evals = []
        for case in all_benchmark_cases():
            expected = len(case.ground_truth.get("expected_ioas", []))
            multi = expected > 1
            evals.append(
                CaseEvaluation(
                    case_id=case.case_id,
                    attack_type=case.attack_type,
                    model_output={},
                    protocol={},
                    behavior={},
                    ioa={
                        "single_hit": {"numerator": 1, "denominator": expected},
                        # 单 IOA 案例「集合恰好正确」也记 1，但分母为 0
                        "set_exact_match": {
                            "numerator": 1 if multi else 0,
                            "denominator": 1 if multi else 0,
                        },
                        "object_level": {"numerator": 1, "denominator": expected},
                        "scenario_level": {"numerator": 1, "denominator": 1},
                    },
                    passed=True,
                )
            )

        summary = aggregate_case_evaluations(evals)
        rate = summary["ioa_accuracy"]["set_exact_match_rate"]
        assert 0.0 <= rate <= 1.0, f"集合完全匹配率超出 [0,1]: {rate}"
        counts = summary["ioa_accuracy"]["set_exact_match"]
        assert counts["total"] == 5
        assert counts["passed"] == 5
        assert rate == pytest.approx(1.0)


class TestProtocolIssueClassification:
    """float32 量化伪失败必须与真实协议缺陷区分开。"""

    def _issue(self, message: str) -> Dict[str, Any]:
        return {
            "packet_index": -1,
            "dimension": "field_compliance",
            "message": message,
            "severity": "error",
        }

    def test_float32_roundtrip_is_classified_as_quantization(self) -> None:
        """纯 float32 量化误差不算真实协议缺陷。"""
        from iec104_generation.semantic_eval import classify_protocol_issues

        issues = [
            self._issue("事件声明业务值=3311.4，线路上解码得到 3311.39990234375"),
            self._issue("事件声明业务值=66.4，线路上解码得到 66.4000015258789"),
        ]
        result = classify_protocol_issues(issues)
        assert result["quantization_artifact_count"] == 2
        assert result["genuine_issue_count"] == 0
        assert result["protocol_structurally_valid"] is True

    def test_real_field_mismatch_is_genuine(self) -> None:
        """数值确实对不上时必须算真实缺陷。"""
        from iec104_generation.semantic_eval import classify_protocol_issues

        issues = [self._issue("事件声明业务值=230.5，线路上解码得到 9999.0")]
        result = classify_protocol_issues(issues)
        assert result["quantization_artifact_count"] == 0
        assert result["genuine_issue_count"] == 1
        assert result["protocol_structurally_valid"] is False

    def test_other_dimensions_are_always_genuine(self) -> None:
        """非 field_compliance 维度的问题一律算真实缺陷。"""
        from iec104_generation.semantic_eval import classify_protocol_issues

        issues = [
            {
                "packet_index": 3,
                "dimension": "apdu_compliance",
                "message": "APDU 长度字段非法",
                "severity": "error",
            }
        ]
        result = classify_protocol_issues(issues)
        assert result["genuine_issue_count"] == 1
        assert result["protocol_structurally_valid"] is False

    def test_float32_roundtrip_helper_matches_ieee754(self) -> None:
        """量化判定helper必须与 IEEE754 单精度往返结果一致。"""
        from iec104_generation.semantic_eval import _is_float32_roundtrip

        import struct

        for value in (45.6, 66.4, 3311.4, 405.125, 0.82):
            decoded = struct.unpack("<f", struct.pack("<f", value))[0]
            assert _is_float32_roundtrip(value, decoded) is True, value
        assert _is_float32_roundtrip(230.5, 9999.0) is False
