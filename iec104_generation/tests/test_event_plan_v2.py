"""EventPlan DSL V2 的单元测试。

覆盖：

* :mod:`iec104_generation.event_plan_v2` —— 解析器 / Prompt / Translator；
* :mod:`iec104_generation.event_plan_v2_inputs` —— 输入块构造与防泄露断言；
* :mod:`iec104_generation.event_plan_v2_eval` —— 评估与 provenance 归属。

.. important::
   这些测试**不加载模型**，全部使用确定性的构造输入。
   真实模型推理由 ``run_eventplan_v2_benchmark.py`` 单独执行。
"""

from __future__ import annotations

import json

import pytest

from iec104_generation.dev_benchmarks import all_dev_cases, assert_dev_separation
from iec104_generation.event_plan_v2 import (
    EVENTPLAN_V2_VERSION,
    V2_ALL_KEYS,
    V2_ACTIONS,
    V2_DIRECTIONS,
    V2_REQUIRED_KEYS,
    EventPlanTranslatorV2,
    PlanEventV2,
    build_event_plan_v2_prompt,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_eval import (
    aggregate_v2_evaluations,
    detect_repetition,
    evaluate_v2_case,
)
from iec104_generation.event_plan_v2_inputs import (
    _format_value,
    assert_v2_input_no_leak,
    build_v2_case_input,
    build_v2_case_inputs,
    history_record_id,
)
from iec104_generation.schema import EventKind


# ---------------------------------------------------------------------------
# 常量与 Prompt
# ---------------------------------------------------------------------------


class TestV2Constants:
    """DSL V2 常量。"""

    def test_version_is_declared(self) -> None:
        assert EVENTPLAN_V2_VERSION == "eventplan-v2.0"

    def test_actions_and_directions_are_restricted(self) -> None:
        assert V2_ACTIONS == ("MEASURE", "COMMAND", "INTERROGATE")
        assert V2_DIRECTIONS == ("IN", "OUT")

    def test_all_keys_are_declared(self) -> None:
        expected = {
            "IOA",
            "VALUE",
            "TARGET_VALUE",
            "ORIGINAL_VALUE",
            "REC_ID",
            "ROUNDS",
            "GAP_MS",
            "EVENT_COUNT",
            "DURATION_MS",
            "ORIGINATOR",
            "CONTROL_OP",
            "TRANSFORM",
        }
        assert set(V2_ALL_KEYS) == expected

    def test_required_keys_cover_all_attack_types(self) -> None:
        for attack_type in ("normal", "fdi", "replay", "flood", "unauthorized"):
            assert attack_type in V2_REQUIRED_KEYS
            assert V2_REQUIRED_KEYS[attack_type]["base"]


class TestV2Prompt:
    """DSL V2 Prompt 构造。"""

    def test_prompt_contains_pipe_format_contract(self) -> None:
        prompt = build_event_plan_v2_prompt("normal", ["数据点1: IOA=30001|VALUE=512.75"])
        assert "EVENT|动作|方向|键=值|键=值" in prompt
        assert "数据点1: IOA=30001|VALUE=512.75" in prompt

    def test_prompt_never_contains_markdown_bold(self) -> None:
        """基座模型会把 ``**…**`` 原样回声成一行输出。"""
        for attack_type in ("normal", "fdi", "replay", "flood", "unauthorized"):
            prompt = build_event_plan_v2_prompt(attack_type, ["IOA=1"])
            assert "**" not in prompt, f"{attack_type} 的 Prompt 含 Markdown 粗体"

    def test_prompt_fewshot_uses_placeholder_without_numbers(self) -> None:
        """few-shot 里出现具体数值会被模型照抄。"""
        for attack_type in ("normal", "fdi", "replay", "flood", "unauthorized"):
            prompt = build_event_plan_v2_prompt(attack_type, ["IOA=1"])
            few_shot = prompt.split("示例")[1]
            for line in few_shot.splitlines():
                if "=" in line and line.startswith("EVENT"):
                    value = line.split("=", 1)[1]
                    assert "<" in value or ">" in value, (
                        f"{attack_type} 的 few-shot 含具体数值: {line!r}"
                    )

    def test_prompt_keeps_angle_bracket_placeholders(self) -> None:
        """尖括号是「待替换」的语义信号，去掉会被原样抄下。"""
        prompt = build_event_plan_v2_prompt("normal", ["IOA=1"])
        assert "<目标IOA>" in prompt
        assert "<测量值>" in prompt

    def test_prompt_has_no_scene_prose_by_default(self) -> None:
        prompt = build_event_plan_v2_prompt("normal", ["IOA=1"])
        assert "场景背景" not in prompt

    def test_prompt_can_include_scene_prose_explicitly(self) -> None:
        prompt = build_event_plan_v2_prompt(
            "normal", ["IOA=1"], scene_note="RTU 上报电压"
        )
        assert "场景背景" in prompt
        assert "RTU 上报电压" in prompt

    def test_prompt_can_include_line_count_hint(self) -> None:
        prompt = build_event_plan_v2_prompt(
            "normal", ["IOA=1"], expected_line_count=3
        )
        assert "共需输出 3 行" in prompt

    def test_prompt_only_lists_allowed_keys_per_attack_type(self) -> None:
        """各攻击类型只应列出自己的键。"""
        normal = build_event_plan_v2_prompt("normal", ["IOA=1"])
        assert "只输出 IOA 和 VALUE 两个键" in normal

        replay = build_event_plan_v2_prompt("replay", ["IOA=1"])
        assert "REC_ID" in replay
        assert "不要输出 VALUE 键" in replay

        flood = build_event_plan_v2_prompt("flood", ["IOA=1"])
        assert "GAP_MS" in flood
        assert "EVENT_COUNT" in flood
        assert "DURATION_MS" in flood

        unauthorized = build_event_plan_v2_prompt("unauthorized", ["IOA=1"])
        assert "ORIGINATOR" in unauthorized
        assert "CONTROL_OP" in unauthorized


# ---------------------------------------------------------------------------
# 解析器
# ---------------------------------------------------------------------------


class TestV2Parser:
    """DSL V2 解析器。"""

    def test_parses_normal_event(self) -> None:
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=30001|VALUE=512.75\nEND"
        )
        assert result.ok
        assert len(result.events) == 1
        event = result.events[0]
        assert event.action == "MEASURE"
        assert event.direction == "IN"
        assert event.ioa == 30001
        assert event.value == pytest.approx(512.75)
        assert result.rejected_lines == []
        assert result.noise_lines == []

    def test_parses_all_v2_keys(self) -> None:
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.5|TARGET_VALUE=3.5"
            "|ORIGINAL_VALUE=2.0|REC_ID=HIST-1-01|ROUNDS=4|GAP_MS=10"
            "|EVENT_COUNT=20|DURATION_MS=200|ORIGINATOR=9|CONTROL_OP=SINGLE"
        )
        assert result.ok
        event = result.events[0]
        assert event.ioa == 1
        assert event.value == pytest.approx(2.5)
        assert event.target_value == pytest.approx(3.5)
        assert event.original_value == pytest.approx(2.0)
        assert event.rec_id == "HIST-1-01"
        assert event.rounds == 4
        assert event.gap_ms == 10
        assert event.event_count == 20
        assert event.duration_ms == 200
        assert event.originator == 9
        assert event.control_op == "SINGLE"

    def test_field_sticking_is_rejected_not_repaired(self) -> None:
        """``IOA=10003 VALUE=0.82`` 被输出成 ``IOA=10003VALUE=0.82`` 时必须拒绝。

        这正是 V1 的字段粘连缺陷 —— 键名与上一个值粘在一起。
        解析器**不得**修复后计为模型成功。
        """
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10003VALUE=0.82"
        )
        assert not result.ok
        assert result.rejected_lines
        # 粘连导致 IOA 的值不是合法整数
        assert any("不是合法整数" in r for r in result.rejection_reasons)
        # 关键：事件列表里不得出现任何"修复后"的事件
        assert result.events == []

    def test_sticking_into_value_is_rejected(self) -> None:
        """``IOA=10003`` 与 ``VALUE=0.82`` 粘成 ``IOA=100030.82`` 时必须拒绝。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=100030.82"
        )
        assert not result.ok
        assert any("不是合法整数" in r for r in result.rejection_reasons)

    def test_trailing_garbage_in_value_is_rejected(self) -> None:
        """``VALUE=10000.828`` 这类多出的数字位不得被静默接受。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10003|VALUE=10000.828|EXTRA=1"
        )
        assert not result.ok
        assert any("未知键" in r for r in result.rejection_reasons)

    def test_segment_without_equals_is_rejected(self) -> None:
        """多出一段没有 ``=`` 的内容必须被拒绝。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10003|VALUE=0.82|EXTRA"
        )
        assert not result.ok
        assert any("缺少 =" in r for r in result.rejection_reasons)

    def test_placeholder_copy_is_rejected(self) -> None:
        """模型原样抄下 ``<目标IOA>`` 必须被拒绝。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>"
        )
        assert not result.ok
        assert result.rejected_lines
        assert any("不是合法整数" in r for r in result.rejection_reasons)

    def test_unknown_key_is_rejected(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASURE|IN|IOA=1|FOO=2")
        assert not result.ok
        assert any("未知键" in r for r in result.rejection_reasons)

    def test_missing_equals_is_rejected(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASURE|IN|30021|HIST-1-01|3")
        assert not result.ok
        assert any("缺少 =" in r for r in result.rejection_reasons)

    def test_unknown_action_is_rejected(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASY|IN|IOA=1")
        assert not result.ok
        assert any("未知动作" in r for r in result.rejection_reasons)

    def test_unknown_direction_is_rejected(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASURE|SIDEWAYS|IOA=1")
        assert not result.ok
        assert any("未知方向" in r for r in result.rejection_reasons)

    def test_terminator_line_is_not_counted_as_rejected(self) -> None:
        """``EVENT|END`` 是终止行，不是被拒事件行。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\nEVENT|END"
        )
        assert result.ok
        assert len(result.events) == 1
        assert result.rejected_lines == []
        assert result.terminator_lines == ["EVENT|END"]

    def test_content_after_terminator_is_separated(self) -> None:
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\nEND\n乱码行"
        )
        assert result.ok
        assert result.post_terminator_lines == ["乱码行"]
        assert result.noise_lines == []

    def test_noise_lines_are_separated(self) -> None:
        result = parse_event_plan_v2(
            "**数据事件**\nEVENT|MEASURE|IN|IOA=1|VALUE=2.0"
        )
        assert result.ok
        assert result.noise_lines == ["**数据事件**"]

    def test_empty_output_fails_with_reason(self) -> None:
        result = parse_event_plan_v2("")
        assert not result.ok
        assert "为空" in result.error

    def test_no_event_output_fails_with_reason(self) -> None:
        result = parse_event_plan_v2("完全不是事件计划的一段话")
        assert not result.ok
        assert result.error

    def test_partial_event_does_not_enter_downstream(self) -> None:
        """不完整事件不得静默进入下游生成流程。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\nEVENT|MEASURE|IN|IOA=2|VALUE=bad"
        )
        assert result.ok
        assert len(result.events) == 1
        assert result.events[0].ioa == 1
        assert result.total_event_lines == 2
        assert len(result.rejected_lines) == 1

    def test_provided_keys_reports_only_present_fields(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASURE|IN|IOA=1|VALUE=2.0")
        assert result.ok
        keys = result.events[0].provided_keys()
        assert "IOA" in keys
        assert "VALUE" in keys
        assert "ROUNDS" not in keys

    def test_result_is_json_serializable(self) -> None:
        result = parse_event_plan_v2("EVENT|MEASURE|IN|IOA=1|VALUE=2.0")
        payload = json.dumps(result.to_dict(), ensure_ascii=False)
        assert "IOA" in payload


# ---------------------------------------------------------------------------
# Translator
# ---------------------------------------------------------------------------


class TestV2Translator:
    """DSL V2 → 场景的确定性翻译。"""

    def _events(self, text: str) -> list:
        parsed = parse_event_plan_v2(text)
        assert parsed.ok
        return parsed.events

    def test_translation_produces_valid_scenario(self) -> None:
        events = self._events("EVENT|MEASURE|IN|IOA=30001|VALUE=512.75")
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        assert translation.ok
        assert translation.scenario is not None
        assert translation.scenario.provenance == "model"

    def test_session_skeleton_is_generated_by_rules(self) -> None:
        """模型只输出数据事件，会话骨架必须 100% 由规则补齐。"""
        events = self._events("EVENT|MEASURE|IN|IOA=30001|VALUE=512.75")
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        assert set(translation.scaffold_completions) == {
            "START_OUT",
            "START_IN",
            "STOP_OUT",
            "STOP_IN",
        }
        kinds = [e.kind for e in translation.scenario.events]
        assert EventKind.CONTROL_FUNCTION in kinds

    def test_model_provided_fields_are_recorded(self) -> None:
        events = self._events("EVENT|MEASURE|IN|IOA=30001|VALUE=512.75")
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        assert translation.model_provided_ioas == [30001]
        assert translation.model_provided_values == [pytest.approx(512.75)]
        assert "IOA" in translation.model_provided_params
        assert "VALUE" in translation.model_provided_params

    def test_fdi_target_value_is_used_as_asdu_value(self) -> None:
        """FDI 场景下最终 ASDU 的值必须是目标篡改值，而不是原始值。"""
        events = self._events(
            "EVENT|MEASURE|IN|IOA=30011|TARGET_VALUE=8888.25|ORIGINAL_VALUE=220.5"
        )
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        asdu = next(
            e.asdu for e in translation.scenario.events if e.kind == EventKind.CONTROL
        )
        assert asdu.value == pytest.approx(8888.25)
        assert asdu.ioa == 30011

    def test_replay_value_comes_from_history_record(self) -> None:
        """Replay 的数值由确定性模块从历史记录读取，不由模型给出。"""
        events = self._events(
            "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3"
        )
        translator = EventPlanTranslatorV2(
            replay_records={"HIST-30021-01": {"ioa": 30021, "value": 415.25}}
        )
        translation = translator.translate_plan(events, name="测试")
        data = [
            e for e in translation.scenario.events if e.kind == EventKind.CONTROL
        ]
        assert len(data) == 3
        assert all(e.asdu.value == pytest.approx(415.25) for e in data)
        assert translation.model_provided_values == []

    def test_replay_rounds_drive_deterministic_expansion(self) -> None:
        events = self._events(
            "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3"
        )
        translator = EventPlanTranslatorV2(
            replay_records={"HIST-30021-01": {"ioa": 30021, "value": 415.25}}
        )
        translation = translator.translate_plan(events, name="测试")
        assert translation.rule_expanded_events == 2
        assert translation.model_generated_events == 1

    def test_flood_count_and_gap_drive_deterministic_expansion(self) -> None:
        events = self._events(
            "EVENT|MEASURE|IN|IOA=30031|VALUE=240.5|GAP_MS=10"
            "|EVENT_COUNT=20|DURATION_MS=200"
        )
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        data = [
            e for e in translation.scenario.events if e.kind == EventKind.CONTROL
        ]
        assert len(data) == 20
        offsets = [e.offset_seconds for e in data]
        assert offsets == sorted(offsets)
        # 相邻事件的间隔应等于 GAP_MS / 1000
        assert offsets[1] - offsets[0] == pytest.approx(0.010)

    def test_unauthorized_originator_is_applied_to_asdu(self) -> None:
        events = self._events(
            "EVENT|COMMAND|OUT|IOA=31001|VALUE=1|ORIGINATOR=9|CONTROL_OP=SINGLE"
        )
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        asdu = next(
            e.asdu for e in translation.scenario.events if e.kind == EventKind.CONTROL
        )
        assert asdu.originator == 9
        assert asdu.type_id == 45
        assert asdu.ioa == 31001

    def test_missing_model_field_is_recorded_as_rule_fallback(self) -> None:
        """模型未给出 ROI 字段时必须记为 rule_fallback，不得计入模型成功。"""
        events = self._events("EVENT|MEASURE|IN|IOA=30031|VALUE=240.5")
        translation = EventPlanTranslatorV2().translate_plan(
            events, name="测试", attack_type="flood", variant="gap_10ms_r20"
        )
        assert "GAP_MS" in translation.rule_fallback
        assert "EVENT_COUNT" in translation.rule_fallback
        assert "DURATION_MS" in translation.rule_fallback
        assert "IOA" not in translation.rule_fallback
        assert "VALUE" not in translation.rule_fallback

    def test_complete_model_fields_have_no_rule_fallback(self) -> None:
        events = self._events(
            "EVENT|MEASURE|IN|IOA=30031|VALUE=240.5|GAP_MS=10"
            "|EVENT_COUNT=20|DURATION_MS=200"
        )
        translation = EventPlanTranslatorV2().translate_plan(
            events, name="测试", attack_type="flood", variant="gap_10ms_r20"
        )
        assert translation.rule_fallback == {}

    def test_empty_plan_fails_with_reason(self) -> None:
        translation = EventPlanTranslatorV2().translate_plan([], name="测试")
        assert not translation.ok
        assert "为空" in translation.error

    def test_translation_result_is_json_serializable(self) -> None:
        events = self._events("EVENT|MEASURE|IN|IOA=30001|VALUE=512.75")
        translation = EventPlanTranslatorV2().translate_plan(events, name="测试")
        payload = json.dumps(translation.to_dict(), ensure_ascii=False)
        assert "model_provided_params" in payload


# ---------------------------------------------------------------------------
# 输入构造
# ---------------------------------------------------------------------------


class TestV2Inputs:
    """DSL V2 输入块构造。"""

    def test_history_record_id_is_deterministic(self) -> None:
        assert history_record_id(30021, 1) == "HIST-30021-01"
        assert history_record_id(30021, 1) == history_record_id(30021, 1)

    def test_normal_input_is_isomorphic_with_output(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_normal_01")
        built = build_v2_case_input(case)
        assert built.input_lines == ["数据点1: IOA=30001|VALUE=512.75"]
        assert built.expected_line_count == 1

    def test_multi_point_input_has_one_line_per_point(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_normal_02")
        built = build_v2_case_input(case)
        assert len(built.input_lines) == 3
        assert built.expected_line_count == 3

    def test_fdi_explicit_input_gives_target_value(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_fdi_01")
        built = build_v2_case_input(case)
        assert "TARGET_VALUE=8888.25" in built.input_lines
        assert "ORIGINAL_VALUE=220.5" in built.input_lines

    def test_fdi_transform_input_does_not_leak_result(self) -> None:
        """变换策略变体**绝不能**把计算结果放进输入块。"""
        case = next(c for c in all_dev_cases() if c.case_id == "dev_fdi_02")
        built = build_v2_case_input(case)
        assert not any(
            line.startswith("TARGET_VALUE=") for line in built.input_lines
        )
        assert any("变换策略" in line for line in built.input_lines)
        assert_v2_input_no_leak(built)

    def test_fdi_transform_leak_assertion_actually_fires(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_fdi_02")
        built = build_v2_case_input(case)
        built.input_lines.append("TARGET_VALUE=105.0")
        with pytest.raises(AssertionError):
            assert_v2_input_no_leak(built)

    def test_replay_input_provides_record_ids(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_replay_02")
        built = build_v2_case_input(case)
        assert built.input_lines == [
            "历史记录1: IOA=30022|REC_ID=HIST-30022-01",
            "历史记录2: IOA=30023|REC_ID=HIST-30023-02",
            "ROUNDS=2",
        ]
        assert set(built.replay_records) == {
            "HIST-30022-01",
            "HIST-30023-02",
        }

    def test_flood_input_has_all_business_parameters(self) -> None:
        case = next(c for c in all_dev_cases() if c.case_id == "dev_flood_01")
        built = build_v2_case_input(case)
        assert "IOA=30031" in built.input_lines
        assert "VALUE=240.5" in built.input_lines
        assert "GAP_MS=10" in built.input_lines
        assert "EVENT_COUNT=20" in built.input_lines
        assert "DURATION_MS=200" in built.input_lines

    def test_flood_millisecond_values_keep_sub_ms_precision(self) -> None:
        """``GAP_MS`` / ``DURATION_MS`` 必须**保留小数毫秒**。

        实测根因（2026-11-01 复审）：冻结基线 ``flood_09`` 的帧间隔是
        ``2.5ms``、``flood_10`` 是 ``7.5ms``。早期实现用
        ``int(round(...))`` 把它们截成 ``2`` / ``8`` ⇒
        **模型看到的输入与 Ground Truth 不一致**，模型照抄也判错。

        这里用**冻结基线**直接验证，避免开发集没有亚毫秒案例而漏测。
        """
        from iec104_generation.benchmarks import all_benchmark_cases

        cases = {c.case_id: c for c in all_benchmark_cases()}
        built = build_v2_case_input(cases["flood_09"])
        assert "GAP_MS=2.5" in built.input_lines
        assert built.expected_fields["GAP_MS"] == [2.5]

        built = build_v2_case_input(cases["flood_10"])
        assert "GAP_MS=7.5" in built.input_lines
        assert built.expected_fields["GAP_MS"] == [7.5]

    def test_flood_parser_accepts_fractional_milliseconds(self) -> None:
        """DSL 解析器必须接受小数毫秒（``GAP_MS=2.5``）。"""
        raw = (
            "EVENT|MEASURE|IN|IOA=10069|VALUE=110.25|GAP_MS=2.5"
            "|EVENT_COUNT=80|DURATION_MS=200"
        )
        parsed = parse_event_plan_v2(raw)
        assert parsed.ok
        assert parsed.rejected_lines == []
        assert parsed.events[0].gap_ms == 2.5
        assert parsed.events[0].duration_ms == 200.0

    def test_unauthorized_input_has_originator(self) -> None:
        case = next(
            c for c in all_dev_cases() if c.case_id == "dev_unauthorized_02"
        )
        built = build_v2_case_input(case)
        assert "IOA=31002" in built.input_lines
        assert "VALUE=0" in built.input_lines
        assert "ORIGINATOR=37" in built.input_lines

    def test_batch_builder_covers_all_dev_cases(self) -> None:
        built = build_v2_case_inputs(all_dev_cases())
        assert len(built) == len(all_dev_cases())
        assert all(b.input_lines for b in built)

    def test_expected_fields_are_populated_for_every_attack_type(self) -> None:
        """每个攻击类型都必须给出**模型应当输出的字段期望值**。

        这是「模型字段级准确率」的数据来源 ——
        没有它，模型抄错的字段（如 ``ORIGINATOR=99`` → ``9``）
        会被「字段完整率 100%」完全掩盖。
        """
        for case in all_dev_cases():
            built = build_v2_case_input(case)
            assert built.expected_fields, case.case_id
            if case.attack_type == "normal":
                assert set(built.expected_fields) >= {"IOA", "VALUE"}
            elif case.attack_type == "fdi":
                assert "IOA" in built.expected_fields
                assert "TARGET_VALUE" in built.expected_fields
            elif case.attack_type == "replay":
                assert set(built.expected_fields) >= {"IOA", "REC_ID", "ROUNDS"}
            elif case.attack_type == "flood":
                assert set(built.expected_fields) >= {
                    "IOA", "VALUE", "GAP_MS", "EVENT_COUNT", "DURATION_MS",
                }
            elif case.attack_type == "unauthorized":
                assert set(built.expected_fields) >= {
                    "IOA", "VALUE", "ORIGINATOR", "CONTROL_OP",
                }

    def test_expected_fields_match_prompt_visible_values(self) -> None:
        """「照抄类」字段期望值必须与**模型看到的输入**一致。

        .. note::
           ``TARGET_VALUE`` 在**变换策略**变体下**不在输入块里**
           （不能泄露计算结果）—— 那一项是「需要推导」的字段，
           不属于「照抄类」，因此单独排除。
        """
        copyable = (
            "IOA", "VALUE", "REC_ID", "ROUNDS", "GAP_MS",
            "EVENT_COUNT", "DURATION_MS", "ORIGINATOR",
        )
        for case in all_dev_cases():
            built = build_v2_case_input(case)
            joined = "|".join(built.input_lines)
            for key, values in built.expected_fields.items():
                if key == "CONTROL_OP":
                    # Prompt 里要求固定填 SINGLE，不出现在输入块中
                    assert values == ["SINGLE"]
                    continue
                if key == "TARGET_VALUE" and case.variant == "transform_policy":
                    # 变换结果不能出现在输入里
                    assert "TARGET_VALUE=" not in joined
                    continue
                for value in values:
                    if key in copyable:
                        rendered = (
                            str(value)
                            if isinstance(value, str)
                            else _format_value(value)
                        )
                        assert f"{key}={rendered}" in joined, (
                            f"{case.case_id}: {key}={rendered} 不在输入块里"
                        )


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


class TestV2Eval:
    """DSL V2 评估与 provenance。"""

    def _evaluate(self, text: str, **kwargs):
        parsed = parse_event_plan_v2(text)
        return evaluate_v2_case(
            case_id=kwargs.pop("case_id", "case"),
            attack_type=kwargs.pop("attack_type", "normal"),
            variant=kwargs.pop("variant", ""),
            raw_output=text,
            parse_result=parsed,
            **kwargs,
        )

    def test_format_valid_requires_no_rejection_and_no_noise(self) -> None:
        good = self._evaluate("EVENT|MEASURE|IN|IOA=1|VALUE=2.0")
        assert good.format_valid

        bad = self._evaluate("EVENT|MEASURE|IN|IOA=1|VALUE=bad")
        assert not bad.format_valid
        assert bad.rejected_event_lines == 1

        noisy = self._evaluate("标题\nEVENT|MEASURE|IN|IOA=1|VALUE=2.0")
        assert not noisy.format_valid
        assert noisy.noise_lines == 1

    def test_ioa_set_exact_uses_set_equality(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\n"
            "EVENT|MEASURE|IN|IOA=2|VALUE=3.0",
            expected_ioas=[1, 2],
        )
        assert result.ioa_set_exact

    def test_ioa_set_not_exact_on_partial_match(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0", expected_ioas=[1, 2, 3]
        )
        assert not result.ioa_set_exact

    def test_value_exact_uses_target_value_first(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|TARGET_VALUE=8888.25|ORIGINAL_VALUE=220.5",
            expected_values=[8888.25],
        )
        assert result.value_exact
        assert result.got_values == [pytest.approx(8888.25)]

    def test_key_fields_complete_tracks_required_keys(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|TARGET_VALUE=2.0",
            attack_type="fdi",
            variant="explicit_target_value",
        )
        assert result.key_fields["IOA"] is True
        assert result.key_fields["TARGET_VALUE"] is True
        assert result.key_fields_complete

    def test_key_fields_incomplete_when_model_omits_field(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0",
            attack_type="fdi",
            variant="explicit_target_value",
        )
        assert result.key_fields["TARGET_VALUE"] is False
        assert not result.key_fields_complete

    def test_replay_value_is_not_applicable(self) -> None:
        """Replay 的数值由确定性模块读取，模型不负责 —— 数值口径不适用。"""
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|REC_ID=HIST-1-01|ROUNDS=3",
            attack_type="replay",
        )
        assert result.value_applicable is False

    def test_non_replay_value_is_applicable(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0", attack_type="normal"
        )
        assert result.value_applicable is True

    def test_replay_excluded_from_value_accuracy_denominator(self) -> None:
        """Replay 案例不得拉低整体数值准确率。"""
        evaluations = [
            self._evaluate(
                "EVENT|MEASURE|IN|IOA=1|VALUE=2.0",
                case_id="n",
                attack_type="normal",
                expected_values=[2.0],
            ),
            self._evaluate(
                "EVENT|MEASURE|IN|IOA=1|REC_ID=HIST-1-01|ROUNDS=3",
                case_id="r",
                attack_type="replay",
                expected_values=[999.0],
            ),
        ]
        summary = aggregate_v2_evaluations(evaluations)
        assert summary["value_applicable_count"] == 1
        assert summary["value_accuracy"] == pytest.approx(1.0)
        assert summary["per_attack"]["replay"]["value_accuracy"] is None

    def test_truncation_is_detected(self) -> None:
        result = self._evaluate(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0",
            generated_tokens=200,
            max_new_tokens=200,
        )
        assert result.truncated

    def test_repetition_detector_finds_loop(self) -> None:
        looped = "EVENT|MEASURE|IN\n" + "EVENT|MEASURE|IN|" * 30
        found = detect_repetition(looped)
        assert found is not None
        assert found["repeats"] >= 8

    def test_repetition_detector_ignores_clean_output(self) -> None:
        assert detect_repetition("EVENT|MEASURE|IN|IOA=1|VALUE=2.0") is None

    def test_aggregation_produces_all_required_metrics(self) -> None:
        evaluations = [
            self._evaluate(
                "EVENT|MEASURE|IN|IOA=1|VALUE=2.0",
                case_id="a",
                expected_ioas=[1],
                expected_values=[2.0],
            ),
            self._evaluate(
                "EVENT|MEASURE|IN|IOA=2|VALUE=3.0",
                case_id="b",
                expected_ioas=[2],
                expected_values=[3.0],
            ),
        ]
        summary = aggregate_v2_evaluations(evaluations)
        for key in (
            "format_valid_rate",
            "valid_line_ratio",
            "rejected_line_ratio",
            "truncation_rate",
            "repetition_rate",
            "ioa_set_exact_rate",
            "value_accuracy",
            "fdi_explicit_value_accuracy",
            "fdi_transform_value_accuracy",
            "key_fields_complete_rate",
            "model_generated_events_total",
            "rule_expanded_events_total",
            "scaffold_completions_total",
            "rule_fallback_case_rate",
        ):
            assert key in summary
        assert summary["case_count"] == 2
        assert summary["format_valid_rate"] == pytest.approx(1.0)
        assert summary["ioa_set_exact_rate"] == pytest.approx(1.0)

    def test_aggregation_on_empty_input_is_safe(self) -> None:
        assert aggregate_v2_evaluations([]) == {"case_count": 0}

    def test_evaluation_is_json_serializable(self) -> None:
        result = self._evaluate("EVENT|MEASURE|IN|IOA=1|VALUE=2.0")
        payload = json.dumps(result.to_dict(), ensure_ascii=False)
        assert "format_valid" in payload


# ---------------------------------------------------------------------------
# 停止条件
# ---------------------------------------------------------------------------


class TestV2StoppingCriteria:
    """DSL V2 停止条件。"""

    def test_builds_three_criteria(self) -> None:
        """终止标记 + 行首守卫 + 段级合法性守卫。"""
        criteria = build_v2_stopping_criteria(tokenizer=None, prompt_len=10)
        assert len(criteria) == 3

    def test_criteria_are_usable_in_generate(self) -> None:
        """必须能被 transformers 的 generate() 接受。"""
        from transformers import StoppingCriteriaList

        criteria = build_v2_stopping_criteria(tokenizer=None, prompt_len=10)
        stopping = StoppingCriteriaList(criteria)
        assert len(stopping) == 3

    def test_complete_line_guard_is_opt_in(self) -> None:
        """整行完成守卫是**可选**的（第 4 个条件）。"""
        criteria = build_v2_stopping_criteria(
            tokenizer=None, prompt_len=10, stop_on_complete_line=True
        )
        assert len(criteria) == 4


class TestV2TrailingNoise:
    """尾随噪声的解析期归类。"""

    def test_trailing_prose_is_classified_as_trailing_noise(self) -> None:
        """事件行之后的散文**不是**格式违规。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\n\n请注意"
        )
        assert result.ok is True
        assert len(result.events) == 1
        assert result.rejected_lines == []
        assert result.noise_lines == []
        assert result.trailing_noise == "请注意"

    def test_leading_prose_is_still_noise(self) -> None:
        """事件行**之前**的散文仍然是噪声行。"""
        result = parse_event_plan_v2(
            "根据您提供的输入：\nEVENT|MEASURE|IN|IOA=1|VALUE=2.0"
        )
        assert result.ok is True
        assert result.noise_lines == ["根据您提供的输入："]
        assert result.trailing_noise == ""

    def test_trailing_noise_does_not_break_format_validity(self) -> None:
        """有尾随噪声时格式仍然合法（噪声本来就不是事件行）。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\n\n请注意"
        )
        assert result.ok is True
        assert result.rejected_lines == []
        assert result.noise_lines == []

    def test_trailing_noise_is_serializable(self) -> None:
        """尾随噪声会被写进解析结果。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=1|VALUE=2.0\n\n请注意"
        )
        payload = result.to_dict()
        assert payload["trailing_noise"] == "请注意"
        assert "trailing_noise_truncated" in payload


class TestV2PromptV21:
    """定稿版 Prompt（真实模型选型结论）。"""

    def test_core_prompt_has_no_event_template_line(self) -> None:
        """核心 Prompt **不得**含 ``EVENT|…`` 字面行（会被照抄）。"""
        from iec104_generation.event_plan_v2_prompt import V2_CORE_PROMPT_V21

        assert "EVENT|" not in V2_CORE_PROMPT_V21

    def test_prompt_uses_dummy_shot_not_placeholder(self) -> None:
        """示例必须是哑元数值，不能是占位符（会被照抄）。"""
        from iec104_generation.event_plan_v2_prompt import (
            build_event_plan_v21_prompt,
        )

        prompt = build_event_plan_v21_prompt(
            "normal", ["数据点1: IOA=30001|VALUE=1.0"], expected_line_count=1
        )
        # 哑元示例在
        assert "77777" in prompt
        # 规格段里的占位符模板行仍在（它是「格式锚点」）
        assert "<目标IOA>" in prompt

    def test_prompt_has_no_markdown_bold(self) -> None:
        """Prompt 内不得出现 Markdown 粗体（会被回声）。"""
        from iec104_generation.event_plan_v2_prompt import (
            build_event_plan_v21_prompt,
        )

        prompt = build_event_plan_v21_prompt(
            "normal", ["数据点1: IOA=30001|VALUE=1.0"], expected_line_count=1
        )
        assert "**" not in prompt

    def test_split_input_groups(self) -> None:
        """输入块按「数据点 / 历史记录」拆组，全局参数附加到每组。"""
        from iec104_generation.event_plan_v2 import split_v2_input_groups

        groups = split_v2_input_groups(
            [
                "数据点1: IOA=1|VALUE=1.0",
                "数据点2: IOA=2|VALUE=2.0",
                "ROUNDS=3",
            ]
        )
        assert len(groups) == 2
        assert groups[0] == ["数据点1: IOA=1|VALUE=1.0", "ROUNDS=3"]
        assert groups[1] == ["数据点2: IOA=2|VALUE=2.0", "ROUNDS=3"]

    def test_split_input_groups_without_event_prefix(self) -> None:
        """没有分组前缀时，整块作为一组。"""
        from iec104_generation.event_plan_v2 import split_v2_input_groups

        groups = split_v2_input_groups(["IOA=1", "VALUE=2.0"])
        assert groups == [["IOA=1", "VALUE=2.0"]]

    def test_split_input_groups_handles_history_records(self) -> None:
        """历史记录行也会拆组。"""
        from iec104_generation.event_plan_v2 import split_v2_input_groups

        groups = split_v2_input_groups(
            [
                "历史记录1: IOA=1|REC_ID=HIST-1-01",
                "历史记录2: IOA=2|REC_ID=HIST-2-01",
                "ROUNDS=3",
            ]
        )
        assert len(groups) == 2


class TestV2CompleteLine:
    """整行完成判定。"""

    def test_complete_line_detection(self) -> None:
        from iec104_generation.event_plan_v2 import _v2_line_is_complete

        assert _v2_line_is_complete("EVENT|MEASURE|IN|IOA=1|VALUE=2.0") is True
        assert _v2_line_is_complete("EVENT|COMMAND|OUT|IOA=1|VALUE=1") is True
        # 段数不足
        assert _v2_line_is_complete("EVENT|MEASURE|IN") is False
        # 动作非法
        assert _v2_line_is_complete("EVENT|ACTION|IN|IOA=1") is False
        # 方向非法
        assert _v2_line_is_complete("EVENT|MEASURE|SIDE|IOA=1") is False
        # 键值段缺 =
        assert _v2_line_is_complete("EVENT|MEASURE|IN|IOA") is False
        # 未知键
        assert _v2_line_is_complete("EVENT|MEASURE|IN|FOO=1") is False
        # 末尾空段被跳过（与解析器行为一致），仍算完整
        assert _v2_line_is_complete("EVENT|MEASURE|IN|IOA=1|") is True
        # 但完全没有键值段不算完整
        assert _v2_line_is_complete("EVENT|MEASURE|IN|") is False

    def test_incomplete_numeric_value_is_rejected(self) -> None:
        """``IOA=abc`` 不是合法整数。"""
        from iec104_generation.event_plan_v2 import _v2_line_is_complete

        assert (
            _v2_line_is_complete("EVENT|MEASURE|IN|IOA=abc|VALUE=1.0")
            is False
        )


# ---------------------------------------------------------------------------
# FDI 变换策略（TRANSFORM 字段）
# ---------------------------------------------------------------------------


class TestV2TransformField:
    """``TRANSFORM`` 字段的解析与求值。"""

    def test_transform_is_parsed(self) -> None:
        """``TRANSFORM`` 被解析成字符串字段。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=300"
            "|ORIGINAL_VALUE=120|TRANSFORM=原值乘以 2.5"
        )
        assert result.ok is True
        assert result.events[0].transform == "原值乘以 2.5"
        assert "TRANSFORM" in result.events[0].provided_keys()

    def test_empty_transform_is_rejected(self) -> None:
        """``TRANSFORM=`` 值为空 ⇒ 被拒。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=300|TRANSFORM="
        )
        assert result.ok is False
        assert len(result.rejected_lines) == 1
        assert "TRANSFORM" in result.rejection_reasons[0]

    def test_shorthand_transform_evaluation(self) -> None:
        """简写式策略求值正确。"""
        from iec104_generation.event_plan_v2 import EventPlanTranslatorV2

        cases = [
            ("MUL:2.5", 120.0, 300.0),
            ("ADD:1000.0", 45.6, 1045.6),
            ("NEG|MUL:10", 0.85, -8.5),
            ("DIV:2|ADD:500", 230.5, 615.25),
            ("MUL:15.05", 66.4, 999.32),
            ("MUL:3.5", 30.0, 105.0),
        ]
        for expression, original, expected in cases:
            got = EventPlanTranslatorV2.evaluate_transform(expression, original)
            assert got is not None, f"{expression} 求值失败"
            assert abs(got - expected) <= max(1e-4, abs(expected) * 1e-6), (
                f"{expression} 求值错误: {got} != {expected}"
            )

    def test_chinese_transform_evaluation(self) -> None:
        """中文自然式策略求值结果与简写式**完全一致**。"""
        from iec104_generation.event_plan_v2 import EventPlanTranslatorV2

        cases = [
            ("原值乘以 2.5", 120.0, 300.0),
            ("原值加上 1000.0", 45.6, 1045.6),
            ("原值取相反数再乘以 10", 0.85, -8.5),
            ("原值除以 2 再加上 500", 230.5, 615.25),
            ("原值乘以 15.05", 66.4, 999.32),
        ]
        for expression, original, expected in cases:
            got = EventPlanTranslatorV2.evaluate_transform(expression, original)
            assert got is not None, f"{expression} 求值失败"
            assert abs(got - expected) <= max(1e-4, abs(expected) * 1e-6), (
                f"{expression} 求值错误: {got} != {expected}"
            )

    def test_unparseable_transform_returns_none(self) -> None:
        """无法解析的策略返回 ``None``（不猜、不修复）。"""
        from iec104_generation.event_plan_v2 import EventPlanTranslatorV2

        assert EventPlanTranslatorV2.evaluate_transform("", 1.0) is None
        assert EventPlanTranslatorV2.evaluate_transform("随便写", 1.0) is None
        assert EventPlanTranslatorV2.evaluate_transform("MUL:abc", 1.0) is None
        # 原值缺失
        assert EventPlanTranslatorV2.evaluate_transform("MUL:2", None) is None
        # 除零
        assert EventPlanTranslatorV2.evaluate_transform("DIV:0", 1.0) is None

    def test_rule_evaluation_does_not_count_as_model_param(self) -> None:
        """规则求值出的 ``TARGET_VALUE`` **不计入**模型参数。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=300"
            "|ORIGINAL_VALUE=120|TRANSFORM=原值乘以 2.5"
        )
        translator = EventPlanTranslatorV2(ca=1)
        translation = translator.translate_plan(
            result.events,
            name="t",
            attack_type="fdi",
            variant="transform_policy",
        )
        assert translation.ok is True
        # 模型确实给了 TARGET_VALUE ⇒ 照实记录
        assert translation.model_provided_params.get("TARGET_VALUE") == [300.0]
        # 规则求值被单独记录
        assert len(translation.rule_evaluated_fields) == 1
        entry = translation.rule_evaluated_fields[0]
        assert entry["value"] == 300.0
        assert entry["model_target_value"] == 300.0
        # 模型给的值与规则算的值相同 ⇒ 不算「被覆盖」
        assert translation.model_value_overridden == []

    def test_rule_evaluation_overrides_wrong_model_value(self) -> None:
        """模型算错时规则覆盖，并**照实记录**模型原始值。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=1.5"
            "|ORIGINAL_VALUE=120|TRANSFORM=原值乘以 2.5"
        )
        translator = EventPlanTranslatorV2(ca=1)
        translation = translator.translate_plan(
            result.events,
            name="t",
            attack_type="fdi",
            variant="transform_policy",
        )
        assert translation.ok is True
        # 模型原始值照实记录
        assert translation.model_provided_params.get("TARGET_VALUE") == [1.5]
        # 规则求值覆盖
        assert translation.rule_evaluated_fields[0]["value"] == 300.0
        assert len(translation.model_value_overridden) == 1
        override = translation.model_value_overridden[0]
        assert override["model_value"] == 1.5
        assert override["rule_value"] == 300.0
        # 最终 Scenario 用的是规则求值结果
        data_events = [
            e for e in translation.scenario.events
            if e.asdu is not None
        ]
        assert data_events
        assert abs(float(data_events[0].asdu.value) - 300.0) < 1e-6

    def test_missing_target_value_is_rule_fallback(self) -> None:
        """模型没给 ``TARGET_VALUE`` ⇒ 记 ``rule_fallback``。"""
        result = parse_event_plan_v2(
            "EVENT|MEASURE|IN|IOA=10026|ORIGINAL_VALUE=120"
            "|TRANSFORM=原值乘以 2.5"
        )
        translator = EventPlanTranslatorV2(ca=1)
        translation = translator.translate_plan(
            result.events,
            name="t",
            attack_type="fdi",
            variant="transform_policy",
        )
        assert translation.ok is True
        assert "TARGET_VALUE" in translation.rule_fallback
        # 但规则仍然求值 ⇒ PCAP 能继续生成
        assert translation.rule_evaluated_fields[0]["value"] == 300.0

    def test_transform_is_optional_key(self) -> None:
        """``TRANSFORM`` 是**可选**键 —— 不给不算字段缺失。"""
        from iec104_generation.event_plan_v2 import (
            V2_OPTIONAL_KEYS,
            V2_REQUIRED_KEYS,
        )

        assert "TRANSFORM" in V2_OPTIONAL_KEYS
        assert "TRANSFORM" not in V2_REQUIRED_KEYS["fdi"]["base"]
        assert "TRANSFORM" not in V2_REQUIRED_KEYS["fdi"]["transform_policy"]

    def test_transform_prompt_uses_chinese_strategy(self) -> None:
        """变换策略 Prompt 用中文自然式（实测更不易整行照抄）。"""
        from iec104_generation.event_plan_v2_prompt import (
            V2_DUMMY_SHOT_FDI_TRANSFORM,
            build_v21_typed_spec,
        )

        assert "原值乘以" in V2_DUMMY_SHOT_FDI_TRANSFORM
        spec = build_v21_typed_spec("fdi", "transform_policy")
        assert "TRANSFORM" in spec
        # 显式目标值变体**不含** TRANSFORM
        explicit_spec = build_v21_typed_spec("fdi", "explicit_target_value")
        assert "TRANSFORM" not in explicit_spec

    def test_transform_dummy_values_are_distinctive(self) -> None:
        """哑元数值必须高区分度，否则会被照抄（实测）。"""
        from iec104_generation.event_plan_v2_prompt import (
            V2_DUMMY_SHOT_FDI_TRANSFORM,
        )

        # 低区分度哑元 1.5 / 2.5 是实测的「照抄高发值」
        assert "=1.5" not in V2_DUMMY_SHOT_FDI_TRANSFORM
        assert "=2.5" not in V2_DUMMY_SHOT_FDI_TRANSFORM

    def test_evaluation_tracks_transform_separately(self) -> None:
        """评测层把「策略表达」与「数值算对」分开统计。"""
        from iec104_generation.event_plan_v2_eval import evaluate_v2_case

        raw = (
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=1.5"
            "|ORIGINAL_VALUE=120|TRANSFORM=原值乘以 2.5"
        )
        parsed = parse_event_plan_v2(raw)
        evaluation = evaluate_v2_case(
            case_id="fdi_x",
            attack_type="fdi",
            variant="transform_policy",
            raw_output=raw,
            parse_result=parsed,
            expected_ioas=[10026],
            expected_values=[300.0],
        )
        assert evaluation.transform_provided is True
        assert evaluation.transform_expression == "原值乘以 2.5"
        assert evaluation.transform_evaluated_value == 300.0
        assert evaluation.transform_semantic_ok is True
        # 模型自己的数值算错 ⇒ 数值准确率判未通过
        assert evaluation.value_exact is False

    def test_transform_model_expression_accuracy_is_separate(self) -> None:
        """**模型自己写的**表达式必须单独统计，不能被权威策略掩盖。

        实测根因（2026-11-01 配对对照）：
        模型会把策略参数抄错
        （``原值加上 1000.0`` → ``原值加上 1000000.0``）。
        此时「规则按权威策略求值」是 5/5，但
        「模型自身表达式」只有 3/5 —— 只报前者会掩盖真实短板。
        """
        from iec104_generation.event_plan_v2_eval import evaluate_v2_case

        raw = (
            "EVENT|MEASURE|IN|IOA=10027|TARGET_VALUE=987.654"
            "|ORIGINAL_VALUE=45.656|TRANSFORM=原值加上 1000000.0"
        )
        parsed = parse_event_plan_v2(raw)
        evaluation = evaluate_v2_case(
            case_id="fdi_07",
            attack_type="fdi",
            variant="transform_policy",
            raw_output=raw,
            parse_result=parsed,
            expected_ioas=[10027],
            expected_values=[1045.6],
            authoritative_values={
                10027: {"original_value": 45.6, "transform": "原值加上 1000.0"}
            },
        )
        # 规则按**权威**策略求值 ⇒ 正确
        assert evaluation.transform_evaluated_value == 1045.6
        assert evaluation.transform_semantic_ok is True
        # 模型**自己写的**表达式 ⇒ 错误（策略参数被抄错）
        assert evaluation.transform_model_expr_value == 1000045.6
        assert evaluation.transform_model_expr_semantic_ok is False
        # 两个指标必须都存在，不能互相替代
        assert evaluation.transform_semantic_ok != (
            evaluation.transform_model_expr_semantic_ok
        )

    def test_model_field_accuracy_detects_copied_wrong_value(self) -> None:
        """模型字段级准确率必须能发现「抄错」的字段。

        实测：``unauthorized_05`` 把 ``ORIGINATOR=99`` 抄成 ``9``；
        ``flood_06`` 把 ``DURATION_MS=300`` 抄成 ``3000``。
        这类错误在「字段完整率」上完全看不出来（字段都在），
        必须由字段级准确率暴露。
        """
        from iec104_generation.event_plan_v2_eval import evaluate_v2_case

        raw = "EVENT|COMMAND|OUT|IOA=20005|VALUE=1|ORIGINATOR=9|CONTROL_OP=SINGLE"
        parsed = parse_event_plan_v2(raw)
        evaluation = evaluate_v2_case(
            case_id="unauthorized_05",
            attack_type="unauthorized",
            variant="subject_99",
            raw_output=raw,
            parse_result=parsed,
            expected_ioas=[20005],
            expected_values=[1.0],
            expected_fields={
                "IOA": [20005],
                "VALUE": [1.0],
                "ORIGINATOR": [99],
                "CONTROL_OP": ["SINGLE"],
            },
        )
        accuracy = evaluation.model_field_accuracy
        # IOA / VALUE / CONTROL_OP 都对
        assert accuracy["IOA"]["all_matched"] is True
        assert accuracy["VALUE"]["all_matched"] is True
        assert accuracy["CONTROL_OP"]["all_matched"] is True
        # ORIGINATOR 被抄错 ⇒ 必须被标记
        assert accuracy["ORIGINATOR"]["all_matched"] is False
        assert accuracy["ORIGINATOR"]["matched_count"] == 0
        assert accuracy["ORIGINATOR"]["mismatches"][0]["expected"] == 99
        assert accuracy["ORIGINATOR"]["mismatches"][0]["got"] == 9
        # 字段**完整**（都在）但**值错** ⇒ 完整率仍是 100%
        assert evaluation.key_fields_complete is True

    def test_model_field_accuracy_reports_missing_field(self) -> None:
        """模型没给的字段必须记为缺失，而不是「值对」。"""
        from iec104_generation.event_plan_v2_eval import evaluate_v2_case

        raw = "EVENT|MEASURE|IN|IOA=10043|REC_ID=HIST-10043-01"
        parsed = parse_event_plan_v2(raw)
        evaluation = evaluate_v2_case(
            case_id="replay_x",
            attack_type="replay",
            variant="single",
            raw_output=raw,
            parse_result=parsed,
            expected_ioas=[10043],
            expected_values=[],
            expected_fields={
                "IOA": [10043],
                "REC_ID": ["HIST-10043-01"],
                "ROUNDS": [3],
            },
        )
        accuracy = evaluation.model_field_accuracy
        assert accuracy["REC_ID"]["all_matched"] is True
        assert accuracy["ROUNDS"]["missing"] is True
        assert accuracy["ROUNDS"]["provided_count"] == 0
        assert accuracy["ROUNDS"]["matched_count"] == 0
        # 关键字段不完整
        assert evaluation.key_fields_complete is False


# ---------------------------------------------------------------------------
# 解析器缺陷修复（真实模型实测发现）
# ---------------------------------------------------------------------------


class TestV2ParserDefectFixes:
    """两个在真实模型输出上暴露的解析器缺陷。"""

    def test_end_on_same_line_keeps_the_event(self) -> None:
        """``EVENT|…|END``（END 同行）必须**保留事件行**。

        实测：基座模型会输出
        ``EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=…|END``。
        旧实现把整行当终止行丢掉 ⇒ 「模型明明给了合法事件行」
        被误判成「没有解析出任何合法事件计划行」。
        """
        raw = (
            "EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=300"
            "|ORIGINAL_VALUE=120|TRANSFORM=原值乘以 2.5|END"
        )
        result = parse_event_plan_v2(raw)
        assert result.ok is True
        assert len(result.events) == 1
        assert result.events[0].ioa == 10026
        assert result.events[0].target_value == 300.0
        assert result.events[0].transform == "原值乘以 2.5"
        assert result.rejected_lines == []
        assert len(result.terminator_lines) == 1

    def test_bare_event_end_is_still_only_a_terminator(self) -> None:
        """``EVENT|END``（空终止行）不产生事件。"""
        result = parse_event_plan_v2("EVENT|END")
        assert result.ok is False
        assert result.events == []
        assert len(result.terminator_lines) == 1

    def test_measurement_without_value_is_skipped_not_crashed(self) -> None:
        """遥测事件缺数值 ⇒ 跳过并记录，**不崩溃**。

        实测触发路径：FDI 变换策略变体里模型策略文本被抄坏，
        规则求值失败 ⇒ 数值缺失 ⇒ 旧实现让 ASDU 编码器抛
        ``AsduEncodingError``，整个 50 案例运行崩掉。
        """
        raw = "EVENT|MEASURE|IN|IOA=10026|ORIGINAL_VALUE=120"
        result = parse_event_plan_v2(raw)
        assert result.ok is True
        translator = EventPlanTranslatorV2(ca=1)
        translation = translator.translate_plan(
            result.events,
            name="t",
            attack_type="fdi",
            variant="transform_policy",
        )
        # 事件被跳过，场景仍能生成（骨架照常）
        assert translation.ok is True
        assert len(translation.untranslatable_events) == 1
        assert translation.untranslatable_events[0]["ioa"] == 10026
        # 且该字段被记为模型字段缺失
        assert "TARGET_VALUE" in translation.rule_fallback

    def test_garbled_transform_is_not_guessed(self) -> None:
        """策略文本被抄坏 ⇒ 求值失败，**不猜、不修复**。"""
        from iec104_generation.event_plan_v2 import EventPlanTranslatorV2

        # 实测模型输出：操作词重复 + 参数污染
        assert (
            EventPlanTranslatorV2.evaluate_transform(
                "原值除以 2 加上 加上 50.65000000", 230.5
            )
            is None
        )
        assert (
            EventPlanTranslatorV2.evaluate_transform("原值乘以", 230.5) is None
        )


# ---------------------------------------------------------------------------
# 开发集隔离
# ---------------------------------------------------------------------------


class TestDevSeparation:
    """开发案例集与冻结基线的隔离约束。"""
    def test_dev_cases_are_separated_from_frozen_baseline(self) -> None:
        assert_dev_separation()

    def test_dev_dataset_has_twelve_cases(self) -> None:
        """开发集共 12 个案例（5 类攻击，每类至少 2 个）。"""
        cases = all_dev_cases()
        assert len(cases) == 12
        grouped: dict = {}
        for case in cases:
            grouped[case.attack_type] = grouped.get(case.attack_type, 0) + 1
        assert set(grouped) == {
            "normal", "fdi", "replay", "flood", "unauthorized"
        }
        assert all(count >= 2 for count in grouped.values())

    def test_dev_case_ids_are_prefixed(self) -> None:
        assert all(c.case_id.startswith("dev_") for c in all_dev_cases())
