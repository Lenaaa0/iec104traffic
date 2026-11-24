"""TrafficLLM ↔ IEC104 集成阶段的测试。

覆盖范围：

* :mod:`iec104_generation.scenarios` —— 5 类攻击场景的输入 / 输出 / 预期断言；
* :mod:`iec104_generation.event_plan` —— 事件计划解析与确定性翻译；
* :mod:`iec104_generation.trafficllm_backend` —— 兼容垫片、权重清点、
  离线后端；
* :mod:`iec104_generation.llm_adapter` —— 适配器的两条生成路径与 Fixture 入口；
* :mod:`iec104_generation.quality_eval` —— 三层质量评估；
* :mod:`iec104_generation.experiments` —— A/B/C/D 四组对比实验。

.. note::
   **这些测试不加载真实模型权重。**
   真实推理的验证结果记录在
   ``docs/TRAFFICLLM_IEC104_INTEGRATION_AUDIT.md`` 与
   ``output/iec104_integration/model_inference_records.json``。
   需要真实推理的测试以 ``pytest.mark.model`` 标记，
   默认跳过（``-m "not model"``）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iec104_generation.event_plan import (
    EventPlanTranslator,
    PlanAction,
    build_event_plan_prompt,
    parse_event_plan,
)
from iec104_generation.event_validator import validate_scenario_dict
from iec104_generation.experiments import ComparativeExperiment, ExperimentGroup
from iec104_generation.llm_adapter import (
    EchoBackend,
    GenerationOutcome,
    JsonExtractor,
    TrafficLLMAdapter,
)
from iec104_generation.quality_eval import (
    evaluate_attack_behavior,
    evaluate_model_output,
)
from iec104_generation.scenarios import (
    AttackType,
    ReplaySource,
    ScenarioBuilder,
    ScenarioSpec,
    TelemetryPoint,
    default_telemetry,
    standard_expectations,
    standard_specs,
)
from iec104_generation.schema import AttackCategory, EventKind
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    HexPayloadBackend,
    InferenceRecord,
    ScriptedBackend,
    default_peft_paths,
    inventory_weights,
    load_prefix_tuning_weights,
    patch_chatglm_generation,
    patch_chatglm_tokenizer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "chatglm2" / "chatglm2-6b"
PEFT_ROOT = PROJECT_ROOT / "models" / "chatglm2" / "peft"


# ---------------------------------------------------------------------------
# 场景规格
# ---------------------------------------------------------------------------


class TestScenarioSpecs:
    """5 类攻击场景的声明式输入。"""

    def test_five_attack_types_are_defined(self) -> None:
        specs = standard_specs()
        assert set(specs.keys()) == {
            AttackType.NORMAL.value,
            AttackType.FDI.value,
            AttackType.REPLAY.value,
            AttackType.FLOOD.value,
            AttackType.UNAUTHORIZED.value,
        }

    def test_all_scenarios_share_same_target_devices(self) -> None:
        """对比实验要求「相同目标设备、相同测试条件」。"""
        specs = standard_specs()
        targets = {(s.target_device, s.target_ip, s.target_port) for s in specs.values()}
        sources = {(s.source_device, s.source_ip, s.source_port) for s in specs.values()}
        assert len(targets) == 1
        assert len(sources) == 1

    def test_specs_are_serializable(self) -> None:
        specs = standard_specs()
        for spec in specs.values():
            data = spec.to_dict()
            assert json.loads(json.dumps(data, ensure_ascii=False))["attack_type"]

    def test_expectations_cover_all_scenarios(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        assert set(specs.keys()) == set(expectations.keys())


# ---------------------------------------------------------------------------
# 场景构建
# ---------------------------------------------------------------------------


class TestScenarioBuilder:
    """规则生成的 5 类场景。"""

    @pytest.mark.parametrize("attack_type", list(AttackType))
    def test_scenario_passes_schema_and_semantic_validation(self, attack_type: str) -> None:
        spec = standard_specs()[attack_type]
        scenario = ScenarioBuilder("rule").build(spec)
        result = validate_scenario_dict(scenario.to_dict())
        assert result.ok, [str(i) for i in result.errors]

    @pytest.mark.parametrize("attack_type", list(AttackType))
    def test_scenario_is_protocol_valid_category(self, attack_type: str) -> None:
        spec = standard_specs()[attack_type]
        scenario = ScenarioBuilder("rule").build(spec)
        assert scenario.category == AttackCategory.PROTOCOL_VALID

    @pytest.mark.parametrize("attack_type", list(AttackType))
    def test_provenance_is_not_model(self, attack_type: str) -> None:
        """规则生成的结果绝不能被标成模型生成。"""
        spec = standard_specs()[attack_type]
        scenario = ScenarioBuilder("rule").build(spec)
        assert scenario.provenance == "rule"

    def test_normal_scenario_contains_expected_ioas(self) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("rule").build(spec)
        ioas = [
            e.asdu.ioa
            for e in scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        ]
        assert set(ioas) == {100, 101, 102, 103}

    def test_fdi_modifies_only_target_ioa(self) -> None:
        spec = standard_specs()[AttackType.FDI.value]
        scenario = ScenarioBuilder("rule").build(spec)
        pairs = {
            e.asdu.ioa: e.asdu.value
            for e in scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        }
        baseline = {
            p.ioa: p.value for p in default_telemetry()
        }
        changed = [ioa for ioa, value in pairs.items() if baseline.get(ioa) != value]
        assert changed == [100]
        assert pairs[100] == 9999.0

    def test_replay_repeats_historical_asdu(self) -> None:
        spec = standard_specs()[AttackType.REPLAY.value]
        builder = ScenarioBuilder("rule")
        scenario = builder.build(spec)
        values = [
            e.asdu.value
            for e in scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        ]
        # 4 个遥测点 × 3 轮 = 12 条，且每个值出现 3 次
        assert len(values) == 12
        assert len(set(values)) == 4
        assert all(values.count(v) == 3 for v in set(values))

    def test_replay_source_extracts_from_existing_scenario(self) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        builder = ScenarioBuilder("rule")
        normal = builder.build_normal(spec)
        source = ReplaySource.from_scenario(normal)
        assert len(source) == 4
        assert all(r["ioa"] in (100, 101, 102, 103) for r in source.records)

    def test_replay_source_select_limits_records(self) -> None:
        source = ReplaySource.from_points(default_telemetry())
        assert len(source.select(2)) == 2
        assert len(source.select()) == 4

    def test_flood_controls_frequency_and_duration(self) -> None:
        spec = standard_specs()[AttackType.FLOOD.value]
        scenario = ScenarioBuilder("rule").build(spec)
        data_events = [e for e in scenario.events if e.kind == EventKind.CONTROL]
        offsets = [e.offset_seconds for e in data_events]
        gaps = [b - a for a, b in zip(offsets, offsets[1:])]
        assert len(data_events) == 160  # 40 轮 × 4 个遥测点
        mean_gap = sum(gaps) / len(gaps)
        # 轮内均匀分布：单帧间隔 = 轮间隔 / 每轮帧数
        assert mean_gap == pytest.approx(
            spec.flood_interval / len(spec.telemetry), rel=1e-6
        )
        assert scenario.duration_seconds == pytest.approx(
            spec.flood_interval * spec.flood_repetitions, rel=1e-6
        )

    def test_unauthorized_command_is_protocol_legal_but_business_abnormal(self) -> None:
        spec = standard_specs()[AttackType.UNAUTHORIZED.value]
        scenario = ScenarioBuilder("rule").build(spec)
        commands = [
            e
            for e in scenario.events
            if e.kind == EventKind.CONTROL
            and e.asdu is not None
            and e.asdu.type_id == 45
        ]
        assert len(commands) == 1
        command = commands[0]
        assert command.asdu.ioa == 300
        assert command.asdu.originator == 7  # 越权主体
        assert command.direction.value == "control_to_monitor"

    def test_manual_provenance_is_allowed(self) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("manual").build(spec)
        assert scenario.provenance == "manual"
        assert validate_scenario_dict(scenario.to_dict()).ok

    def test_invalid_provenance_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            ScenarioBuilder("model")

    def test_unknown_attack_type_is_rejected(self) -> None:
        spec = ScenarioSpec()
        spec.attack_type = "not_a_type"  # type: ignore[assignment]
        with pytest.raises(ValueError):
            ScenarioBuilder("rule").build(spec)


# ---------------------------------------------------------------------------
# 事件计划
# ---------------------------------------------------------------------------


class TestEventPlanParsing:
    """事件计划解析。"""

    def test_parses_canonical_plan(self) -> None:
        text = (
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\n"
            "EVENT: <ACK> <OUT>\n"
            "EVENT: <STOP> <OUT>\n"
            "EVENT: <STOP> <IN>"
        )
        result = parse_event_plan(text)
        assert result.ok
        assert [e.action for e in result.events] == [
            PlanAction.START,
            PlanAction.START,
            PlanAction.MEASURE,
            PlanAction.ACK,
            PlanAction.STOP,
            PlanAction.STOP,
        ]
        measure = result.events[2]
        assert measure.ioa == 100
        assert measure.value == pytest.approx(230.5)
        assert measure.direction == "IN"

    def test_rejects_invalid_lines_without_dropping_silently(self) -> None:
        result = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <FLY> <SIDEWAYS>\n"
            "随机噪声行\n"
            "EVENT: <STOP> <IN>"
        )
        assert result.ok
        assert len(result.events) == 2
        assert len(result.rejected_lines) == 2

    def test_empty_output_fails_with_reason(self) -> None:
        result = parse_event_plan("")
        assert not result.ok
        assert "为空" in result.error

    def test_output_without_events_fails_with_reason(self) -> None:
        result = parse_event_plan("完全不是事件计划的一段话")
        assert not result.ok
        assert result.error

    def test_prompt_contains_format_contract(self) -> None:
        prompt = build_event_plan_prompt("测试场景")
        assert "EVENT: <动作> <方向>" in prompt
        assert "测试场景" in prompt
        assert "示例1" in prompt


class TestEventPlanTranslator:
    """事件计划 → 完整场景的确定性翻译。"""

    def _plan(self) -> list:
        parsed = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\n"
            "EVENT: <ACK> <OUT>\n"
            "EVENT: <STOP> <OUT>\n"
            "EVENT: <STOP> <IN>"
        )
        assert parsed.ok
        return parsed.events

    def test_translation_produces_valid_scenario(self) -> None:
        translation = EventPlanTranslator().translate_plan(self._plan(), name="测试")
        assert translation.ok
        assert translation.scenario is not None
        assert validate_scenario_dict(translation.scenario.to_dict()).ok

    def test_translation_preserves_model_provided_ioa_and_value(self) -> None:
        translation = EventPlanTranslator().translate_plan(self._plan(), name="测试")
        assert translation.model_provided_ioas == [100]
        assert translation.model_provided_values == [pytest.approx(230.5)]

    def test_translation_marks_provenance_as_model(self) -> None:
        translation = EventPlanTranslator().translate_plan(self._plan(), name="测试")
        assert translation.scenario.provenance == "model"

    def test_translation_fills_protocol_fields_deterministically(self) -> None:
        translation = EventPlanTranslator().translate_plan(self._plan(), name="测试")
        assert translation.deterministic_fields > 0
        scenario = translation.scenario
        measure = next(
            e for e in scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        )
        assert measure.asdu.ca == 1
        assert measure.asdu.cot == 3
        assert measure.asdu.type_id == 13  # 浮点 → 短浮点测量值

    def test_command_becomes_single_command_asdu(self) -> None:
        parsed = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <COMMAND> <OUT> IOA=300 VALUE=1\n"
            "EVENT: <STOP> <OUT>\n"
            "EVENT: <STOP> <IN>"
        )
        translation = EventPlanTranslator().translate_plan(parsed.events, name="测试")
        command = next(
            e for e in translation.scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        )
        assert command.asdu.type_id == 45
        assert command.asdu.ioa == 300
        assert command.asdu.value == 1
        assert command.asdu.cot == 6

    def test_out_of_range_value_is_clamped_not_dropped(self) -> None:
        parsed = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <COMMAND> <OUT> IOA=300 VALUE=99\n"
            "EVENT: <STOP> <OUT>\n"
            "EVENT: <STOP> <IN>"
        )
        translation = EventPlanTranslator().translate_plan(parsed.events, name="测试")
        command = next(
            e for e in translation.scenario.events
            if e.kind == EventKind.CONTROL and e.asdu is not None
        )
        assert command.asdu.value == 1  # 裁剪到合法范围，而不是丢弃事件


# ---------------------------------------------------------------------------
# 后端
# ---------------------------------------------------------------------------


class TestTrafficLLMBackend:
    """真实推理后端的可离线验证部分。"""

    def test_tokenizer_patch_is_idempotent(self) -> None:
        class Fake:
            def _pad(self, encoded_inputs, max_length=None, padding_strategy=None,
                     pad_to_multiple_of=None, return_attention_mask=None):
                return ("padded", encoded_inputs)

        assert patch_chatglm_tokenizer(Fake) is True
        assert patch_chatglm_tokenizer(Fake) is False

    def test_tokenizer_patch_accepts_padding_side(self) -> None:
        class Fake:
            def _pad(self, encoded_inputs, max_length=None, padding_strategy=None,
                     pad_to_multiple_of=None, return_attention_mask=None):
                return ("padded", encoded_inputs)

        patch_chatglm_tokenizer(Fake)
        result = Fake()._pad([1], padding_side="right")
        assert result[0] == "padded"

    def test_generation_patch_is_idempotent(self) -> None:
        class Fake:
            pass

        assert patch_chatglm_generation(Fake) is True
        assert patch_chatglm_generation(Fake) is False

    def test_generation_patch_disables_dynamic_cache(self) -> None:
        class Fake:
            pass

        patch_chatglm_generation(Fake)
        assert Fake._supports_default_dynamic_cache() is False

    def test_load_prefix_tuning_weights_requires_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_prefix_tuning_weights(object(), str(tmp_path))

    def test_load_prefix_tuning_weights_rejects_wrong_checkpoint(
        self, tmp_path: Path
    ) -> None:
        import torch

        torch.save({"transformer.weight": torch.zeros(1)}, tmp_path / "pytorch_model.bin")
        with pytest.raises(ValueError):
            load_prefix_tuning_weights(object(), str(tmp_path))

    def test_scripted_backend_records_device_marker(self) -> None:
        backend = ScriptedBackend(["hello"])
        assert backend.generate("prompt") == "hello"
        assert backend.last_record.device == "scripted"

    def test_scripted_backend_requires_outputs(self) -> None:
        with pytest.raises(ValueError):
            ScriptedBackend([])

    def test_hex_payload_backend_is_marked_as_control(self) -> None:
        backend = HexPayloadBackend()
        backend.generate("PROMPT")
        assert backend.last_record.device == "degraded_control"

    def test_inference_record_serializes(self) -> None:
        record = InferenceRecord(prompt="p", raw_output="r", latency_seconds=1.5)
        data = record.to_dict()
        assert data["latency_seconds"] == 1.5
        assert data["prompt"] == "p"

    def test_chatglm2_backend_defaults(self) -> None:
        backend = ChatGLM2Backend(model_path="/nonexistent")
        assert backend.device == "cuda"
        assert backend.pre_seq_len == 128
        assert backend.last_record is None


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="模型权重不存在")
class TestWeightInventory:
    """权重清点（只读文件系统，不加载模型）。"""

    def test_base_model_has_seven_shards(self) -> None:
        inventory = inventory_weights(str(MODEL_PATH), str(PEFT_ROOT))
        assert inventory.base_shard_count == 7

    def test_base_model_lacks_prefix_encoder(self) -> None:
        """基座权重不含 prefix_encoder —— 必须加载 PEFT 才有意义。"""
        inventory = inventory_weights(str(MODEL_PATH), str(PEFT_ROOT))
        assert inventory.base_has_prefix_encoder is False

    def test_peft_checkpoints_are_discovered(self) -> None:
        inventory = inventory_weights(str(MODEL_PATH), str(PEFT_ROOT))
        assert len(inventory.peft_checkpoints) >= 5

    def test_no_iec104_checkpoint_exists(self) -> None:
        """当前仓库没有 IEC104 专用 PEFT —— 这是一个必须如实记录的事实。"""
        inventory = inventory_weights(str(MODEL_PATH), str(PEFT_ROOT))
        assert inventory.has_iec104_checkpoint is False

    def test_default_peft_paths_are_resolvable(self) -> None:
        paths = default_peft_paths(str(PEFT_ROOT))
        assert "instruction" in paths
        for path in paths.values():
            assert Path(path, "pytorch_model.bin").exists()


# ---------------------------------------------------------------------------
# 适配器
# ---------------------------------------------------------------------------


class TestJsonExtractor:
    """JSON 提取器。"""

    def test_extracts_plain_json(self) -> None:
        result = JsonExtractor.extract('{"a": 1}')
        assert result.ok
        assert result.data == {"a": 1}

    def test_strips_markdown_fence(self) -> None:
        result = JsonExtractor.extract('```json\n{"a": 1}\n```')
        assert result.ok
        assert result.data == {"a": 1}

    def test_extracts_embedded_json(self) -> None:
        result = JsonExtractor.extract('好的，结果如下：{"a": 1} 以上。')
        assert result.ok
        assert result.data == {"a": 1}

    def test_rejects_non_json(self) -> None:
        result = JsonExtractor.extract("这不是 JSON")
        assert not result.ok
        assert result.error

    def test_rejects_empty(self) -> None:
        result = JsonExtractor.extract("")
        assert not result.ok
        assert "为空" in result.error

    def test_records_cleaning_steps(self) -> None:
        result = JsonExtractor.extract('```json\n{"a": 1,}\n```')
        assert result.ok
        assert result.cleaning_steps


class TestAdapter:
    """适配器的两条生成路径。"""

    def test_generate_without_backend_raises(self) -> None:
        adapter = TrafficLLMAdapter()
        with pytest.raises(RuntimeError):
            adapter.generate("描述")

    def test_generate_event_plan_without_backend_raises(self) -> None:
        adapter = TrafficLLMAdapter()
        with pytest.raises(RuntimeError):
            adapter.generate_event_plan("描述")

    def test_event_plan_path_produces_model_provenance(self) -> None:
        backend = ScriptedBackend(
            [
                "EVENT: <START> <OUT>\n"
                "EVENT: <START> <IN>\n"
                "EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\n"
                "EVENT: <ACK> <OUT>\n"
                "EVENT: <STOP> <OUT>\n"
                "EVENT: <STOP> <IN>"
            ]
        )
        adapter = TrafficLLMAdapter(backend=backend)
        outcome = adapter.generate_event_plan("测试描述")
        assert outcome.ok
        assert outcome.mode == "event_plan"
        assert outcome.provenance == "model"
        assert outcome.scenario.provenance == "model"
        assert outcome.model_provided_ioas == [100]

    def test_event_plan_path_records_backend_metrics(self) -> None:
        backend = ScriptedBackend(["EVENT: <START> <OUT>"], latency=1.25)
        adapter = TrafficLLMAdapter(backend=backend)
        outcome = adapter.generate_event_plan("描述")
        assert outcome.latency_seconds == pytest.approx(1.25)

    def test_event_plan_path_reports_parse_failure(self) -> None:
        backend = ScriptedBackend(["完全不是事件计划"])
        adapter = TrafficLLMAdapter(backend=backend)
        outcome = adapter.generate_event_plan("描述")
        assert not outcome.ok
        assert "解析失败" in outcome.error
        assert outcome.scenario is None

    def test_json_path_reports_extraction_failure(self) -> None:
        backend = ScriptedBackend(["这不是 JSON"])
        adapter = TrafficLLMAdapter(backend=backend)
        outcome = adapter.generate("描述")
        assert not outcome.ok
        assert "JSON 提取失败" in outcome.error

    def test_json_path_marks_provenance_as_model(self) -> None:
        payload = {
            "name": "测试",
            "category": "protocol_valid",
            "source_device": "A",
            "target_device": "B",
            "source_ip": "10.0.0.1",
            "target_ip": "10.0.0.2",
            "source_port": 5000,
            "target_port": 2404,
            "events": [
                {
                    "kind": "control_function",
                    "direction": "control_to_monitor",
                    "offset_seconds": 0.0,
                    "control_function": {"function": 1, "test": False},
                }
            ],
        }
        backend = ScriptedBackend([json.dumps(payload, ensure_ascii=False)])
        adapter = TrafficLLMAdapter(backend=backend)
        outcome = adapter.generate("描述")
        assert outcome.ok
        assert outcome.scenario.provenance == "model"

    def test_echo_backend_is_not_json(self) -> None:
        adapter = TrafficLLMAdapter(backend=EchoBackend())
        outcome = adapter.generate("描述")
        assert not outcome.ok
        assert "JSON 提取失败" in outcome.error

    def test_fixture_path_is_marked_as_fixture(self, tmp_path: Path) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("rule").build(spec)
        path = tmp_path / "fixture.json"
        scenario.save(path)

        adapter = TrafficLLMAdapter()
        outcome = adapter.from_fixture(path)
        assert outcome.ok
        assert outcome.provenance == "fixture"
        assert outcome.scenario.provenance == "fixture"
        assert outcome.mode == "fixture"

    def test_fixture_path_rejects_invalid_fixture(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"name": "x"}), encoding="utf-8")
        adapter = TrafficLLMAdapter()
        outcome = adapter.from_fixture(path)
        assert not outcome.ok
        assert outcome.provenance == "fixture"

    def test_save_writes_scenario_and_validation_report(self, tmp_path: Path) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("rule").build(spec)
        path = tmp_path / "scenario.json"
        scenario.save(path)

        adapter = TrafficLLMAdapter()
        outcome = adapter.from_fixture(path)
        out = tmp_path / "out.json"
        adapter.save(outcome, out)
        assert out.exists()
        report = out.with_suffix(".validation.json")
        assert report.exists()
        payload = json.loads(report.read_text(encoding="utf-8"))
        assert payload["provenance"] == "fixture"

    def test_save_rejects_failed_outcome(self, tmp_path: Path) -> None:
        adapter = TrafficLLMAdapter()
        with pytest.raises(ValueError):
            adapter.save(GenerationOutcome(), tmp_path / "x.json")


# ---------------------------------------------------------------------------
# 质量评估
# ---------------------------------------------------------------------------


class TestQualityEvaluation:
    """三层质量评估。"""

    def test_model_output_quality_for_rule_scenario(self) -> None:
        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("rule").build(spec)
        outcome = GenerationOutcome(
            scenario=scenario,
            validation=validate_scenario_dict(scenario.to_dict()),
            provenance="rule",
            mode="rule",
        )
        quality = evaluate_model_output(
            outcome, spec, standard_expectations()[AttackType.NORMAL.value]
        )
        assert quality.schema_valid
        assert quality.target_device_correct
        assert quality.target_ioa_correct
        assert quality.business_value_correct

    def test_attack_behavior_detects_fdi_modification(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        builder = ScenarioBuilder("rule")
        baseline = builder.build_normal(specs[AttackType.NORMAL.value])
        fdi = builder.build(specs[AttackType.FDI.value])
        quality = evaluate_attack_behavior(
            fdi, specs[AttackType.FDI.value], expectations[AttackType.FDI.value], baseline
        )
        assert quality.modified_expected_ioa
        assert quality.value_matches_strategy
        assert quality.expected_behavior_present
        assert quality.score == pytest.approx(1.0)

    def test_attack_behavior_detects_replay_duplicate(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        scenario = ScenarioBuilder("rule").build(specs[AttackType.REPLAY.value])
        quality = evaluate_attack_behavior(
            scenario,
            specs[AttackType.REPLAY.value],
            expectations[AttackType.REPLAY.value],
        )
        assert quality.expected_behavior_present

    def test_attack_behavior_detects_flood_frequency(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        scenario = ScenarioBuilder("rule").build(specs[AttackType.FLOOD.value])
        quality = evaluate_attack_behavior(
            scenario,
            specs[AttackType.FLOOD.value],
            expectations[AttackType.FLOOD.value],
        )
        assert quality.actual_frequency_hz >= 100.0
        assert quality.frequency_correct
        assert quality.expected_behavior_present

    def test_attack_behavior_detects_unauthorized_command(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        scenario = ScenarioBuilder("rule").build(specs[AttackType.UNAUTHORIZED.value])
        quality = evaluate_attack_behavior(
            scenario,
            specs[AttackType.UNAUTHORIZED.value],
            expectations[AttackType.UNAUTHORIZED.value],
        )
        assert quality.expected_behavior_present

    def test_unauthorized_behavior_requires_anomalous_originator(self) -> None:
        """只存在命令帧**不足以**判定未授权控制 —— 必须有越权的 OA。

        这是一个真实存在的判定漏洞：如果 OA 是合法的默认主站 0，
        那么这条命令在业务上并不越权，不能算「产生了预期的攻击行为」。
        """
        from iec104_generation.event_plan import EventPlanTranslator, parse_event_plan
        from iec104_generation.schema import EventKind

        specs = standard_specs()
        expectations = standard_expectations()
        spec = specs[AttackType.UNAUTHORIZED.value]

        # 用合法主站 OA=0 翻译同样的命令
        plan = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <COMMAND> <OUT> IOA=300 VALUE=1\n"
            "EVENT: <ACK> <OUT>"
        )
        assert plan.ok
        translation = EventPlanTranslator(
            ca=spec.ca, interval=0.01, originator=0
        ).translate_plan(plan.events, name="合法主站命令")
        assert translation.ok
        scenario = translation.scenario
        assert scenario is not None

        commands = [
            e
            for e in scenario.events
            if e.kind == EventKind.CONTROL
            and e.asdu is not None
            and e.asdu.type_id == 45
        ]
        assert len(commands) == 1
        assert commands[0].asdu.originator == 0  # 合法主站，不是越权主体

        quality = evaluate_attack_behavior(
            scenario, spec, expectations[AttackType.UNAUTHORIZED.value]
        )
        # 协议合法，但**业务上没有越权** → 不应判定为产生了攻击行为
        assert not quality.expected_behavior_present

    def test_event_plan_translator_applies_originator_from_policy(self) -> None:
        """发起者地址由攻击策略给定（模型不表达 OA）。"""
        from iec104_generation.event_plan import EventPlanTranslator, parse_event_plan
        from iec104_generation.schema import EventKind

        plan = parse_event_plan(
            "EVENT: <START> <OUT>\n"
            "EVENT: <START> <IN>\n"
            "EVENT: <COMMAND> <OUT> IOA=300 VALUE=1\n"
            "EVENT: <ACK> <OUT>"
        )
        assert plan.ok
        translation = EventPlanTranslator(ca=1, interval=0.01, originator=7).translate_plan(
            plan.events, name="越权命令"
        )
        assert translation.ok
        scenario = translation.scenario
        assert scenario is not None
        commands = [
            e
            for e in scenario.events
            if e.kind == EventKind.CONTROL
            and e.asdu is not None
            and e.asdu.type_id == 45
        ]
        assert len(commands) == 1
        assert commands[0].asdu.originator == 7

    def test_normal_scenario_is_not_flagged_as_attack(self) -> None:
        specs = standard_specs()
        expectations = standard_expectations()
        scenario = ScenarioBuilder("rule").build(specs[AttackType.NORMAL.value])
        quality = evaluate_attack_behavior(
            scenario,
            specs[AttackType.NORMAL.value],
            expectations[AttackType.NORMAL.value],
        )
        assert quality.expected_behavior_present  # 正常遥测行为存在
        assert quality.modified_expected_ioa  # 正常场景没有篡改目标 IOA


# ---------------------------------------------------------------------------
# 对比实验
# ---------------------------------------------------------------------------


class TestComparativeExperiment:
    """A/B/C/D 四组对比实验。"""

    def test_group_a_generates_all_scenarios(self) -> None:
        experiment = ComparativeExperiment()
        experiment.build_baseline()
        summary = experiment.run_group_a()
        assert summary.group == ExperimentGroup.A_RULE
        assert len(summary.runs) == 5
        assert all(r.structured_success for r in summary.runs)
        assert all(r.protocol_overall_rate == pytest.approx(1.0) for r in summary.runs)

    def test_group_d_generates_all_scenarios(self) -> None:
        experiment = ComparativeExperiment()
        experiment.build_baseline()
        summary = experiment.run_group_d()
        assert summary.group == ExperimentGroup.D_MANUAL_STRUCTURED
        assert len(summary.runs) == 5
        assert all(r.structured_success for r in summary.runs)
        assert all(r.provenance == "manual" for r in summary.runs)

    def test_group_b_records_failure_without_fixing(self) -> None:
        experiment = ComparativeExperiment()
        experiment.build_baseline()
        summary = experiment.run_group_b()
        assert summary.group == ExperimentGroup.B_DIRECT_HEX
        assert all(r.provenance == "degraded_control" for r in summary.runs)
        # B 组不做修复，协议合规率不应被「修好」
        assert all(r.protocol_overall_rate == 0.0 for r in summary.runs)

    def test_group_b_uses_degraded_control_without_backend(self) -> None:
        """没有真实后端时，B 组退化为受控对照，且**明确标注**。"""
        experiment = ComparativeExperiment()
        summary = experiment.run_group_b()
        assert all(r.provenance == "degraded_control" for r in summary.runs)
        assert summary.uses_real_model is False
        assert "不是" in summary.note

    def test_group_c_with_scripted_backend(self) -> None:
        backend = ScriptedBackend(
            [
                "EVENT: <START> <OUT>\n"
                "EVENT: <START> <IN>\n"
                "EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\n"
                "EVENT: <ACK> <OUT>\n"
                "EVENT: <STOP> <OUT>\n"
                "EVENT: <STOP> <IN>"
            ]
        )
        adapter = TrafficLLMAdapter(backend=backend)
        experiment = ComparativeExperiment(adapter=adapter)
        experiment.build_baseline()
        summary = experiment.run_group_c()
        assert summary.group == ExperimentGroup.C_LLM_STRUCTURED
        assert len(summary.runs) == 5

    def test_run_all_produces_four_groups(self) -> None:
        experiment = ComparativeExperiment()
        report = experiment.run_all()
        assert len(report["groups"]) == 4
        assert set(report["comparison"].keys()) == {"A", "B", "C", "D"}
        assert report["config"]["scenario_types"]

    def test_all_groups_share_same_scenario_types(self) -> None:
        experiment = ComparativeExperiment()
        report = experiment.run_all()
        for group in report["groups"]:
            assert [r["attack_type"] for r in group["runs"]] == report["config"][
                "scenario_types"
            ]


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


class TestEndToEndIntegration:
    """场景 → PCAP → 评估的端到端链路。"""

    @pytest.mark.parametrize("attack_type", list(AttackType))
    def test_scenario_produces_compliant_pcap(self, attack_type: str, tmp_path: Path) -> None:
        from iec104_generation.flow_validator import FlowValidator
        from iec104_generation.pcap_writer import read_pcap, write_pcap
        from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder

        spec = standard_specs()[attack_type]
        scenario = ScenarioBuilder("rule").build(spec)

        builder = TcpFlowBuilder(
            client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
            server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        )
        packets = builder.build_scenario_flow(scenario)
        pcap_path = write_pcap(packets, tmp_path / "flow.pcap")

        assert pcap_path.exists()
        reread = read_pcap(pcap_path)
        assert len(reread) == len(packets)

        report = FlowValidator().validate_flow(reread, 0, scenario=scenario)
        assert report.overall_rate == pytest.approx(1.0), [
            i.to_dict() for i in report.flow_issues
        ]

    def test_pcap_contains_both_directions(self, tmp_path: Path) -> None:
        from iec104_generation.pcap_writer import read_pcap, write_pcap
        from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder

        spec = standard_specs()[AttackType.NORMAL.value]
        scenario = ScenarioBuilder("rule").build(spec)
        builder = TcpFlowBuilder(
            client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
            server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        )
        packets = builder.build_scenario_flow(scenario)
        pcap_path = write_pcap(packets, tmp_path / "flow.pcap")

        directions = {
            (pkt["IP"].src, int(pkt["TCP"].sport)) for pkt in read_pcap(pcap_path)
        }
        assert len(directions) == 2

    def test_cli_scenarios_command_runs(self, tmp_path: Path) -> None:
        from iec104_generation.cli import main

        exit_code = main(["scenarios", "--outdir", str(tmp_path / "scenarios")])
        assert exit_code == 0
        assert (tmp_path / "scenarios" / "quality_report.json").exists()
        assert (tmp_path / "scenarios" / "evaluation_report.json").exists()
        for attack_type in AttackType:
            case = tmp_path / "scenarios" / attack_type.value
            assert (case / "flow.pcap").exists()
            assert (case / "scenario.json").exists()

    def test_cli_experiment_command_runs(self, tmp_path: Path) -> None:
        from iec104_generation.cli import main

        out = tmp_path / "experiment.json"
        exit_code = main(["experiment", "--out", str(out)])
        assert exit_code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert len(report["groups"]) == 4
