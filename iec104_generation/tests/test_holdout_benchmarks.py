"""``semantic-holdout-v1.0`` 留出集的**验证测试**。

这些测试确保留出集在**推理开始之前**满足全部前置条件：

* 数量与分布（5 类各 30 例，FDI 显式 / 变换各 15 例）；
* 与冻结基线 / 开发集的**零直接重复**（5 个独立维度）；
* 输入保真度（模型看到的输入 == Ground Truth）；
* 变换策略求值的**独立交叉验证**（期望值是人工字面算术给出的）；
* 数据集 SHA256 的**稳定性**（冻结后不可漂移）；
* 全部案例都能被既有 DSL V2 输入构造器与规则引擎正确消费。
"""

from __future__ import annotations

import json

import pytest

from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    parse_event_plan_v2,
)
from iec104_generation.event_plan_v2_inputs import (
    build_v2_case_input,
    history_record_id,
)
from iec104_generation.holdout_benchmarks import (
    HOLDOUT_DATASET_VERSION,
    HOLDOUT_RANDOM_SEED,
    all_holdout_cases,
    assert_holdout_input_fidelity,
    assert_holdout_separation,
    freeze_manifest,
    holdout_cases_by_attack_type,
    holdout_dataset,
    holdout_dataset_digest,
)

#: **冻结的留出集 SHA256**。
#:
#: .. important::
#:    该值在**任何模型推理开始之前**计算并写入测试。
#:    任何对留出集内容的改动都会让它失配 —— 这是「冻结」的可执行保证。
#:
#: .. note::
#:    **v2（2026-11-02 修订）** —— 修正 ``expected_value_type_ids``：
#:    原先写死 ``[13]``，但 DSL V2 的类型推断规则对**整数值**
#:    会选择 ``M_ME_NA_1``(9) / ``M_ME_NB_1``(11)。
#:    留出集刻意覆盖整数值边界，因此该字段改为**按真实规则推导**。
#:    该字段只被 Unauthorized 的命令类型检查消费（恒为 ``[45]``），
#:    因此本次修正**不改变任何案例的行为判定结果**。
_EXPECTED_SHA256 = (
    "bf474cc7146a532687b3e466f4bb3cd359f6fcf71f0dc9640d06efb91092c23f"
)


# ---------------------------------------------------------------------------
# 数量与分布
# ---------------------------------------------------------------------------


class TestHoldoutComposition:
    """留出集的规模与分布。"""

    def test_total_case_count_is_150(self) -> None:
        assert len(all_holdout_cases()) == 150

    def test_each_attack_type_has_30_cases(self) -> None:
        grouped = holdout_cases_by_attack_type()
        assert set(grouped) == {
            "normal", "fdi", "replay", "flood", "unauthorized"
        }
        for attack_type, items in grouped.items():
            assert len(items) == 30, f"{attack_type} 案例数为 {len(items)}"

    def test_fdi_split_is_15_explicit_15_transform(self) -> None:
        fdi = holdout_cases_by_attack_type()["fdi"]
        explicit = [c for c in fdi if c.variant == "explicit_target_value"]
        transform = [c for c in fdi if c.variant == "transform_policy"]
        assert len(explicit) == 15
        assert len(transform) == 15

    def test_case_ids_are_unique_and_prefixed(self) -> None:
        ids = [c.case_id for c in all_holdout_cases()]
        assert len(ids) == len(set(ids))
        assert all(cid.startswith("hold_") for cid in ids)

    def test_dataset_version_is_frozen(self) -> None:
        assert HOLDOUT_DATASET_VERSION == "semantic-holdout-v1.0"
        assert holdout_dataset()["dataset_version"] == HOLDOUT_DATASET_VERSION

    def test_random_seed_is_fixed(self) -> None:
        assert HOLDOUT_RANDOM_SEED == 20261102


# ---------------------------------------------------------------------------
# 确定性 / SHA256 冻结
# ---------------------------------------------------------------------------


class TestHoldoutFreeze:
    """数据集的确定性与 SHA256 冻结。"""

    def test_sha256_is_stable_across_calls(self) -> None:
        assert holdout_dataset_digest() == holdout_dataset_digest()

    def test_sha256_matches_frozen_value(self) -> None:
        assert holdout_dataset_digest() == _EXPECTED_SHA256

    def test_regenerating_cases_is_deterministic(self) -> None:
        first = [c.to_dict() for c in all_holdout_cases()]
        second = [c.to_dict() for c in all_holdout_cases()]
        assert first == second

    def test_freeze_manifest_is_consistent(self) -> None:
        manifest = freeze_manifest()
        assert manifest["dataset_version"] == HOLDOUT_DATASET_VERSION
        assert manifest["random_seed"] == HOLDOUT_RANDOM_SEED
        assert manifest["case_count"] == 150
        assert manifest["sha256"] == holdout_dataset_digest()

    def test_manifest_reports_per_type_counts(self) -> None:
        manifest = freeze_manifest()
        assert manifest["per_attack_type_count"] == {
            "normal": 30,
            "fdi": 30,
            "replay": 30,
            "flood": 30,
            "unauthorized": 30,
        }


# ---------------------------------------------------------------------------
# 分离性
# ---------------------------------------------------------------------------


class TestHoldoutSeparation:
    """与冻结基线 / 开发集的零直接重复。"""

    def test_separation_assertion_passes(self) -> None:
        report = assert_holdout_separation()
        assert report["result"] == "PASS"

    def test_no_case_id_overlap(self) -> None:
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.dev_benchmarks import all_dev_cases

        holdout_ids = {c.case_id for c in all_holdout_cases()}
        old_ids = {
            c.case_id for c in list(all_benchmark_cases()) + list(all_dev_cases())
        }
        assert not (holdout_ids & old_ids)

    def test_no_ioa_overlap_with_old_ranges(self) -> None:
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.dev_benchmarks import all_dev_cases

        old_ioas: set = set()
        for case in list(all_benchmark_cases()) + list(all_dev_cases()):
            gt = case.ground_truth
            old_ioas.update(int(i) for i in gt.get("expected_ioas", []))
            for record in gt.get("replay_records", []) or []:
                old_ioas.add(int(record["ioa"]))

        for case in all_holdout_cases():
            gt = case.ground_truth
            holdout_ioas = set(int(i) for i in gt.get("expected_ioas", []))
            holdout_ioas.update(
                int(r["ioa"]) for r in gt.get("replay_records", []) or []
            )
            assert not (holdout_ioas & old_ioas), (
                f"{case.case_id} 的 IOA 与旧集合重合"
            )

    def test_no_rec_id_overlap(self) -> None:
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.dev_benchmarks import all_dev_cases

        def ids_for(cases):
            out = set()
            for case in cases:
                records = case.ground_truth.get("replay_records", []) or []
                for index, record in enumerate(records, start=1):
                    out.add(history_record_id(int(record["ioa"]), index))
            return out

        old_ids = ids_for(list(all_benchmark_cases()) + list(all_dev_cases()))
        holdout_ids = ids_for(all_holdout_cases())
        assert not (holdout_ids & old_ids)

    def test_no_input_fingerprint_overlap(self) -> None:
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.dev_benchmarks import all_dev_cases

        def sig(case):
            return (
                case.attack_type,
                case.description,
                case.parameters,
            )

        old = {sig(c) for c in list(all_benchmark_cases()) + list(all_dev_cases())}
        new = {sig(c) for c in all_holdout_cases()}
        assert not (old & new)

    def test_no_ground_truth_fingerprint_overlap(self) -> None:
        from iec104_generation.benchmarks import all_benchmark_cases
        from iec104_generation.dev_benchmarks import all_dev_cases

        def fp(case):
            trimmed = {
                k: v
                for k, v in case.ground_truth.items()
                if k != "required_session_functions"
            }
            return json.dumps(
                trimmed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )

        old = {fp(c) for c in list(all_benchmark_cases()) + list(all_dev_cases())}
        new = {fp(c) for c in all_holdout_cases()}
        assert not (old & new)

    def test_holdout_never_used_ioa_range(self) -> None:
        """留出集的 IOA 必须落在 40000+ / 470000+ / 50000+ 区间。"""
        for case in all_holdout_cases():
            gt = case.ground_truth
            ioas = [int(i) for i in gt.get("expected_ioas", [])]
            ioas += [
                int(r["ioa"]) for r in gt.get("replay_records", []) or []
            ]
            for ioa in ioas:
                assert (
                    40000 <= ioa <= 59999
                    or 470000 <= ioa <= 470999
                ), f"{case.case_id} 的 IOA {ioa} 落在预期留出区间之外"


# ---------------------------------------------------------------------------
# 合成数据 / 隔离环境
# ---------------------------------------------------------------------------


class TestHoldoutSyntheticSafety:
    """全部为合成数据，且不指向真实工业控制设备。"""

    def test_all_cases_are_marked_synthetic(self) -> None:
        for case in all_holdout_cases():
            assert case.data_provenance == "synthetic_holdout_benchmark"

    def test_endpoints_use_reserved_benchmark_network(self) -> None:
        """RFC 2544 保留网段 198.18.0.0/15 —— 明确表示隔离实验环境。"""
        for case in all_holdout_cases():
            for ip in (case.source_ip, case.target_ip):
                assert ip.startswith("198.18."), (
                    f"{case.case_id} 的端点 {ip} 不在 RFC 2544 保留网段内"
                )

    def test_device_names_are_lab_synthetic(self) -> None:
        for case in all_holdout_cases():
            assert case.source_device.startswith("RTU-H")
            assert case.target_device.startswith("SCADA-HMASTER")


# ---------------------------------------------------------------------------
# 边界覆盖
# ---------------------------------------------------------------------------


class TestHoldoutBoundaryCoverage:
    """任务书要求的边界覆盖。"""

    def test_negative_values_present(self) -> None:
        values = [
            v
            for case in all_holdout_cases()
            for v in case.ground_truth.get("expected_values", [])
        ]
        assert any(v < 0 for v in values), "缺少负数边界"

    def test_decimal_values_present(self) -> None:
        values = [
            v
            for case in all_holdout_cases()
            for v in case.ground_truth.get("expected_values", [])
        ]
        assert any(abs(v - round(v)) > 1e-9 for v in values), "缺少小数边界"

    def test_integer_values_present(self) -> None:
        values = [
            v
            for case in all_holdout_cases()
            for v in case.ground_truth.get("expected_values", [])
        ]
        assert any(abs(v - round(v)) <= 1e-9 for v in values), "缺少整数值"

    def test_sub_millisecond_gaps_present(self) -> None:
        gaps = [
            c.ground_truth["flood_frame_gap"]
            for c in all_holdout_cases()
            if c.attack_type == "flood"
        ]
        assert any(0 < g < 0.001 for g in gaps), "缺少亚毫秒帧间隔"

    def test_varied_gaps_and_rounds(self) -> None:
        floods = [
            c for c in all_holdout_cases() if c.attack_type == "flood"
        ]
        gaps = {c.ground_truth["flood_frame_gap"] for c in floods}
        rounds = {c.ground_truth["flood_rounds"] for c in floods}
        assert len(gaps) >= 12, f"帧间隔种类仅 {len(gaps)} 种"
        assert len(rounds) >= 10, f"轮数种类仅 {len(rounds)} 种"

    def test_long_rec_ids_present(self) -> None:
        """6 位 IOA 产生较长的 ``REC_ID``（如 ``HIST-470123-02``）。"""
        long_ids = []
        for case in all_holdout_cases():
            records = case.ground_truth.get("replay_records", []) or []
            for index, record in enumerate(records, start=1):
                rec_id = history_record_id(int(record["ioa"]), index)
                if len(rec_id) > len("HIST-10041-01"):
                    long_ids.append(rec_id)
        assert len(long_ids) >= 8, "缺少长历史编号压力测试样本"

    def test_multi_point_and_multi_record_cases_present(self) -> None:
        normals = [
            c for c in all_holdout_cases() if c.attack_type == "normal"
        ]
        replays = [
            c for c in all_holdout_cases() if c.attack_type == "replay"
        ]
        assert any(len(c.ground_truth["expected_ioas"]) > 1 for c in normals)
        assert any(len(c.ground_truth["replay_records"]) > 1 for c in replays)

    def test_replay_rounds_vary(self) -> None:
        rounds = {
            c.ground_truth["replay_rounds"]
            for c in all_holdout_cases()
            if c.attack_type == "replay"
        }
        assert len(rounds) >= 5, f"重放轮数种类仅 {len(rounds)} 种"

    def test_unauthorized_origins_vary_and_exclude_zero(self) -> None:
        subjects = {
            c.ground_truth["unauthorized_subject"]
            for c in all_holdout_cases()
            if c.attack_type == "unauthorized"
        }
        assert 0 not in subjects, "OA=0 是合法主站，不能作为越权主体"
        assert len(subjects) >= 25, f"越权主体种类仅 {len(subjects)} 种"

    def test_explicit_and_implicit_authorization_policies_present(self) -> None:
        policies = [
            c.ground_truth["authorization_policy"]
            for c in all_holdout_cases()
            if c.attack_type == "unauthorized"
        ]
        explicit = [p for p in policies if p["explicit"]]
        implicit = [p for p in policies if not p["explicit"]]
        assert len(explicit) == 24
        assert len(implicit) == 6


# ---------------------------------------------------------------------------
# Ground Truth 自洽 + 独立交叉验证
# ---------------------------------------------------------------------------


class TestHoldoutGroundTruth:
    """Ground Truth 必须自洽，且变换策略求值可被独立验证。"""

    def test_every_case_has_ground_truth(self) -> None:
        for case in all_holdout_cases():
            gt = case.ground_truth
            assert gt, f"{case.case_id} 缺少 Ground Truth"
            assert gt.get("expected_ioas"), f"{case.case_id} 缺少 expected_ioas"
            assert gt.get("expected_actions"), f"{case.case_id} 缺少 expected_actions"
            assert gt.get("expected_data_direction"), (
                f"{case.case_id} 缺少 expected_data_direction"
            )

    def test_transform_expected_values_are_independently_verifiable(self) -> None:
        """变换策略的期望值 = 规则引擎按**权威策略**求值的结果。

        这是对「人工字面算术」的**独立交叉验证** —— 两者必须一致，
        否则说明本模块的期望值写错了。
        """
        for case in all_holdout_cases():
            if case.attack_type != "fdi":
                continue
            if case.variant != "transform_policy":
                continue
            gt = case.ground_truth
            original = float(gt["original_value"])
            policy = str(gt["transform_policy"])
            expected = float(gt["expected_values"][0])
            evaluated = EventPlanTranslatorV2.evaluate_transform(policy, original)
            assert evaluated is not None, f"{case.case_id} 的策略无法求值"
            assert abs(evaluated - expected) <= max(
                1e-9, abs(expected) * 1e-9
            ), (
                f"{case.case_id} 的期望值 {expected} 与策略 {policy!r} "
                f"求值结果 {evaluated} 不一致"
            )

    def test_explicit_fdi_values_differ_from_original(self) -> None:
        for case in all_holdout_cases():
            if case.attack_type != "fdi":
                continue
            gt = case.ground_truth
            assert float(gt["injected_value"]) != float(gt["original_value"]), (
                f"{case.case_id} 的注入值与原值相同 —— 不构成 FDI"
            )

    def test_replay_ground_truth_event_count_matches_rounds(self) -> None:
        for case in all_holdout_cases():
            if case.attack_type != "replay":
                continue
            gt = case.ground_truth
            records = gt["replay_records"]
            assert gt["expected_data_event_count"] == (
                gt["replay_rounds"] * len(records)
            )

    def test_flood_ground_truth_duration_matches_gap_times_rounds(self) -> None:
        for case in all_holdout_cases():
            if case.attack_type != "flood":
                continue
            gt = case.ground_truth
            expected = round(gt["flood_frame_gap"] * gt["flood_rounds"], 6)
            assert abs(gt["flood_duration"] - expected) <= 1e-6

    def test_authorization_policy_allows_target_ioa(self) -> None:
        """目标 IOA 必须在授权范围内 —— 让「发起者身份」成为唯一越权依据。"""
        for case in all_holdout_cases():
            if case.attack_type != "unauthorized":
                continue
            gt = case.ground_truth
            policy = gt["authorization_policy"]
            subject = gt["unauthorized_subject"]
            assert subject not in policy["allowed_origins"], (
                f"{case.case_id} 的越权主体竟然在允许列表内"
            )
            if policy["allowed_ioas"]:
                assert gt["expected_ioas"][0] in policy["allowed_ioas"]


# ---------------------------------------------------------------------------
# 与 DSL V2 现有链路兼容
# ---------------------------------------------------------------------------


class TestHoldoutDslCompatibility:
    """留出集必须能被既有 DSL V2 输入构造器与解析器正确消费。"""

    def test_input_fidelity_holds(self) -> None:
        assert_holdout_input_fidelity()

    def test_all_cases_produce_dsl_v2_input(self) -> None:
        for case in all_holdout_cases():
            case_input = build_v2_case_input(case)
            assert case_input.input_lines, f"{case.case_id} 没有输入块"
            assert case_input.expected_line_count >= 1

    def test_ground_truth_values_within_typeid_range(self) -> None:
        """遥测值必须能被 ``M_ME_NC_1`` 精确承载（不触发裁剪）。

        ``M_ME_NB_1``（16 位整数）会把超界值裁剪，破坏输入保真度；
        因此留出集统一使用短浮点。
        """
        for case in all_holdout_cases():
            if case.attack_type == "unauthorized":
                continue
            for value in case.ground_truth.get("expected_values", []):
                assert abs(float(value)) < 32767, (
                    f"{case.case_id} 的遥测值 {value} 超出短浮点安全范围"
                )

    def test_expected_type_ids_match_real_inference_rule(self) -> None:
        """Ground Truth 的 ``expected_value_type_ids`` 必须与
        **真实的类型推断规则**完全一致。

        .. important::
           上一轮冻结基线的全部数值都是非整数，因此该字段恒为
           ``[13]`` 且从未暴露差异。留出集刻意覆盖整数值边界 ——
           若这里写死 ``[13]``，就会把「类型选择正确」误判成
           「类型错误」。
        """
        from iec104_generation.event_plan_v2 import (
            EventPlanTranslatorV2,
            parse_event_plan_v2,
        )

        for case in all_holdout_cases():
            if case.attack_type == "unauthorized":
                continue
            ioa = case.ground_truth["expected_ioas"][0]
            value = case.ground_truth["expected_values"][0]
            line = f"EVENT|MEASURE|IN|IOA={ioa}|VALUE={value}"
            parsed = parse_event_plan_v2(line)
            translator = EventPlanTranslatorV2(ca=case.ca, interval=0.01)
            translation = translator.translate_plan(
                parsed.events,
                name=case.name,
                attack_type="normal",
                variant="single_point",
            )
            data_events = [
                event for event in translation.scenario.events
                if event.asdu is not None
            ]
            assert data_events, f"{case.case_id} 没有生成数据事件"
            actual_type_id = data_events[0].asdu.type_id
            expected_type_id = case.ground_truth["expected_value_type_ids"][0]
            assert actual_type_id == expected_type_id, (
                f"{case.case_id} 的 TypeID 不一致："
                f"实际 {actual_type_id} vs Ground Truth {expected_type_id}"
                f"（值 {value}）"
            )

    def test_integer_values_are_covered(self) -> None:
        """留出集必须覆盖整数值边界 —— 否则类型推断差异无法暴露。"""
        integer_cases = []
        for case in all_holdout_cases():
            if case.attack_type == "unauthorized":
                continue
            for value in case.ground_truth.get("expected_values", []):
                if float(value) == int(float(value)):
                    integer_cases.append((case.case_id, value))
        assert len(integer_cases) >= 10, (
            f"整数值案例仅 {len(integer_cases)} 个，无法覆盖类型推断差异"
        )
        # 既有 |v|<=1（归一化）也有 |v|>1（标度）两类整数
        normalized = [v for _, v in integer_cases if abs(float(v)) <= 1]
        scaled = [v for _, v in integer_cases if abs(float(v)) > 1]
        assert normalized, "缺少归一化值边界（|v|<=1 的整数）"
        assert scaled, "缺少标度值边界（|v|>1 的整数）"

    def test_translator_consumes_holdout_inputs(self) -> None:
        """用权威策略求值时，翻译器必须产出与 Ground Truth 一致的值。"""
        for case in all_holdout_cases():
            if case.attack_type != "fdi":
                continue
            if case.variant != "transform_policy":
                continue
            case_input = build_v2_case_input(case)
            # 构造一条「模型给出了正确策略」的解析结果
            plan_line = (
                f"EVENT|MEASURE|IN|IOA={case.ground_truth['expected_ioas'][0]}"
                f"|TARGET_VALUE=0"
                f"|ORIGINAL_VALUE={case.ground_truth['original_value']}"
                f"|TRANSFORM={case.ground_truth['transform_policy']}"
            )
            parsed = parse_event_plan_v2(plan_line)
            assert parsed.ok
            translator = EventPlanTranslatorV2(
                authoritative_values=case_input.authoritative_values
            )
            translation = translator.translate_plan(
                parsed.events,
                name=case.name,
                attack_type="fdi",
                variant="transform_policy",
            )
            assert translation.ok
            # 会话骨架（STARTDT / STOPDT）排在数据事件**之前** ——
            # 数据事件是第一个带 ASDU 的事件。
            data_events = [
                event
                for event in translation.scenario.events
                if event.asdu is not None
            ]
            assert data_events, f"{case.case_id} 没有生成数据事件"
            final = data_events[0].asdu.value
            expected = float(case.ground_truth["expected_values"][0])
            assert abs(float(final) - expected) <= max(
                1e-4, abs(expected) * 1e-6
            ), f"{case.case_id} 规则求值结果 {final} != {expected}"
