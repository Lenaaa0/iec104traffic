"""EventPlan DSL V2 —— **冻结基线 50 案例配对对照实验**。

.. important::
   **本实验使用冻结基线 ``semantic-baseline-v2.0``（50 案例）。**

   * Ground Truth、输入参数、历史评测结果 **完全未改动**；
   * 本次运行与上一轮 V2 基线运行构成**同一基准上的配对改进比较**，
     **不是**全新的独立泛化验证集；
   * 不使用任何 Fixture —— 全部为真实 ChatGLM2-6B 推理。

调用粒度
--------

* ``--mode M1`` —— 一次推理产出全部事件行；
* ``--mode M2``（默认）—— **每个事件独立推理一次**。

.. important::
   M2 是本轮 Prompt 选型的结论（真实模型实测）：
   基座模型在一次推理里写多行时，**从第 2 行起必然退化**
   （字段粘连 / 数字拼接 / IOA 重复）。

运行：

.. code-block:: bash

   python run_eventplan_v2_benchmark.py
   python run_eventplan_v2_benchmark.py --mode M1
   python run_eventplan_v2_benchmark.py --no-pcap

产物：

* ``output/iec104_integration/eventplan_v2_benchmark/case_records.json``
* ``output/iec104_integration/eventplan_v2_benchmark/summary.json``
* 每个案例的 Scenario JSON 与 PCAP（若生成成功）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.benchmarks import all_benchmark_cases
from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
    split_v2_input_groups,
)
from iec104_generation.event_plan_v2_eval import (
    aggregate_v2_evaluations,
    evaluate_v2_case,
)
from iec104_generation.event_plan_v2_inputs import (
    assert_v2_input_no_leak,
    build_v2_case_input,
)
from iec104_generation.event_validator import validate_scenario_dict
from iec104_generation.flow_validator import FlowValidator
from iec104_generation.pcap_writer import write_pcap
from iec104_generation.schema import AttackScenario, EventKind
from iec104_generation.semantic_eval import (
    CHECKSUM_SEMANTICS,
    MATCH_EXACT,
    MATCH_FLOAT_TOLERANCE,
    CaseEvaluation,
    ValueComparison,
    aggregate_case_evaluations,
    classify_protocol_issues,
    compare_value,
    evaluate_attack_type,
    evaluate_behavior,
    evaluate_ioa_accuracy,
    measure_pcap_timing,
)
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"
OUTDIR = ROOT / "output" / "iec104_integration" / "eventplan_v2_benchmark"
BASELINE_DIR = ROOT / "output" / "iec104_integration" / "semantic_baseline_v2"

#: 生成上限（与上一轮基线一致，便于配对比较）。
MAX_NEW_TOKENS = 200

#: 数值比较模式：遥测值用浮点容差，控制命令值用精确匹配。
#:
#: .. important::
#:    **与冻结基线完全一致** —— 不修改历史评估口径。
TELEMETRY_MATCH_MODE = MATCH_FLOAT_TOLERANCE
CONTROL_MATCH_MODE = MATCH_EXACT


def _build_flow(scenario: Any) -> List[Any]:
    """构造完整双向 TCP/IEC104 Flow（**严格对齐场景时间轴**）。"""
    builder = TcpFlowBuilder(
        client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
        server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        client_isn=1000,
        server_isn=5000,
        base_timestamp=1_700_000_000.0,
    )
    return builder.build_scenario_flow_at(scenario)


def _build_comparisons(
    case: Any,
    scenario: AttackScenario,
    model_values: List[float],
) -> List[ValueComparison]:
    """构造逐个业务数值的比对明细（**沿用冻结基线的比较口径**）。

    .. important::
       比较模式与 :mod:`iec104_generation.semantic_eval` 的冻结口径
       **完全一致**：遥测用浮点容差、控制命令用精确匹配。
       本函数**不修改**既有评估标准。

    Args:
        case: 基准案例。
        scenario: 最终场景。
        model_values: 模型原始输出中给出的数值。

    Returns:
        数值比对明细。
    """
    gt = case.ground_truth
    expected_values = list(gt.get("expected_values", []))
    expected_ioas = list(gt.get("expected_ioas", []))
    original_value = gt.get("original_value")

    actual: List[Tuple[int, Any]] = []
    for event in scenario.events:
        if event.kind == EventKind.CONTROL and event.asdu is not None:
            actual.append((event.asdu.ioa, event.asdu.value))

    mode = (
        CONTROL_MATCH_MODE
        if case.attack_type == "unauthorized"
        else TELEMETRY_MATCH_MODE
    )

    comparisons: List[ValueComparison] = []
    for index, expected in enumerate(expected_values):
        target_ioa = expected_ioas[index] if index < len(expected_ioas) else None
        final_value = None
        for ioa, value in actual:
            if target_ioa is None or ioa == target_ioa:
                final_value = value
                break
        model_value = model_values[0] if model_values else None
        comparisons.append(
            compare_value(
                expected=expected,
                model_value=model_value,
                final_value=final_value,
                original_value=original_value,
                match_mode=mode,
            )
        )
    return comparisons


def _generate_once(
    backend: ChatGLM2Backend,
    prompt: str,
    max_new_tokens: int,
) -> Tuple[str, int, int, float, str]:
    """跑一次真实模型推理。

    Args:
        backend: 模型后端。
        prompt: Prompt。
        max_new_tokens: 生成上限。

    Returns:
        ``(raw_output, generated_tokens, prompt_tokens, latency, stop_reason)``。
    """
    model = backend._model
    tokenizer = backend._tokenizer
    assert model is not None and tokenizer is not None

    inputs = model.build_inputs(tokenizer, prompt, history=[])
    prompt_tokens = int(inputs["input_ids"].shape[1])
    criteria = StoppingCriteriaList(
        build_v2_stopping_criteria(
            tokenizer,
            prompt_len=prompt_tokens,
            stop_on_complete_line=True,
        )
    )
    params: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 1.0,
        "temperature": 1.0,
        "stopping_criteria": criteria,
    }

    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, **params)
    latency = time.perf_counter() - start

    generated_tokens = int(outputs.shape[1]) - prompt_tokens
    decoded = tokenizer.decode(
        outputs[0][prompt_tokens:], skip_special_tokens=True
    )
    raw = model.process_response(decoded)

    # 停止原因
    stop_reason = "max_new_tokens"
    if generated_tokens < max_new_tokens:
        stop_reason = "eos"
    if "END" in raw:
        stop_reason = "terminator"
    return raw, generated_tokens, prompt_tokens, latency, stop_reason


def _generate_case(
    backend: ChatGLM2Backend,
    attack_type: str,
    input_lines: List[str],
    expected_line_count: int,
    mode: str,
    max_new_tokens: int,
    variant: str = "",
) -> Tuple[str, int, int, float, str, List[str]]:
    """按调用粒度生成一个案例的事件计划。

    Args:
        backend: 模型后端。
        attack_type: 攻击类型。
        input_lines: 结构化输入块。
        expected_line_count: 期望事件行数。
        mode: ``M1`` 或 ``M2``。
        max_new_tokens: 生成上限。
        variant: 攻击变体（用于选择变体专用 Prompt）。

    Returns:
        ``(combined_raw, total_tokens, total_prompt_tokens, latency,
        stop_reason, prompts)``。
    """
    if mode == "M2":
        groups = split_v2_input_groups(input_lines)
        raws: List[str] = []
        prompts: List[str] = []
        total_tokens = 0
        total_prompt_tokens = 0
        total_latency = 0.0
        stop_reasons: List[str] = []
        for group in groups:
            prompt = build_event_plan_v2_prompt_v21(
                attack_type, group, expected_line_count=1, variant=variant
            )
            raw, tokens, prompt_tokens, latency, stop = _generate_once(
                backend, prompt, max_new_tokens
            )
            raws.append(raw)
            prompts.append(prompt)
            total_tokens += tokens
            total_prompt_tokens += prompt_tokens
            total_latency += latency
            stop_reasons.append(stop)
        combined = "\n".join(raws)
        stop_reason = (
            "multi_call"
            if len(stop_reasons) > 1
            else stop_reasons[0]
        )
        return (
            combined,
            total_tokens,
            total_prompt_tokens,
            total_latency,
            stop_reason,
            prompts,
        )

    prompt = build_event_plan_v2_prompt_v21(
        attack_type,
        input_lines,
        expected_line_count=expected_line_count,
        variant=variant,
    )
    raw, tokens, prompt_tokens, latency, stop = _generate_once(
        backend, prompt, max_new_tokens
    )
    return raw, tokens, prompt_tokens, latency, stop, [prompt]


def main() -> int:
    """跑 50 案例配对对照实验。"""
    parser = argparse.ArgumentParser(description="EventPlan DSL V2 冻结基线对照实验")
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
        help="单次生成的最大新 Token 数",
    )
    parser.add_argument(
        "--mode", choices=["M1", "M2"], default="M2",
        help="调用粒度：M1=一次推理产出全部行，M2=每事件独立推理",
    )
    parser.add_argument(
        "--no-pcap", action="store_true",
        help="跳过 PCAP 生成（只做模型输出与语义评估）",
    )
    parser.add_argument(
        "--outdir", default="", help="输出目录（默认 eventplan_v2_benchmark）",
    )
    args = parser.parse_args()

    outdir = (
        Path(args.outdir)
        if args.outdir
        else OUTDIR
    )
    outdir.mkdir(parents=True, exist_ok=True)

    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    backend._load()
    assert backend._model is not None and backend._tokenizer is not None
    patch_chatglm_generation(type(backend._model))

    cases = all_benchmark_cases()
    print(f"冻结基线案例数: {len(cases)}  mode={args.mode}", flush=True)

    evaluations: List[Any] = []
    case_evaluations: List[CaseEvaluation] = []
    case_records: List[Dict[str, Any]] = []

    for case in cases:
        case_input = build_v2_case_input(case)
        assert_v2_input_no_leak(case_input)

        (
            raw,
            generated_tokens,
            prompt_tokens,
            latency,
            stop_reason,
            prompts,
        ) = _generate_case(
            backend,
            case_input.attack_type,
            case_input.input_lines,
            case_input.expected_line_count,
            args.mode,
            args.max_new_tokens,
            case_input.variant,
        )

        parse_result = parse_event_plan_v2(raw)

        # 翻译（provenance）
        translator = EventPlanTranslatorV2(
            ca=case.ca,
            interval=0.01,
            replay_records=case_input.replay_records,
            authoritative_values=case_input.authoritative_values,
            flood_gap_ms=float(
                case.ground_truth.get("flood_frame_gap", 0) or 0
            ) * 1000,
            flood_duration_ms=float(
                case.ground_truth.get("flood_duration", 0) or 0
            ) * 1000,
        )
        translation = translator.translate_plan(
            parse_result.events,
            name=case.name,
            attack_type=case_input.attack_type,
            variant=case_input.variant,
            source_device=case.source_device,
            target_device=case.target_device,
            source_ip=case.source_ip,
            target_ip=case.target_ip,
            source_port=case.source_port,
            target_port=case.target_port,
            description=case.description,
        )

        evaluation = evaluate_v2_case(
            case_id=case.case_id,
            attack_type=case_input.attack_type,
            variant=case_input.variant,
            raw_output=raw,
            parse_result=parse_result,
            translation=translation if translation.ok else None,
            expected_ioas=case_input.expected_ioas,
            expected_values=case_input.expected_values,
            prompt=prompts[0] if prompts else "",
            generated_tokens=generated_tokens,
            prompt_tokens=prompt_tokens,
            latency_seconds=latency,
            stop_reason=stop_reason,
            max_new_tokens=args.max_new_tokens * max(1, len(prompts)),
            authoritative_values=case_input.authoritative_values,
            expected_fields=case_input.expected_fields,
        )
        evaluations.append(evaluation)

        # 场景校验 + PCAP 生成
        scenario_path: Optional[str] = None
        pcap_path: Optional[str] = None
        validation_ok = False
        validation_error = ""
        flow_rate: Optional[float] = None
        packet_count = 0
        behavior_result: Dict[str, Any] = {}
        ioa_detail: Dict[str, Any] = {}
        ioa_acc: Any = None
        protocol_result: Dict[str, Any] = {}
        comparisons: List[ValueComparison] = []
        timing_facts: Dict[str, Any] = {}
        if translation.ok and translation.scenario is not None:
            scenario = translation.scenario
            validation = validate_scenario_dict(scenario.to_dict())
            validation_ok = validation.ok
            validation_error = "" if validation.ok else "; ".join(
                str(v) for v in getattr(validation, "violations", [])[:5]
            )
            case_dir = outdir / "cases" / case.case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            scenario_file = case_dir / "scenario.json"
            translation.scenario.save(scenario_file)
            scenario_path = str(scenario_file)

            packets: List[Any] = []
            if not args.no_pcap:
                packets = _build_flow(scenario)
                packet_count = len(packets)
                pcap_file = write_pcap(packets, case_dir / "flow.pcap")
                pcap_path = str(pcap_file)
                flow_report = FlowValidator().validate_flow(
                    packets, 0, scenario=scenario
                )
                flow_rate = flow_report.overall_rate

            # ---- 协议层（沿用既有验证器，**不改容差**） ----
            flow_issues = [
                issue.to_dict()
                for issue in FlowValidator().validate_flow(
                    packets, 0, scenario=scenario
                ).flow_issues
            ] if packets else []
            classification = classify_protocol_issues(flow_issues)
            protocol_ok = bool(validation.ok) and bool(
                classification.get("protocol_structurally_valid", False)
            )
            protocol_result = {
                "overall_rate": flow_rate,
                "flow_issues": flow_issues,
                "issue_classification": classification,
                "packet_count": packet_count,
            }

            # ---- 数值比对（与冻结基线同一口径） ----
            comparisons = _build_comparisons(
                case, scenario, list(translation.model_provided_values)
            )

            # ---- IOA 四口径（沿用既有评估器） ----
            ioa_acc, ioa_detail = evaluate_ioa_accuracy(
                case,
                scenario,
                list(translation.model_provided_ioas),
                comparisons,
            )

            # ---- 攻击行为硬性判定（沿用既有评估器） ----
            timing = measure_pcap_timing(packets) if packets else None
            timing_facts = timing.to_dict() if timing is not None else {}
            behavior = evaluate_behavior(
                case=case,
                scenario=scenario,
                value_comparisons=comparisons,
                timing=timing,
                protocol_ok=protocol_ok,
                ioa_set_exact=ioa_detail["set_exact_match"],
            )
            behavior_result = behavior.to_dict()

            # ---- 攻击类型识别（沿用既有评估器） ----
            type_eval = evaluate_attack_type(
                case,
                list(translation.action_sequence),
                scenario,
            )
        else:
            type_eval = {"correct": None, "detail": "翻译失败"}

        record = {
            "case_id": case.case_id,
            "attack_type": case_input.attack_type,
            "variant": case_input.variant,
            "mode": args.mode,
            "evaluation": evaluation.to_dict(),
            "parse": parse_result.to_dict(),
            "translation": translation.to_dict() if translation.ok else None,
            "scenario_path": scenario_path,
            "pcap_path": pcap_path,
            "packet_count": packet_count,
            "flow_rate": flow_rate,
            "validation_ok": validation_ok,
            "validation_error": validation_error,
            "input_lines": case_input.input_lines,
            "expected_line_count": case_input.expected_line_count,
            "prompts": prompts,
            # ---- 攻击行为层（与冻结基线同一评估器与口径） ----
            "schema_result": {
                "ok": validation_ok,
                "errors": [validation_error] if validation_error else [],
                "warnings": [],
            },
            "protocol_result": protocol_result,
            "behavior_result": behavior_result,
            "ioa_detail": ioa_detail,
            "ioa_accuracy": ioa_acc.to_dict() if translation.ok else {},
            "value_comparisons": [c.to_dict() for c in comparisons],
            "timing": timing_facts,
            "attack_type_evaluation": type_eval,
            "passed": bool(behavior_result.get("passed", False)),
        }
        case_records.append(record)

        # ---- 冻结基线口径的案例级评估（用于整体通过率对比） ----
        case_evaluations.append(
            CaseEvaluation(
                case_id=case.case_id,
                attack_type=case.attack_type,
                variant=case.variant,
                model_output={
                    "raw_json_success": False,
                    "dsl_format_valid": evaluation.format_valid,
                    "total_event_lines": evaluation.valid_event_lines
                    + evaluation.rejected_event_lines,
                    "valid_event_lines": evaluation.valid_event_lines,
                    "rejected_event_lines": evaluation.rejected_event_lines,
                    "target_device_correct": True,
                    "business_value_correct": bool(comparisons)
                    and all(c.matched for c in comparisons),
                    "attack_type_correct": type_eval.get("correct"),
                    "mode": args.mode,
                    "error": evaluation.translation_error,
                },
                protocol=protocol_result,
                behavior=behavior_result,
                ioa=ioa_acc.to_dict() if translation.ok else {},
                values=[c.to_dict() for c in comparisons],
                timing=timing_facts,
                passed=bool(behavior_result.get("passed", False)),
            )
        )

        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant}: "
            f"tok={generated_tokens} stop={stop_reason} "
            f"valid={evaluation.valid_event_lines} "
            f"rej={evaluation.rejected_event_lines} "
            f"noise={evaluation.noise_lines} "
            f"ioa={evaluation.ioa_set_exact} val={evaluation.value_exact} "
            f"keys={evaluation.key_fields_complete} "
            f"fallback={len(evaluation.rule_fallback)} "
            f"valid_ok={validation_ok} behavior={behavior_result.get('passed')} "
            f"pkt={packet_count} flow={flow_rate}",
            flush=True,
        )

    summary = aggregate_v2_evaluations(evaluations)
    # 攻击行为层（沿用冻结基线的聚合器，**不改口径**）
    behavior_summary = aggregate_case_evaluations(case_evaluations)

    # 与冻结基线的配对比较（读取上一轮的 summary.json，不修改）
    baseline_comparison: Dict[str, Any] = {}
    behavior_comparison: Dict[str, Any] = {}
    baseline_summary_path = BASELINE_DIR / "summary.json"
    if baseline_summary_path.exists():
        with baseline_summary_path.open("r", encoding="utf-8") as fin:
            baseline = json.load(fin)
        baseline_comparison = _compare_with_baseline(baseline, summary)
        behavior_comparison = _compare_behavior_with_baseline(
            baseline, behavior_summary
        )

    payload = {
        "experiment": "eventplan_v2_frozen_baseline_comparison",
        "dataset": "semantic-baseline-v2.0",
        "dataset_note": (
            "本轮使用冻结基线，与上一轮 V2 基线构成**同一基准上的配对改进比较**，"
            "不是全新的独立泛化验证集。"
        ),
        "call_mode": args.mode,
        "sut": {
            "model_name": "ChatGLM2-6B",
            "model_path": str(MODEL_PATH),
            "peft_checkpoint": None,
            "pre_seq_len": 0,
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "dtype": "float16",
            "device": "cuda",
        },
        "metrics": summary,
        "attack_behavior": behavior_summary,
        "baseline_comparison": baseline_comparison,
        "behavior_comparison": behavior_comparison,
        "case_count": len(case_records),
    }

    with (outdir / "summary.json").open("w", encoding="utf-8") as fin:
        json.dump(payload, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    with (outdir / "case_records.json").open("w", encoding="utf-8") as fin:
        json.dump(case_records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    print("\n" + "=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n汇总: {outdir / 'summary.json'}")
    print(f"记录: {outdir / 'case_records.json'}")
    return 0


def _compare_with_baseline(
    baseline: Dict[str, Any], current: Dict[str, Any]
) -> Dict[str, Any]:
    """把本轮指标与冻结基线的对应指标做配对比较。

    **基线的 summary.json 只被读取，不被修改。**

    Args:
        baseline: 上一轮基线的 summary.json 内容。
        current: 本轮指标。

    Returns:
        对比字典（``None`` 表示基线里没有对应指标）。
    """
    quality = baseline.get("model_output_quality", {})
    ioa = baseline.get("ioa_accuracy", {})
    contribution = baseline.get("model_contribution", {})

    # (本轮 key, 基线取值, 展示名)
    pairs = [
        (
            "format_valid_rate",
            quality.get("dsl_format_valid_rate"),
            "DSL 格式合法率",
        ),
        (
            "valid_line_ratio",
            quality.get("valid_event_line_ratio"),
            "有效事件行比例",
        ),
        (
            "rejected_line_ratio",
            quality.get("rejected_event_line_ratio"),
            "被拒绝事件行比例",
        ),
        (
            "truncation_rate",
            None,
            "Token 截断率",
        ),
        (
            "repetition_rate",
            None,
            "重复生成率",
        ),
        (
            "ioa_set_exact_rate",
            ioa.get("set_exact_match_rate"),
            "多 IOA 集合完全匹配率",
        ),
        (
            "value_accuracy",
            quality.get("business_value_accuracy"),
            "业务数值准确率",
        ),
    ]

    result: Dict[str, Any] = {}
    for key, before, label in pairs:
        after = current.get(key)
        entry: Dict[str, Any] = {
            "label": label,
            "baseline": before,
            "current": after,
        }
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            entry["delta"] = round(after - before, 4)
        result[key] = entry

    result["model_contribution"] = {
        "label": "模型直接生成事件数 / 场景事件总数",
        "baseline_model_direct_event_count": contribution.get(
            "model_direct_event_count"
        ),
        "baseline_scenario_event_count": contribution.get("scenario_event_count"),
        "baseline_rule_expanded_ratio": contribution.get("rule_expanded_ratio"),
        "current_model_generated_events_total": current.get(
            "model_generated_events_total"
        ),
        "current_rule_expanded_events_total": current.get(
            "rule_expanded_events_total"
        ),
        "current_scaffold_completions_total": current.get(
            "scaffold_completions_total"
        ),
    }
    return result


def _compare_behavior_with_baseline(
    baseline: Dict[str, Any], current_behavior: Dict[str, Any]
) -> Dict[str, Any]:
    """把本轮**攻击行为层**指标与冻结基线做配对比较。

    **基线的 summary.json 只被读取，不被修改。**

    Args:
        baseline: 上一轮基线的 summary.json 内容。
        current_behavior: 本轮 ``aggregate_case_evaluations`` 的输出。

    Returns:
        对比字典。
    """
    baseline_behavior = baseline.get("attack_behavior", {}) or {}
    baseline_overall = baseline_behavior.get("overall_pass_rate")
    # 本轮的 ``aggregate_case_evaluations`` 输出把行为层再嵌了一层
    # ``attack_behavior``；基线是旧版扁平结构 —— 两种都要兼容。
    current_overall = current_behavior.get("overall_pass_rate")
    if current_overall is None:
        current_overall = (
            current_behavior.get("attack_behavior", {}) or {}
        ).get("overall_pass_rate")

    result: Dict[str, Any] = {
        "overall_pass_rate": {
            "label": "攻击行为整体通过率",
            "baseline": baseline_overall,
            "current": current_overall,
        },
        "per_attack_type": {},
        "critical_condition_rates": {},
    }
    if isinstance(baseline_overall, (int, float)) and isinstance(
        current_overall, (int, float)
    ):
        result["overall_pass_rate"]["delta"] = round(
            current_overall - baseline_overall, 4
        )

    baseline_types = baseline.get("per_attack_type", {}) or {}
    current_types = current_behavior.get("per_attack_type", {}) or {}
    for attack_type in sorted(set(baseline_types) | set(current_types)):
        before = baseline_types.get(attack_type, {})
        after = current_types.get(attack_type, {})
        entry: Dict[str, Any] = {
            "baseline_pass_rate": before.get("pass_rate"),
            "current_pass_rate": after.get("pass_rate"),
        }
        if isinstance(entry["baseline_pass_rate"], (int, float)) and isinstance(
            entry["current_pass_rate"], (int, float)
        ):
            entry["delta"] = round(
                entry["current_pass_rate"] - entry["baseline_pass_rate"], 4
            )
        result["per_attack_type"][attack_type] = entry

    baseline_conditions = (
        baseline_behavior.get("critical_condition_rates", {}) or {}
    )
    current_conditions = (
        current_behavior.get("critical_condition_rates", {}) or {}
    )
    if not current_conditions:
        current_conditions = (
            current_behavior.get("attack_behavior", {}) or {}
        ).get("critical_condition_rates", {}) or {}
    for name in sorted(set(baseline_conditions) | set(current_conditions)):
        result["critical_condition_rates"][name] = {
            "baseline": baseline_conditions.get(name),
            "current": current_conditions.get(name),
        }
    return result


if __name__ == "__main__":
    sys.exit(main())
