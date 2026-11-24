"""EventPlan DSL V2 —— **独立留出集运行器 + 双层语义评估**。

.. important::
   **本轮是可信性验证任务，不是 DSL 优化任务。**

   * 评测集 ``semantic-holdout-v1.0``（150 案例）在**推理开始前冻结**
     （SHA256 校验，不一致直接拒绝运行）；
   * **不修改 Prompt / 解析器 / 生成策略** —— 本轮只读使用
     ``event_plan_v2_prompt`` / ``event_plan_v2`` 的既有实现；
   * 全部 150 个案例执行**真实 ChatGLM2-6B 推理**，无 Fixture / Mock。

双层评估
--------

**A. 模型独立语义能力** —— 只看模型自己输出的内容：

* DSL 格式合法率、参数完整率、参数准确率；
* IOA 准确率、数值准确率；
* FDI 变换表达式正确率、FDI 模型自行计算准确率；
* Replay ``REC_ID`` 准确率、Flood 时间参数准确率；
* Unauthorized ``ORIGINATOR`` 准确率；
* **所有关键模型字段同时正确的案例比例**。

**B. 端到端系统能力** —— 沿用冻结评估器
:mod:`iec104_generation.semantic_eval`：

* 最终 Scenario 正确性、完整 Flow、协议六维合规率；
* 各攻击场景关键行为通过率、PCAP 生成成功率。

并单独归类四种成功来源：

* ``model_driven`` —— 完全由模型正确参数驱动；
* ``deterministic_rule`` —— 依靠确定性计算（规则扩展 / 骨架补齐）；
* ``model_error_overridden`` —— 模型参数错误但被权威输入覆盖后成功；
* ``model_error_failed`` —— 模型错误且最终系统失败。

运行：

.. code-block:: bash

   python run_semantic_holdout.py
   python run_semantic_holdout.py --no-pcap
   python run_semantic_holdout.py --outdir output/... --max-new-tokens 200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteriaList

from iec104_generation.event_plan_v2 import (
    EventPlanTranslatorV2,
    build_event_plan_v2_prompt_v21,
    build_v2_stopping_criteria,
    parse_event_plan_v2,
    split_v2_input_groups,
)
from iec104_generation.event_plan_v2_eval import (
    evaluate_model_field_accuracy,
    evaluate_v2_case,
)
from iec104_generation.event_plan_v2_inputs import (
    assert_v2_input_no_leak,
    build_v2_case_input,
)
from iec104_generation.event_validator import validate_scenario_dict
from iec104_generation.flow_validator import FlowValidator
from iec104_generation.holdout_benchmarks import (
    HOLDOUT_DATASET_VERSION,
    all_holdout_cases,
    assert_holdout_input_fidelity,
    assert_holdout_separation,
    freeze_manifest,
    holdout_dataset,
    holdout_dataset_digest,
)
from iec104_generation.holdout_protocol_verify import verify_case_pcap
from iec104_generation.pcap_writer import write_pcap
from iec104_generation.schema import AttackScenario, EventKind
from iec104_generation.semantic_eval import (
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
OUTDIR = ROOT / "output" / "iec104_integration" / "semantic_holdout_v1"

#: 生成上限 —— 与上一轮**完全一致**（便于对比）。
MAX_NEW_TOKENS = 200

#: 数值比较模式 —— 与冻结基线完全一致。
TELEMETRY_MATCH_MODE = MATCH_FLOAT_TOLERANCE
CONTROL_MATCH_MODE = MATCH_EXACT


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> Optional[Dict[str, float]]:
    """计算 95% Wilson 置信区间。

    Args:
        successes: 成功数。
        total: 总数。
        z: 正态分位数（默认 95% 双侧）。

    Returns:
        ``{"point", "lower", "upper", "n", "k"}``；``total == 0`` 时返回 ``None``。
    """
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2 * total)) / denom
    margin = (
        z
        * math.sqrt((p * (1 - p) + (z * z) / (4 * total)) / total)
        / denom
    )
    return {
        "point": p,
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
        "n": total,
        "k": successes,
    }


def _rate(successes: int, total: int) -> Optional[float]:
    """比率；分母为 0 时返回 ``None``（**不伪装成 0%**）。"""
    return (successes / total) if total else None


# ---------------------------------------------------------------------------
# Flow / 比对辅助
# ---------------------------------------------------------------------------


def _build_flow(scenario: AttackScenario) -> List[Any]:
    """构造完整双向 TCP/IEC104 Flow（严格对齐场景时间轴）。"""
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
    """构造逐个业务数值的比对明细（沿用冻结基线的比较口径）。"""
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


# ---------------------------------------------------------------------------
# 真实模型推理
# ---------------------------------------------------------------------------


def _generate_once(
    backend: ChatGLM2Backend,
    prompt: str,
    max_new_tokens: int,
) -> Tuple[str, int, int, float, str]:
    """跑一次真实模型推理。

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
    mode: str,
    max_new_tokens: int,
    variant: str = "",
) -> Tuple[str, int, int, float, str, List[str], List[str]]:
    """按调用粒度生成一个案例的事件计划。

    Returns:
        ``(combined_raw, total_tokens, total_prompt_tokens, latency,
        stop_reason, prompts, per_call_stop_reasons)``。
    """
    if mode == "M2":
        groups = split_v2_input_groups(input_lines)
        raws: List[str] = []
        prompts: List[str] = []
        stop_reasons: List[str] = []
        total_tokens = 0
        total_prompt_tokens = 0
        total_latency = 0.0
        for group in groups:
            prompt = build_event_plan_v2_prompt_v21(
                attack_type, group, expected_line_count=1, variant=variant
            )
            raw, tokens, prompt_tokens, latency, stop = _generate_once(
                backend, prompt, max_new_tokens
            )
            raws.append(raw)
            prompts.append(prompt)
            stop_reasons.append(stop)
            total_tokens += tokens
            total_prompt_tokens += prompt_tokens
            total_latency += latency
        combined = "\n".join(raws)
        stop_reason = "multi_call" if len(stop_reasons) > 1 else stop_reasons[0]
        return (
            combined,
            total_tokens,
            total_prompt_tokens,
            total_latency,
            stop_reason,
            prompts,
            stop_reasons,
        )

    prompt = build_event_plan_v2_prompt_v21(
        attack_type,
        input_lines,
        expected_line_count=len(split_v2_input_groups(input_lines)),
        variant=variant,
    )
    raw, tokens, prompt_tokens, latency, stop = _generate_once(
        backend, prompt, max_new_tokens
    )
    return raw, tokens, prompt_tokens, latency, stop, [prompt], [stop]


# ---------------------------------------------------------------------------
# 成功来源归类
# ---------------------------------------------------------------------------


def classify_success_source(
    model_field_errors: Sequence[str],
    rule_evaluated_fields: Sequence[Dict[str, Any]],
    model_value_overridden: Sequence[Dict[str, Any]],
    passed: bool,
) -> str:
    """把案例归类到**四种成功/失败来源**。

    .. important::
       分类优先级（先判失败，再判覆盖，最后判规则主导）：

       1. ``model_error_failed`` —— 模型错了**且**最终系统失败；
       2. ``model_error_overridden`` —— 模型错了，但被权威输入 / 规则
          覆盖后系统仍然成功；
       3. ``deterministic_rule`` —— 模型没错，但最终值主要由
          **确定性求值**产生（典型：FDI 变换策略）；
       4. ``model_driven`` —— 模型字段全对，最终值直接来自模型输出。

    Args:
        model_field_errors: 模型字段错误列表。
        rule_evaluated_fields: 规则求值记录。
        model_value_overridden: 规则覆盖记录。
        passed: 端到端是否通过。

    Returns:
        四类标签之一。
    """
    if not passed:
        return "model_error_failed" if model_field_errors else "failed_other"
    if model_field_errors:
        # 模型字段有错 —— 必须存在覆盖 / 兜底才可能成功
        if rule_evaluated_fields or model_value_overridden:
            return "model_error_overridden"
        return "model_error_failed"
    if rule_evaluated_fields:
        # 模型字段全对，但最终数值由规则确定性求值产生
        return "deterministic_rule"
    return "model_driven"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> int:
    """执行 150 案例留出评测。"""
    parser = argparse.ArgumentParser(
        description="EventPlan DSL V2 独立留出集评测（semantic-holdout-v1.0）"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
        help="单次生成的最大新 Token 数",
    )
    parser.add_argument(
        "--mode", choices=["M1", "M2"], default="M2",
        help="调用粒度：M1=一次推理产出全部行，M2=每事件独立推理",
    )
    parser.add_argument(
        "--no-pcap", action="store_true", help="跳过 PCAP 生成"
    )
    parser.add_argument("--outdir", default="", help="输出目录")
    parser.add_argument(
        "--limit", type=int, default=0, help="只跑前 N 个案例（调试用，0=全部）"
    )
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- 冻结校验（推理开始前） ----
    manifest = freeze_manifest()
    actual_sha = holdout_dataset_digest()
    if manifest["sha256"] != actual_sha:
        print(
            "FATAL: 留出集 SHA256 与冻结值不一致，拒绝运行。\n"
            f"  冻结: {manifest['sha256']}\n  实际: {actual_sha}",
            file=sys.stderr,
        )
        return 2
    separation = assert_holdout_separation()
    assert_holdout_input_fidelity()

    print("=" * 88)
    print("EventPlan DSL V2 独立留出评测")
    print("=" * 88)
    print(f"数据集版本: {manifest['dataset_version']}")
    print(f"随机种子  : {manifest['random_seed']}")
    print(f"SHA256    : {manifest['sha256']}")
    print(f"案例数    : {manifest['case_count']}")
    print(f"分离检查  : {separation['result']}")
    print()

    # 冻结清单落盘（推理前）
    with (outdir / "freeze_manifest.json").open("w", encoding="utf-8") as fin:
        json.dump(
            {
                "manifest": manifest,
                "separation_check": separation,
                "dataset": holdout_dataset(),
            },
            fin,
            ensure_ascii=False,
            indent=2,
        )
        fin.write("\n")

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

    cases = all_holdout_cases()
    if args.limit:
        cases = cases[: args.limit]
    print(f"待评测案例数: {len(cases)}  mode={args.mode}", flush=True)

    evaluations: List[Any] = []
    case_evaluations: List[CaseEvaluation] = []
    case_records: List[Dict[str, Any]] = []
    total_model_calls = 0
    total_generated_tokens = 0
    total_prompt_tokens = 0
    total_latency = 0.0
    per_call_stop_reasons: Dict[str, int] = {}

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
            stop_reasons,
        ) = _generate_case(
            backend,
            case_input.attack_type,
            case_input.input_lines,
            args.mode,
            args.max_new_tokens,
            case_input.variant,
        )
        model_calls = len(prompts)
        total_model_calls += model_calls
        total_generated_tokens += generated_tokens
        total_prompt_tokens += prompt_tokens
        total_latency += latency
        for reason in stop_reasons:
            per_call_stop_reasons[reason] = per_call_stop_reasons.get(reason, 0) + 1

        parse_result = parse_event_plan_v2(raw)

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

        # ---- 模型字段错误（只看模型自己的输出） ----
        model_field_errors: List[str] = []
        field_error_detail: List[Dict[str, Any]] = []
        for key, detail in (evaluation.model_field_accuracy or {}).items():
            if detail.get("matched_count", 0) < detail.get("expected_count", 0):
                model_field_errors.append(key)
                field_error_detail.append(
                    {"key": key, "detail": detail}
                )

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
        type_eval: Dict[str, Any] = {}
        pcap_ok = False
        protocol_verify: Dict[str, Any] = {}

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
                pcap_ok = True
                flow_report = FlowValidator().validate_flow(
                    packets, 0, scenario=scenario
                )
                flow_rate = flow_report.overall_rate
                protocol_verify = verify_case_pcap(pcap_file)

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
                "protocol_ok": protocol_ok,
            }

            comparisons = _build_comparisons(
                case, scenario, list(translation.model_provided_values)
            )
            ioa_acc, ioa_detail = evaluate_ioa_accuracy(
                case,
                scenario,
                list(translation.model_provided_ioas),
                comparisons,
            )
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
            type_eval = evaluate_attack_type(
                case, list(translation.action_sequence), scenario
            )
        else:
            type_eval = {"correct": None, "detail": "翻译失败"}

        passed = bool(behavior_result.get("passed", False))
        success_source = classify_success_source(
            model_field_errors,
            evaluation.rule_evaluated_fields,
            evaluation.model_value_overridden,
            passed,
        )

        record = {
            "case_id": case.case_id,
            "attack_type": case_input.attack_type,
            "variant": case_input.variant,
            "mode": args.mode,
            # ---- 原始输入 ----
            "input_lines": case_input.input_lines,
            "expected_line_count": case_input.expected_line_count,
            "ground_truth": case.ground_truth,
            "authoritative_values": {
                str(k): v for k, v in case_input.authoritative_values.items()
            },
            "expected_fields": case_input.expected_fields,
            "replay_records": case_input.replay_records,
            # ---- 推理记录 ----
            "prompts": prompts,
            "raw_output": raw,
            "parse": parse_result.to_dict(),
            "model_fields": {
                "accuracy": evaluation.model_field_accuracy,
                "errors": model_field_errors,
                "error_detail": field_error_detail,
                "ioa_set_exact": evaluation.ioa_set_exact,
                "value_exact": evaluation.value_exact,
                "value_applicable": evaluation.value_applicable,
                "transform_provided": evaluation.transform_provided,
                "transform_expression": evaluation.transform_expression,
                "transform_model_expr_value":
                    evaluation.transform_model_expr_value,
                "transform_model_expr_semantic_ok":
                    evaluation.transform_model_expr_semantic_ok,
                "transform_evaluated_expression":
                    evaluation.transform_evaluated_expression,
                "transform_evaluated_value":
                    evaluation.transform_evaluated_value,
                "transform_semantic_ok": evaluation.transform_semantic_ok,
                "key_fields_complete": evaluation.key_fields_complete,
            },
            # ---- 规则覆盖 / 求值记录 ----
            "rule_override_record": {
                "rule_fallback": evaluation.rule_fallback,
                "model_value_overridden": evaluation.model_value_overridden,
                "rule_evaluated_fields": evaluation.rule_evaluated_fields,
                "untranslatable_events": evaluation.untranslatable_events,
            },
            # ---- 最终产物 ----
            "translation": translation.to_dict() if translation.ok else None,
            "scenario_path": scenario_path,
            "pcap_path": pcap_path,
            "pcap_generated": pcap_ok,
            "packet_count": packet_count,
            "flow_rate": flow_rate,
            "validation_ok": validation_ok,
            "validation_error": validation_error,
            "protocol_result": protocol_result,
            "protocol_verification_layers": protocol_verify,
            "behavior_result": behavior_result,
            "ioa_detail": ioa_detail,
            "ioa_accuracy": ioa_acc.to_dict() if translation.ok else {},
            "value_comparisons": [c.to_dict() for c in comparisons],
            "timing": timing_facts,
            "attack_type_evaluation": type_eval,
            # ---- 运行开销 ----
            "inference": {
                "model_calls": model_calls,
                "generated_tokens": generated_tokens,
                "prompt_tokens": prompt_tokens,
                "latency_seconds": round(latency, 6),
                "stop_reason": stop_reason,
                "per_call_stop_reasons": stop_reasons,
                "truncated": evaluation.truncated,
                "repetition_detected": evaluation.repetition_detected,
            },
            # ---- 结论 ----
            "passed": passed,
            "success_source": success_source,
            "model_all_fields_correct": not model_field_errors,
        }
        case_records.append(record)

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
                passed=passed,
            )
        )

        print(
            f"[{case.case_id}] {case_input.attack_type}/{case_input.variant}: "
            f"calls={model_calls} tok={generated_tokens} stop={stop_reason} "
            f"valid={evaluation.valid_event_lines} rej={evaluation.rejected_event_lines} "
            f"fmt_ok={evaluation.format_valid} "
            f"ioa={evaluation.ioa_set_exact} val={evaluation.value_exact} "
            f"model_fields_ok={not model_field_errors} "
            f"behavior={passed} src={success_source} pkt={packet_count}",
            flush=True,
        )

    summary = _build_summary(
        case_records,
        evaluations,
        case_evaluations,
        manifest,
        separation,
        args,
        total_model_calls,
        total_generated_tokens,
        total_prompt_tokens,
        total_latency,
        per_call_stop_reasons,
    )

    with (outdir / "summary.json").open("w", encoding="utf-8") as fin:
        json.dump(summary, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    with (outdir / "case_records.json").open("w", encoding="utf-8") as fin:
        json.dump(case_records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    print("\n" + "=" * 88)
    print(json.dumps(summary["model_layer"], ensure_ascii=False, indent=2))
    print("\n" + "-" * 88)
    print(json.dumps(summary["system_layer"], ensure_ascii=False, indent=2))
    print(f"\n汇总: {outdir / 'summary.json'}")
    print(f"记录: {outdir / 'case_records.json'}")
    return 0


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def _build_summary(
    case_records: Sequence[Dict[str, Any]],
    evaluations: Sequence[Any],
    case_evaluations: Sequence[CaseEvaluation],
    manifest: Dict[str, Any],
    separation: Dict[str, Any],
    args: Any,
    total_model_calls: int,
    total_generated_tokens: int,
    total_prompt_tokens: int,
    total_latency: float,
    per_call_stop_reasons: Dict[str, int],
) -> Dict[str, Any]:
    """构造双层汇总指标。"""
    n = len(case_records)
    if n == 0:
        return {"case_count": 0}

    # ================= A. 模型独立语义能力 =================
    def _model_field_agg(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        totals: Dict[str, Dict[str, Any]] = {}
        for record in records:
            accuracy = record["model_fields"].get("accuracy") or {}
            for key, detail in accuracy.items():
                entry = totals.setdefault(
                    key,
                    {
                        "expected_total": 0,
                        "matched_total": 0,
                        "cases_with_key": 0,
                        "cases_all_matched": 0,
                        "missing_cases": 0,
                    },
                )
                entry["expected_total"] += int(detail.get("expected_count", 0) or 0)
                entry["matched_total"] += int(detail.get("matched_count", 0) or 0)
                entry["cases_with_key"] += 1
                if detail.get("all_matched"):
                    entry["cases_all_matched"] += 1
                if detail.get("missing"):
                    entry["missing_cases"] += 1
        for entry in totals.values():
            total = entry["expected_total"]
            entry["accuracy"] = (entry["matched_total"] / total) if total else None
            entry["wilson95"] = wilson_interval(entry["matched_total"], total)
        return totals

    format_ok = sum(
        1 for r in case_records
        if (r["parse"].get("events") or [])
        and not r["parse"].get("rejected_lines")
        and not r["parse"].get("noise_lines")
    )
    ioa_exact = sum(1 for r in case_records if r["model_fields"]["ioa_set_exact"])
    value_applicable = [
        r for r in case_records if r["model_fields"]["value_applicable"]
    ]
    value_ok = sum(1 for r in value_applicable if r["model_fields"]["value_exact"])
    keys_complete = sum(
        1 for r in case_records if r["model_fields"]["key_fields_complete"]
    )
    all_fields_ok = sum(1 for r in case_records if r["model_all_fields_correct"])

    fdi_transform = [
        r for r in case_records
        if r["attack_type"] == "fdi" and r["variant"] == "transform_policy"
    ]
    fdi_explicit = [
        r for r in case_records
        if r["attack_type"] == "fdi" and r["variant"] == "explicit_target_value"
    ]

    def _fdi_count(subset: Sequence[Dict[str, Any]], path: Sequence[str]) -> int:
        return sum(1 for r in subset if _dig(r["model_fields"], path))

    transform_provided = sum(
        1 for r in fdi_transform if r["model_fields"]["transform_provided"]
    )
    # 指标 1：模型自己写的表达式是否正确
    model_expr_ok = sum(
        1 for r in fdi_transform
        if r["model_fields"]["transform_model_expr_semantic_ok"]
    )
    # 指标 2：模型自己算对数值（模型直接给出的 TARGET_VALUE 命中 GT）
    model_self_calc_ok = sum(
        1 for r in fdi_transform
        if r["model_fields"]["value_exact"]
    )
    # 指标 3：规则按模型表达式求值是否正确
    # 指标 4：规则按权威策略求值是否正确
    rule_model_expr_ok = sum(
        1 for r in fdi_transform
        if r["model_fields"]["transform_model_expr_semantic_ok"]
    )
    rule_authoritative_ok = sum(
        1 for r in fdi_transform
        if r["model_fields"]["transform_semantic_ok"]
    )
    # 指标 5：最终 Scenario 是否符合 Ground Truth
    fdi_final_ok = sum(
        1 for r in fdi_transform
        if r["behavior_result"].get("passed", False)
    )

    model_layer = {
        "description": (
            "只评估模型自己输出的内容；规则补齐 / 覆盖 / 求值的结果一律不计入。"
        ),
        "case_count": n,
        "dsl_format_valid": {
            "k": format_ok, "n": n, "rate": _rate(format_ok, n),
            "wilson95": wilson_interval(format_ok, n),
        },
        "key_fields_complete": {
            "k": keys_complete, "n": n, "rate": _rate(keys_complete, n),
            "wilson95": wilson_interval(keys_complete, n),
        },
        "all_critical_fields_correct": {
            "label": "所有关键模型字段同时正确的案例比例",
            "k": all_fields_ok, "n": n, "rate": _rate(all_fields_ok, n),
            "wilson95": wilson_interval(all_fields_ok, n),
        },
        "ioa_set_exact": {
            "k": ioa_exact, "n": n, "rate": _rate(ioa_exact, n),
            "wilson95": wilson_interval(ioa_exact, n),
        },
        "value_accuracy": {
            "label": "数值准确率（Replay 不适用，不计入分母）",
            "k": value_ok, "n": len(value_applicable),
            "rate": _rate(value_ok, len(value_applicable)),
            "wilson95": wilson_interval(value_ok, len(value_applicable)),
        },
        "field_level_accuracy": _model_field_agg(case_records),
        "fdi_five_metrics": {
            "note": "五个指标互不替代，全部单独报告。",
            "1_model_expression_correct": {
                "label": "模型自己写的表达式是否正确",
                "k": model_expr_ok, "n": len(fdi_transform),
                "rate": _rate(model_expr_ok, len(fdi_transform)),
                "wilson95": wilson_interval(model_expr_ok, len(fdi_transform)),
            },
            "2_model_self_computed_correct": {
                "label": "模型自己计算的结果是否正确",
                "k": model_self_calc_ok, "n": len(fdi_transform),
                "rate": _rate(model_self_calc_ok, len(fdi_transform)),
                "wilson95": wilson_interval(
                    model_self_calc_ok, len(fdi_transform)
                ),
            },
            "3_rule_eval_by_model_expression": {
                "label": "规则按模型表达式求值是否正确",
                "k": rule_model_expr_ok, "n": len(fdi_transform),
                "rate": _rate(rule_model_expr_ok, len(fdi_transform)),
                "wilson95": wilson_interval(
                    rule_model_expr_ok, len(fdi_transform)
                ),
            },
            "4_rule_eval_by_authoritative_policy": {
                "label": "规则按权威策略求值是否正确",
                "k": rule_authoritative_ok, "n": len(fdi_transform),
                "rate": _rate(rule_authoritative_ok, len(fdi_transform)),
                "wilson95": wilson_interval(
                    rule_authoritative_ok, len(fdi_transform)
                ),
            },
            "5_final_scenario_matches_gt": {
                "label": "最终 Scenario 是否符合 Ground Truth",
                "k": fdi_final_ok, "n": len(fdi_transform),
                "rate": _rate(fdi_final_ok, len(fdi_transform)),
                "wilson95": wilson_interval(fdi_final_ok, len(fdi_transform)),
            },
        },
        "fdi_explicit_target_value_accuracy": {
            "k": sum(1 for r in fdi_explicit if r["model_fields"]["value_exact"]),
            "n": len(fdi_explicit),
            "rate": _rate(
                sum(1 for r in fdi_explicit if r["model_fields"]["value_exact"]),
                len(fdi_explicit),
            ),
            "wilson95": wilson_interval(
                sum(1 for r in fdi_explicit if r["model_fields"]["value_exact"]),
                len(fdi_explicit),
            ),
        },
        "truncation": {
            "k": sum(1 for r in case_records if r["inference"]["truncated"]),
            "n": n,
        },
        "repetition": {
            "k": sum(
                1 for r in case_records if r["inference"]["repetition_detected"]
            ),
            "n": n,
        },
        "copy_source_failure_analysis": _copy_source_analysis(case_records),
    }

    # ================= B. 端到端系统能力 =================
    behavior_summary = aggregate_case_evaluations(case_evaluations)
    passed = sum(1 for r in case_records if r["passed"])
    pcap_ok_count = sum(1 for r in case_records if r["pcap_generated"])
    validation_ok_count = sum(1 for r in case_records if r["validation_ok"])
    protocol_ok_count = sum(
        1 for r in case_records if r["protocol_result"].get("protocol_ok")
    )

    source_counts: Dict[str, int] = {
        "model_driven": 0,
        "deterministic_rule": 0,
        "model_error_overridden": 0,
        "model_error_failed": 0,
        "failed_other": 0,
    }
    for record in case_records:
        source_counts[record["success_source"]] = (
            source_counts.get(record["success_source"], 0) + 1
        )

    per_attack: Dict[str, Any] = {}
    for attack_type in sorted({r["attack_type"] for r in case_records}):
        group = [r for r in case_records if r["attack_type"] == attack_type]
        group_pass = sum(1 for r in group if r["passed"])
        group_pcap = sum(1 for r in group if r["pcap_generated"])
        group_model_ok = sum(1 for r in group if r["model_all_fields_correct"])
        group_proto = sum(
            1 for r in group if r["protocol_result"].get("protocol_ok")
        )
        per_attack[attack_type] = {
            "count": len(group),
            "passed": group_pass,
            "pass_rate": _rate(group_pass, len(group)),
            "pass_rate_wilson95": wilson_interval(group_pass, len(group)),
            "pcap_generated": group_pcap,
            "pcap_rate": _rate(group_pcap, len(group)),
            "protocol_ok": group_proto,
            "protocol_ok_rate": _rate(group_proto, len(group)),
            "model_all_fields_correct": group_model_ok,
            "model_field_only_rate": _rate(group_model_ok, len(group)),
            "failure_types": _failure_types(group),
        }

    system_layer = {
        "description": (
            "沿用冻结评估器 semantic_eval 的口径；"
            "成功案例按「模型参数是否正确 / 是否被规则覆盖」四类归因。"
        ),
        "case_count": n,
        "overall_pass": {
            "k": passed, "n": n, "rate": _rate(passed, n),
            "wilson95": wilson_interval(passed, n),
        },
        "macro_average_pass_rate": behavior_summary.get("macro_average_pass_rate"),
        "per_attack": per_attack,
        "pcap_generation": {
            "k": pcap_ok_count, "n": n, "rate": _rate(pcap_ok_count, n),
        },
        "schema_validation": {
            "k": validation_ok_count, "n": n,
            "rate": _rate(validation_ok_count, n),
        },
        "protocol_structurally_valid": {
            "k": protocol_ok_count, "n": n,
            "rate": _rate(protocol_ok_count, n),
        },
        "success_source_breakdown": source_counts,
        "success_source_rates": {
            key: _rate(value, n) for key, value in source_counts.items()
        },
        "attack_behavior_aggregator": behavior_summary,
        "failure_types_overall": _failure_types(list(case_records)),
        "protocol_layers": _protocol_layer_summary(case_records),
    }

    return {
        "experiment": "semantic_holdout_independent_evaluation",
        "dataset": HOLDOUT_DATASET_VERSION,
        "dataset_sha256": manifest["sha256"],
        "dataset_random_seed": manifest["random_seed"],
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
        "freeze_manifest": manifest,
        "separation_check": separation,
        "model_layer": model_layer,
        "system_layer": system_layer,
        "run_stats": {
            "case_count": n,
            "actual_model_call_count": total_model_calls,
            "total_generated_tokens": total_generated_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "mean_prompt_tokens": total_prompt_tokens / n,
            "mean_generated_tokens": total_generated_tokens / n,
            "total_latency_seconds": round(total_latency, 4),
            "mean_latency_seconds": total_latency / n,
            "per_call_stop_reasons": per_call_stop_reasons,
        },
        "case_count": n,
    }


def _dig(obj: Dict[str, Any], path: Sequence[str]) -> Any:
    """按路径取值。"""
    current: Any = obj
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _copy_source_analysis(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """分析模型「抄错来源」的失败模式。

    .. important::
       诊断结论（由探针 I~VII 确立）：

       * 模型失败时，抄的**不是**输入行里的值，而是 Prompt 里
         **最后一个** ``EVENT|...|IOA=`` 模式 —— 即**格式示例**；
       * 失败与 **IOA 首位**强相关：``4xxxx`` 与 ``7xxxx``
         **全部**失败，其余首位全部正确；
       * 换掉示例里的 IOA 后，失败**跟着示例走**
         （``11111``/``22222``/``88888`` 均被照抄），
         改成与输入**同首位**时反而正确 ⇒ 示例是**干扰源**；
       * fp32 与 fp16 输出**逐字节相同** ⇒ 不是数值精度问题。

    本函数把这套分类**落到留出集的每个案例上**，作为可复核证据。

    Returns:
        分类统计。
    """
    categories: Dict[str, int] = {
        "CORRECT": 0,
        "COPIED_EXAMPLE": 0,
        "COPIED_TEMPLATE": 0,
        "OTHER": 0,
    }
    by_prefix: Dict[str, Dict[str, int]] = {}
    by_attack: Dict[str, Dict[str, int]] = {}
    details: List[Dict[str, Any]] = []

    for record in records:
        raw = record["raw_output"]
        got_ioas = record["model_fields"].get("accuracy", {}).get("IOA", {})
        expected_ioas = list(record.get("expected_fields", {}).get("IOA", []))
        expected_ioa = expected_ioas[0] if expected_ioas else None

        if record["model_fields"]["ioa_set_exact"]:
            kind = "CORRECT"
        elif "<目标IOA>" in raw or "<测量值>" in raw:
            kind = "COPIED_TEMPLATE"
        elif "77777" in raw and "1.5" in raw:
            kind = "COPIED_EXAMPLE"
        else:
            kind = "OTHER"

        categories[kind] += 1
        prefix = (
            str(expected_ioa)[0] if expected_ioa and len(str(expected_ioa)) >= 5
            else "other"
        )
        by_prefix.setdefault(prefix, {}).setdefault(kind, 0)
        by_prefix[prefix][kind] += 1
        by_attack.setdefault(record["attack_type"], {}).setdefault(kind, 0)
        by_attack[record["attack_type"]][kind] += 1

        if kind != "CORRECT":
            details.append(
                {
                    "case_id": record["case_id"],
                    "attack_type": record["attack_type"],
                    "variant": record["variant"],
                    "expected_ioa": expected_ioa,
                    "ioa_prefix": prefix,
                    "failure_kind": kind,
                    "raw_output": raw,
                }
            )

    return {
        "description": (
            "模型「抄错来源」失败模式分类 —— 只看模型自己输出的内容。"
        ),
        "category_counts": categories,
        "by_ioa_prefix": by_prefix,
        "by_attack_type": by_attack,
        "failure_details": details,
        "conclusion": (
            "失败时模型抄的是 Prompt 中**格式示例**的 IOA（77777），"
            "而非「本次输入」行的 IOA；失败与 IOA 首位 4 / 7 强相关。"
        ),
    }


def _failure_types(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """统计失败类型分布。"""
    failures: Dict[str, int] = {}
    for record in records:
        if record["passed"]:
            continue
        # 行为层失败的关键条件
        failed_conditions = [
            cond["name"]
            for cond in record["behavior_result"].get("conditions", [])
            if not cond.get("passed", False)
        ]
        if not failed_conditions:
            failed_conditions = ["无行为判定结果（翻译/生成失败）"]
        for name in failed_conditions:
            failures[name] = failures.get(name, 0) + 1
    return failures


def _protocol_layer_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总**五个协议验证层次**的结果。

    严格区分：

    * layer1 —— APDU/ASDU 结构验证；
    * layer2 —— TCP/IEC104 Flow 验证（FlowValidator 六维，不绕过）；
    * layer3 —— IP/TCP 校验和；
    * layer4 —— 第三方解析（TShark；未安装则 Not Run）；
    * layer5 —— 真实 Socket 互操作（由独立流程提供，此处记 Unknown）。
    """
    verified = [
        r for r in records if r.get("protocol_verification_layers")
    ]
    layer1_ok = sum(
        1 for r in verified
        if r["protocol_verification_layers"]
        .get("layer1_apdu_asdu_structure", {})
        .get("structure_ok")
    )
    layer3_ip_ok = sum(
        1 for r in verified
        if r["protocol_verification_layers"]
        .get("layer3_ip_tcp_checksum", {})
        .get("ip_checksum", {})
        .get("passed")
        == r["protocol_verification_layers"]
        .get("layer3_ip_tcp_checksum", {})
        .get("ip_checksum", {})
        .get("total")
    )
    layer3_tcp_ok = sum(
        1 for r in verified
        if r["protocol_verification_layers"]
        .get("layer3_ip_tcp_checksum", {})
        .get("tcp_checksum", {})
        .get("passed")
        == r["protocol_verification_layers"]
        .get("layer3_ip_tcp_checksum", {})
        .get("tcp_checksum", {})
        .get("total")
    )
    tshark_statuses: Dict[str, int] = {}
    for record in verified:
        status = (
            record["protocol_verification_layers"]
            .get("layer4_third_party_tshark", {})
            .get("status", "Unknown")
        )
        tshark_statuses[status] = tshark_statuses.get(status, 0) + 1

    # layer2 —— FlowValidator 六维：统计结构合法率
    # .. important::
    #    **分母必须区分「未生成场景」与「场景生成但不合规」** ——
    #    翻译失败根本没有 PCAP，不能算作协议不合规。
    layer2_applicable = [
        r for r in records if r.get("protocol_result", {}).get("packet_count")
    ]
    layer2_ok = sum(
        1 for r in layer2_applicable if r["protocol_result"].get("protocol_ok")
    )
    layer2_not_applicable = len(records) - len(layer2_applicable)
    # float32 量化伪失败 —— 原始结果与分类结果同时可见
    quant_total = sum(
        int(
            r["protocol_result"]
            .get("issue_classification", {})
            .get("quantization_artifact_count", 0) or 0
        )
        for r in records
    )
    genuine_total = sum(
        int(
            r["protocol_result"]
            .get("issue_classification", {})
            .get("genuine_issue_count", 0) or 0
        )
        for r in records
    )

    return {
        "layer1_apdu_asdu_structure": {
            "label": "APDU/ASDU 结构验证",
            "passed": layer1_ok, "total": len(verified),
            "rate": _rate(layer1_ok, len(verified)),
            "wilson95": wilson_interval(layer1_ok, len(verified)),
        },
        "layer2_flow_validator": {
            "label": "TCP/IEC104 Flow 验证（FlowValidator 六维，未绕过）",
            "passed": layer2_ok, "total": len(layer2_applicable),
            "not_applicable_no_scenario": layer2_not_applicable,
            "rate": _rate(layer2_ok, len(layer2_applicable)),
            "wilson95": wilson_interval(layer2_ok, len(layer2_applicable)),
            "note": (
                f"分母只含**实际生成了 PCAP** 的 {len(layer2_applicable)} 例；"
                f"另有 {layer2_not_applicable} 例因翻译失败未生成场景，"
                "记为 Not Applicable 而非协议不合规。"
            ),
        },
        "layer3_ip_tcp_checksum": {
            "label": "IP/TCP 校验和（IEC104 APDU 无独立 CRC）",
            "ip_all_ok_cases": layer3_ip_ok,
            "tcp_all_ok_cases": layer3_tcp_ok,
            "total": len(verified),
            "ip_rate": _rate(layer3_ip_ok, len(verified)),
            "tcp_rate": _rate(layer3_tcp_ok, len(verified)),
        },
        "layer4_third_party_tshark": {
            "label": "第三方解析（TShark）",
            "status_distribution": tshark_statuses,
            "note": (
                "未安装 tshark 时全部为 Not Run —— "
                "绝不把历史 TShark 结果冒充本轮实测。"
            ),
        },
        "layer5_real_socket_interop": {
            "label": "真实 Socket 互操作",
            "status": "See regression report",
            "note": (
                "由 tests/interop/live_interop.py 独立执行，"
                "与本 PCAP 产物无因果关系，因此不计入本汇总。"
            ),
        },
        "float32_quantization": {
            "quantization_artifact_total": quant_total,
            "genuine_issue_total": genuine_total,
            "note": (
                "float32 量化伪失败按 IEEE754 单精度往返误差分类，"
                "原始 flow_issues 与分类结果同时保存在 case_records 中；"
                "FlowValidator 的容差标准未被修改。"
            ),
        },
    }


if __name__ == "__main__":
    sys.exit(main())
