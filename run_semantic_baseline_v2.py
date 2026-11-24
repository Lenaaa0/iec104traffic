"""V2 攻击语义基线运行器 —— 真实模型推理 + 分层评估。

本脚本执行本轮评测的完整链路：

1. 加载固定版本测试集（50 个参数化案例，带 Ground Truth）；
2. 用 **ChatGLM2-6B 纯基座模型**（不加载任何 PEFT checkpoint）
   走 ``event_plan`` 推理路径，**贪心解码**（``do_sample=False``）；
3. 每个案例记录：原始输出、解析结果、被拒行、字段归属、耗时、Token 数；
4. 确定性翻译 → 双向 TCP/IEC104 Flow → PCAP；
5. 三层评估：模型输出质量 / 协议质量 / **攻击行为硬性判定**；
6. 时序事实**从最终 PCAP 时间戳重算**（不依赖 Scenario 声明值）；
7. 产出逐案例记录与结构化汇总。

用法::

    python run_semantic_baseline_v2.py \
        --model-path models/chatglm2/chatglm2-6b \
        --outdir output/iec104_integration/semantic_baseline_v2
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from iec104_generation.benchmarks import (
    BenchmarkCase,
    all_benchmark_cases,
    benchmark_dataset,
)
from iec104_generation.event_plan import EventPlanTranslator
from iec104_generation.event_validator import validate_scenario_dict
from iec104_generation.flow_validator import FlowValidator
from iec104_generation.llm_adapter import TrafficLLMAdapter
from iec104_generation.pcap_writer import read_pcap_meta, write_pcap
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
from iec104_generation.trafficllm_backend import ChatGLM2Backend

#: 数值比较模式：遥测值用浮点容差，控制命令值用精确匹配。
TELEMETRY_MATCH_MODE = MATCH_FLOAT_TOLERANCE
CONTROL_MATCH_MODE = MATCH_EXACT

#: 上一阶段的 5 个标准场景 → 本轮对应案例（用于回归对比）。
BASELINE_COMPARISON = {
    "normal": "normal_01",
    "fdi": "fdi_01",
    "replay": "replay_01",
    "flood": "flood_01",
    "unauthorized": "unauthorized_01",
}


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _build_flow(scenario: AttackScenario) -> List[object]:
    """构造完整双向 TCP/IEC104 Flow（**严格对齐场景时间轴**）。"""
    builder = TcpFlowBuilder(
        client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
        server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        client_isn=1000,
        server_isn=5000,
        base_timestamp=1_700_000_000.0,
    )
    return builder.build_scenario_flow_at(scenario)


def _protocol_report(
    scenario: AttackScenario, packets: List[object]
) -> Dict[str, Any]:
    """协议层评估（层次 B）。"""
    report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
    issues = [i.to_dict() for i in report.flow_issues]
    classification = classify_protocol_issues(issues)
    return {
        "overall_rate": report.overall_rate,
        "rates": report.rates,
        "counts": {
            k: {"passed": p, "total": t} for k, (p, t) in report.counts.items()
        },
        "flow_issues": issues,
        "issue_classification": classification,
        "packet_count": len(packets),
    }


def _translator_for(case: BenchmarkCase) -> EventPlanTranslator:
    """按案例的攻击策略构造确定性翻译器。

    **时序参数全部由规则给定** —— 模型不表达时间。
    """
    gt = case.ground_truth
    attack_type = case.attack_type

    repeat = 1
    interval = 0.01
    target_duration = case.duration_seconds

    if attack_type == "replay":
        rounds = int(gt.get("replay_rounds", 1))
        records = max(1, len(gt.get("replay_records", [])))
        repeat = rounds
        interval = 0.01
        target_duration = case.duration_seconds
    elif attack_type == "flood":
        rounds = int(gt.get("flood_rounds", 1))
        gap = float(gt.get("flood_frame_gap", 0.01))
        repeat = rounds
        interval = gap
        target_duration = float(gt.get("flood_duration", gap * rounds))

    originator = 0
    if attack_type == "unauthorized":
        originator = int(gt.get("unauthorized_subject", 0))

    return EventPlanTranslator(
        ca=case.ca,
        interval=interval,
        repeat_data_events=repeat,
        target_duration=target_duration,
        originator=originator,
    )


def _field_provenance(
    outcome_plan_parse: Any,
    translation: Any,
    scenario: Optional[AttackScenario],
) -> Dict[str, Any]:
    """构建**模型贡献归属表**。

    对每个关键字段标注来源类别：

    * ``model`` —— 模型原始输出直接给出；
    * ``rule`` —— 规则引擎生成（TypeID / COT / CA / 序号 / 时序 / 重复轮数）；
    * ``scaffold`` —— 协议会话骨架补齐（缺失的 STARTDT / STOPDT）；
    * ``fixture`` —— 手写测试数据；
    * ``scripted`` —— 预设脚本数据。
    """
    model_actions: List[str] = []
    model_ioas: List[int] = []
    model_values: List[float] = []
    if outcome_plan_parse is not None and outcome_plan_parse.ok:
        for ev in outcome_plan_parse.events:
            model_actions.append(ev.action)
            if ev.ioa is not None:
                model_ioas.append(ev.ioa)
            if ev.value is not None:
                model_values.append(ev.value)

    scaffold = list(getattr(translation, "scaffold_completions", []) or [])
    rule_expanded = int(getattr(translation, "rule_expanded_events", 0) or 0)
    originator = 0
    if scenario is not None:
        for event in scenario.events:
            if event.kind == EventKind.CONTROL and event.asdu is not None:
                originator = event.asdu.originator
                break

    def _entry(source: str, model_direct: bool, detail: str) -> Dict[str, Any]:
        return {
            "source": source,
            "model_direct": model_direct,
            "detail": detail,
        }

    table = {
        "攻击类型": _entry(
            "model",
            True,
            "由模型输出的动作集合决定（MEASURE/COMMAND/…），"
            "评估器按语义特征判定",
        ),
        "事件动作": _entry(
            "model",
            True,
            f"模型直接给出 {len(model_actions)} 个动作: {model_actions}",
        ),
        "通信方向": _entry(
            "model",
            True,
            "模型在 DSL 的 <IN>/<OUT> 位置直接给出，逐事件保留",
        ),
        "目标 IOA": _entry(
            "model",
            True,
            f"模型直接给出 IOA: {model_ioas}",
        ),
        "业务数值": _entry(
            "model",
            True,
            f"模型直接给出 VALUE: {model_values}",
        ),
        "攻击重复次数": _entry(
            "rule",
            False,
            f"重放/洪泛轮数由 EventPlanTranslator 的 repeat_data_events 给定，"
            f"规则扩展出 {rule_expanded} 个数据事件",
        ),
        "持续时间": _entry(
            "rule",
            False,
            "场景 duration_seconds 由攻击策略给定（模型不表达时间）",
        ),
        "发送频率": _entry(
            "rule",
            False,
            "事件间隔由 EventPlanTranslator 的 interval 给定（模型不表达时间）",
        ),
        "STARTDT/STOPDT": _entry(
            "scaffold" if scaffold else "model",
            not scaffold,
            (
                f"模型未给出完整会话骨架，规则补齐: {scaffold}"
                if scaffold
                else "模型给出了完整的会话骨架"
            ),
        ),
        "TCP 序列号": _entry(
            "rule",
            False,
            "N(S)/N(R) 由 ScenarioEncoder 状态机与 TcpFlowBuilder 维护",
        ),
        "发起者地址 OA": _entry(
            "rule",
            False,
            f"OA = {originator}，由攻击策略（授权关系）给定，模型不表达 OA",
        ),
    }
    return table


# ---------------------------------------------------------------------------
# 单案例执行
# ---------------------------------------------------------------------------


def run_case(
    case: BenchmarkCase,
    backend: ChatGLM2Backend,
    outdir: Path,
) -> Dict[str, Any]:
    """执行单个案例的完整评测链路。"""
    record: Dict[str, Any] = {
        "case_id": case.case_id,
        "attack_type": case.attack_type,
        "variant": case.variant,
        "input_prompt": "",
        "raw_model_output": "",
        "parsed_events": [],
        "rejected_lines": [],
        "expected_values": list(case.ground_truth.get("expected_values", [])),
        "actual_values": [],
        "field_provenance": {},
        "latency_seconds": None,
        "generated_tokens": None,
        "prompt_tokens": None,
        "schema_result": None,
        "semantic_result": None,
        "protocol_result": None,
        "behavior_result": None,
        "error": "",
    }

    translator = _translator_for(case)
    adapter = TrafficLLMAdapter(backend=backend, translator=translator)

    # --- 真实模型推理 ---
    wall_start = time.perf_counter()
    try:
        outcome = adapter.generate_event_plan(
            case.description,
            name=case.name,
            source_device=case.source_device,
            target_device=case.target_device,
            source_ip=case.source_ip,
            target_ip=case.target_ip,
            source_port=case.source_port,
            target_port=case.target_port,
            description=case.description,
            parameters=case.parameters,
            originator=(
                int(case.ground_truth.get("unauthorized_subject", 0))
                if case.attack_type == "unauthorized"
                else 0
            ),
        )
    except Exception as exc:  # 推理失败必须保留失败记录
        record["error"] = f"模型推理异常: {type(exc).__name__}: {exc}"
        record["wall_seconds"] = time.perf_counter() - wall_start
        record["passed"] = False
        return record

    record["wall_seconds"] = time.perf_counter() - wall_start
    record["input_prompt"] = outcome.prompt
    record["raw_model_output"] = outcome.raw_output
    record["latency_seconds"] = outcome.latency_seconds
    record["generated_tokens"] = outcome.generated_tokens
    record["prompt_tokens"] = outcome.prompt_tokens
    record["model_mode"] = outcome.mode
    record["provenance"] = outcome.provenance

    plan_parse = outcome.plan_parse
    parsed_events: List[Dict[str, Any]] = []
    rejected_lines: List[str] = []
    total_lines = 0
    if plan_parse is not None:
        parsed_events = [e.to_dict() for e in plan_parse.events]
        rejected_lines = list(plan_parse.rejected_lines)
        total_lines = len(parsed_events) + len(rejected_lines)
    record["parsed_events"] = parsed_events
    record["rejected_lines"] = rejected_lines
    record["total_event_lines"] = total_lines
    record["valid_event_lines"] = len(parsed_events)
    record["rejected_event_lines"] = len(rejected_lines)

    # --- 模型输出质量 ---
    model_output: Dict[str, Any] = {
        "raw_json_success": _is_raw_json(outcome.raw_output),
        "dsl_format_valid": _is_dsl_format(outcome.raw_output),
        "dsl_parse_success": bool(plan_parse and plan_parse.ok),
        "scenario_json_valid": False,
        "schema_pass": False,
        "attack_type_correct": None,
        "target_device_correct": None,
        "business_value_correct": None,
        "total_event_lines": total_lines,
        "valid_event_lines": len(parsed_events),
        "rejected_event_lines": len(rejected_lines),
        "mode": outcome.mode,
        "error": outcome.error,
    }

    if outcome.scenario is None:
        record["error"] = outcome.error or "模型未产出可用场景"
        record["model_output"] = model_output
        record["passed"] = False
        return record

    scenario = outcome.scenario
    record["scenario_event_count"] = len(scenario.events)

    # --- Schema / 语义校验 ---
    validation = validate_scenario_dict(scenario.to_dict())
    record["schema_result"] = {
        "ok": validation.ok,
        "errors": [str(e) for e in validation.errors],
        "warnings": [str(w) for w in validation.warnings],
    }
    record["semantic_result"] = {
        "ok": validation.ok,
        "error_count": len(validation.errors),
        "warning_count": len(validation.warnings),
    }
    model_output["schema_pass"] = validation.ok
    model_output["scenario_json_valid"] = _is_serializable_json(scenario.to_dict())
    model_output["target_device_correct"] = scenario.target_device == case.target_device

    # --- 攻击类型识别 ---
    actions = [e["action"] for e in parsed_events]
    type_eval = evaluate_attack_type(case, actions, scenario)
    model_output["attack_type_correct"] = type_eval["correct"]
    record["attack_type_evaluation"] = type_eval

    # --- 字段归属 ---
    translation = outcome.plan_translation
    record["field_provenance"] = _field_provenance(plan_parse, translation, scenario)
    record["model_provided_ioas"] = list(outcome.model_provided_ioas)
    record["model_provided_values"] = list(outcome.model_provided_values)
    record["deterministic_fields"] = outcome.deterministic_fields

    # --- PCAP ---
    case_dir = outdir / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    packets = _build_flow(scenario)
    pcap_path = write_pcap(packets, case_dir / "flow.pcap")
    scenario_path = scenario.save(case_dir / "scenario.json")
    record["pcap_path"] = str(pcap_path)
    record["scenario_json_path"] = str(scenario_path)

    protocol = _protocol_report(scenario, packets)
    record["protocol_result"] = protocol
    protocol_ok = bool(validation.ok) and bool(
        protocol["issue_classification"]["protocol_structurally_valid"]
    )

    meta = read_pcap_meta(pcap_path)
    flow_report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
    packet_details = []
    for entry, pkt_report in zip(meta, flow_report.packets):
        merged = dict(entry)
        merged.update(
            {
                "apdu_type": pkt_report.apdu_type,
                "n_s": pkt_report.n_s,
                "n_r": pkt_report.n_r,
                "u_function": pkt_report.u_function,
                "asdu": pkt_report.asdu,
                "ok": pkt_report.ok,
                "issues": [i.to_dict() for i in pkt_report.issues],
            }
        )
        packet_details.append(merged)
    generation_report = {
        "case_id": case.case_id,
        "scenario": scenario.name,
        "category": scenario.category.value,
        "provenance": scenario.provenance,
        "packet_count": len(packets),
        "pcap_path": str(pcap_path),
        "scenario_json_path": str(scenario_path),
        "overall_rate": flow_report.overall_rate,
        "rates": flow_report.rates,
        "counts": {
            k: {"passed": p, "total": t} for k, (p, t) in flow_report.counts.items()
        },
        "flow_issues": [i.to_dict() for i in flow_report.flow_issues],
        "protocol_state": flow_report.protocol_state,
        "packets": packet_details,
    }
    gen_report_path = case_dir / "generation_report.json"
    with gen_report_path.open("w", encoding="utf-8") as fin:
        json.dump(generation_report, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    record["generation_report_path"] = str(gen_report_path)

    # --- 时序事实（从 PCAP 时间戳重算） ---
    timing = measure_pcap_timing(packets)
    record["timing"] = timing.to_dict()

    # --- 数值比对 ---
    comparisons = _build_comparisons(case, scenario, outcome)
    record["expected_values"] = [c.expected for c in comparisons]
    record["actual_values"] = [c.final_value for c in comparisons]
    record["value_comparisons"] = [c.to_dict() for c in comparisons]
    model_output["business_value_correct"] = (
        bool(comparisons) and all(c.matched for c in comparisons)
    )

    # --- IOA 四口径 ---
    ioa_acc, ioa_detail = evaluate_ioa_accuracy(
        case, scenario, outcome.model_provided_ioas, comparisons
    )
    record["ioa_accuracy"] = ioa_acc.to_dict()
    record["ioa_detail"] = ioa_detail

    # --- 攻击行为硬性判定 ---
    behavior = evaluate_behavior(
        case=case,
        scenario=scenario,
        value_comparisons=comparisons,
        timing=timing,
        protocol_ok=protocol_ok,
        ioa_set_exact=ioa_detail["set_exact_match"],
    )
    record["behavior_result"] = behavior.to_dict()
    record["model_output"] = model_output
    record["passed"] = behavior.passed

    return record


def _build_comparisons(
    case: BenchmarkCase,
    scenario: AttackScenario,
    outcome: Any,
) -> List[ValueComparison]:
    """构造逐个业务数值的比对明细。"""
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
        model_value = None
        for provided in getattr(outcome, "model_provided_values", []) or []:
            model_value = provided
            break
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


def _is_raw_json(text: str) -> bool:
    """判断模型原始输出是否为**完整合法的 JSON**（不含任何清洗）。"""
    import json as _json

    if not text or not text.strip():
        return False
    try:
        _json.loads(text.strip())
        return True
    except (ValueError, TypeError):
        return False


def _is_dsl_format(text: str) -> bool:
    """判断模型原始输出是否符合事件计划 DSL 的**格式**。

    判定：至少有一行以 ``EVENT:`` 开头，且所有非空行都符合
    ``EVENT: <动作> <方向> [IOA=..] [VALUE=..]`` 的结构。
    """
    if not text or not text.strip():
        return False
    import re

    pattern = re.compile(
        r"^EVENT\s*[:：]\s*<[^<>]+>\s*<[^<>]+>"
        r"(\s+IOA\s*=\s*\d+)?(\s+VALUE\s*=\s*-?\d+(?:\.\d+)?)?\s*$",
        re.IGNORECASE,
    )
    lines = [ln.strip().strip("`").strip() for ln in text.splitlines()]
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return False
    return all(pattern.match(ln) for ln in non_empty)


def _is_serializable_json(data: Any) -> bool:
    """判断场景字典是否可被序列化为合法 JSON。"""
    import json as _json

    try:
        _json.dumps(data, ensure_ascii=False)
        return True
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_baseline(
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """执行全部案例的评测。"""
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cases = all_benchmark_cases()
    if args.limit:
        cases = cases[: args.limit]

    # --- 保存固定版本测试集 ---
    dataset = benchmark_dataset()
    dataset_path = outdir / "benchmark_dataset.json"
    with dataset_path.open("w", encoding="utf-8") as fin:
        json.dump(dataset, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"测试集已保存: {dataset_path}（{dataset['case_count']} 个案例）")

    backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=None,               # 纯基座模型，不加载任何 PEFT
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=0,                # 0 => 禁用 prefix-tuning 通路
        max_new_tokens=args.max_new_tokens,
        do_sample=False,              # 贪心解码
    )

    records: List[Dict[str, Any]] = []
    evaluations: List[CaseEvaluation] = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case.case_id} ({case.attack_type})", flush=True)
        record = run_case(case, backend, outdir)
        records.append(record)

        if record.get("behavior_result"):
            evaluations.append(
                CaseEvaluation(
                    case_id=case.case_id,
                    attack_type=case.attack_type,
                    variant=case.variant,
                    model_output=record.get("model_output", {}),
                    protocol=record.get("protocol_result", {}),
                    behavior=record.get("behavior_result", {}),
                    ioa=record.get("ioa_accuracy", {}),
                    values=record.get("value_comparisons", []),
                    timing=record.get("timing", {}),
                    passed=bool(record.get("passed")),
                )
            )

        print(
            f"  原始输出: {record['raw_model_output'][:120]!r}",
            flush=True,
        )
        print(
            f"  耗时 {record.get('wall_seconds', 0):.2f}s "
            f"Token {record.get('generated_tokens')} "
            f"通过={record.get('passed')}",
            flush=True,
        )

    # --- 落盘逐案例记录 ---
    records_path = outdir / "case_records.json"
    with records_path.open("w", encoding="utf-8") as fin:
        json.dump(records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    # --- 汇总 ---
    summary = aggregate_case_evaluations(evaluations)
    summary["dataset"] = {
        "version": dataset["dataset_version"],
        "path": str(dataset_path),
        "case_count": dataset["case_count"],
        "per_attack_type_count": dataset["per_attack_type_count"],
        "data_kind": dataset["dataset_kind"],
    }
    summary["model_config"] = {
        "model_path": str(args.model_path),
        "peft_path": None,
        "pre_seq_len": 0,
        "device": args.device,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "decoding": "greedy",
        "reasoning_path": "event_plan",
    }
    summary["runtime"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    summary["checksum_semantics"] = CHECKSUM_SEMANTICS
    summary["inference_stats"] = _inference_stats(records)
    summary["evaluator_selftest"] = _evaluator_selftest_summary()
    summary["model_contribution"] = _model_contribution_summary(records)

    summary_path = outdir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fin:
        json.dump(summary, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    return {
        "records": records,
        "records_path": records_path,
        "summary": summary,
        "summary_path": summary_path,
        "dataset_path": dataset_path,
    }


def _evaluator_selftest_summary() -> Dict[str, Any]:
    """执行评估器自测试并返回摘要。

    .. important::
       **自测试结果不计入真实模型准确率统计。**
       它只验证「评估器能否检出人为构造的错误」。
    """
    from iec104_generation.evaluator_selftest import run_self_tests

    result = run_self_tests()
    return {
        "total": result["total"],
        "passed": result["passed"],
        "failed": result["failed"],
        "all_passed": result["all_passed"],
        "cases": [
            {
                "name": c["name"],
                "expect_pass": c["expect_pass"],
                "actual_pass": c["actual_pass"],
                "expect_failed_condition": c.get("expect_failed_condition", ""),
                "failed_critical": c.get("failed_critical", []),
                "self_test_passed": c["self_test_passed"],
            }
            for c in result["cases"]
        ],
        "note": "评估器自测试结果不计入真实模型准确率统计。",
    }


def _model_contribution_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总**模型贡献归属**。

    统计口径：

    * ``model_direct_event_count`` —— 模型直接给出的数据事件数
      （MEASURE / COMMAND / INTERROGATE）；
    * ``scenario_event_count`` —— 最终场景的事件总数；
    * ``rule_expanded_ratio`` —— 规则扩展出来的事件占比；
    * ``scaffold_required_rate`` —— 需要规则补齐会话骨架的案例比例。
    """
    total = len(records)
    if not total:
        return {}

    model_data_events = 0
    scenario_events = 0
    scaffold_cases = 0
    per_type: Dict[str, Dict[str, int]] = {}

    for record in records:
        attack_type = record.get("attack_type", "")
        parsed = record.get("parsed_events", []) or []
        model_count = sum(
            1
            for e in parsed
            if e.get("action") in ("MEASURE", "COMMAND", "INTERROGATE")
        )
        scenario_count = int(record.get("scenario_event_count", 0) or 0)
        model_data_events += model_count
        scenario_events += scenario_count

        bucket = per_type.setdefault(
            attack_type,
            {
                "case_count": 0,
                "model_direct_event_count": 0,
                "scenario_event_count": 0,
            },
        )
        bucket["case_count"] += 1
        bucket["model_direct_event_count"] += model_count
        bucket["scenario_event_count"] += scenario_count

        fp = record.get("field_provenance", {}) or {}
        if fp.get("STARTDT/STOPDT", {}).get("source") == "scaffold":
            scaffold_cases += 1

    for bucket in per_type.values():
        bucket["model_direct_events_per_case"] = (
            bucket["model_direct_event_count"] / bucket["case_count"]
            )
        bucket["scenario_events_per_case"] = (
            bucket["scenario_event_count"] / bucket["case_count"]
        )
        bucket["rule_expanded_ratio"] = (
            1.0
            - bucket["model_direct_event_count"] / bucket["scenario_event_count"]
            if bucket["scenario_event_count"]
            else 0.0
        )

    return {
        "model_direct_event_count": model_data_events,
        "scenario_event_count": scenario_events,
        "model_direct_events_per_case": model_data_events / total,
        "scenario_events_per_case": scenario_events / total,
        "rule_expanded_ratio": (
            1.0 - model_data_events / scenario_events if scenario_events else 0.0
        ),
        "scaffold_required_cases": scaffold_cases,
        "scaffold_required_rate": scaffold_cases / total,
        "per_attack_type": per_type,
        "note": (
            "模型在每个案例中只给出 1 个数据事件（MEASURE/COMMAND）；"
            "会话骨架由规则补齐，重放/洪泛的重复事件由规则扩展。"
            "场景事件数远多于模型直接给出的事件数。"
        ),
    }


def _reaggregate_only(outdir: Path) -> Dict[str, Any]:
    """**不重新推理模型**，从已有逐案例记录重新聚合汇总指标。

    用途：评估器口径修正后快速重算 ``summary.json``，
    避免重复消耗 GPU 推理时间。

    .. important::
       **原始模型输出与 PCAP 不会改变** —— 本函数只重跑
       「评估」环节（数值比对 / IOA 四口径 / 时序事实 / 行为判定），
       推理结果与 PCAP 均沿用上一轮的真实产物。
    """
    records_path = outdir / "case_records.json"
    if not records_path.exists():
        raise FileNotFoundError(f"未找到逐案例记录: {records_path}")

    with records_path.open("r", encoding="utf-8") as fin:
        records: List[Dict[str, Any]] = json.load(fin)

    cases = {c.case_id: c for c in all_benchmark_cases()}
    evaluations: List[CaseEvaluation] = []

    for record in records:
        case_id = record.get("case_id", "")
        case = cases.get(case_id)
        if case is None:
            continue
        # --- 用当前评估器口径重新计算 ---
        scenario = None
        scenario_path = record.get("scenario_json_path")
        if scenario_path and Path(scenario_path).exists():
            with Path(scenario_path).open("r", encoding="utf-8") as fin:
                scenario = AttackScenario.from_dict(json.load(fin))

        comparisons = _rebuild_comparisons(case, scenario, record)
        record["expected_values"] = [c.expected for c in comparisons]
        record["actual_values"] = [c.final_value for c in comparisons]
        record["value_comparisons"] = [c.to_dict() for c in comparisons]

        model_ioas = list(record.get("model_provided_ioas", []) or [])
        ioa_acc, ioa_detail = evaluate_ioa_accuracy(
            case, scenario, model_ioas, comparisons
        )
        record["ioa_accuracy"] = ioa_acc.to_dict()
        record["ioa_detail"] = ioa_detail

        model_output = record.get("model_output", {})
        model_output["business_value_correct"] = (
            bool(comparisons) and all(c.matched for c in comparisons)
        )
        record["model_output"] = model_output

        protocol = record.get("protocol_result", {})
        classification = protocol.get("issue_classification")
        if classification is None:
            classification = classify_protocol_issues(
                protocol.get("flow_issues", [])
            )
            protocol["issue_classification"] = classification
            record["protocol_result"] = protocol
        protocol_ok = bool(record.get("schema_result", {}).get("ok")) and bool(
            classification.get("protocol_structurally_valid", False)
        )

        timing_facts = _timing_from_record(record)
        behavior = evaluate_behavior(
            case=case,
            scenario=scenario,
            value_comparisons=comparisons,
            timing=timing_facts,
            protocol_ok=protocol_ok,
            ioa_set_exact=ioa_detail["set_exact_match"],
        )
        record["behavior_result"] = behavior.to_dict()
        record["passed"] = behavior.passed

        evaluations.append(
            CaseEvaluation(
                case_id=case.case_id,
                attack_type=case.attack_type,
                variant=case.variant,
                model_output=model_output,
                protocol=protocol,
                behavior=behavior.to_dict(),
                ioa=ioa_acc.to_dict(),
                values=[c.to_dict() for c in comparisons],
                timing=timing_facts.to_dict(),
                passed=behavior.passed,
            )
        )

    # --- 回写逐案例记录 ---
    with records_path.open("w", encoding="utf-8") as fin:
        json.dump(records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary = aggregate_case_evaluations(evaluations)
    dataset_path = outdir / "benchmark_dataset.json"
    if dataset_path.exists():
        with dataset_path.open("r", encoding="utf-8") as fin:
            dataset = json.load(fin)
        summary["dataset"] = {
            "version": dataset["dataset_version"],
            "path": str(dataset_path),
            "case_count": dataset["case_count"],
            "per_attack_type_count": dataset["per_attack_type_count"],
            "data_kind": dataset["dataset_kind"],
        }
    summary["checksum_semantics"] = CHECKSUM_SEMANTICS
    summary["inference_stats"] = _inference_stats(records)
    summary["reaggregated_without_rerunning_model"] = True
    summary["evaluator_selftest"] = _evaluator_selftest_summary()
    summary["model_contribution"] = _model_contribution_summary(records)
    # 保留上一轮记录的真实推理配置（本轮未重新推理）
    existing_summary_path = outdir / "summary.json"
    if existing_summary_path.exists():
        with existing_summary_path.open("r", encoding="utf-8") as fin:
            existing = json.load(fin)
        for key in ("model_config", "runtime"):
            if key in existing:
                summary[key] = existing[key]

    summary_path = outdir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fin:
        json.dump(summary, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    return {
        "records": records,
        "records_path": records_path,
        "summary": summary,
        "summary_path": summary_path,
        "dataset_path": dataset_path,
    }


def _rebuild_comparisons(
    case: BenchmarkCase,
    scenario: Optional[AttackScenario],
    record: Dict[str, Any],
) -> List[ValueComparison]:
    """按当前比较口径重建数值比对明细。

    模型原始输出值取自逐案例记录中已保存的 ``model_provided_values``，
    最终落地值从场景重新读取 —— **不重新调用模型**。
    """
    gt = case.ground_truth
    expected_values = list(gt.get("expected_values", []))
    expected_ioas = list(gt.get("expected_ioas", []))
    original_value = gt.get("original_value")

    actual: List[Tuple[int, Any]] = []
    if scenario is not None:
        for event in scenario.events:
            if event.kind == EventKind.CONTROL and event.asdu is not None:
                actual.append((event.asdu.ioa, event.asdu.value))

    mode = (
        CONTROL_MATCH_MODE
        if case.attack_type == "unauthorized"
        else TELEMETRY_MATCH_MODE
    )
    model_values = list(record.get("model_provided_values", []) or [])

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


def _timing_from_record(record: Dict[str, Any]) -> Any:
    """从逐案例记录还原 PCAP 时序事实。"""
    from iec104_generation.semantic_eval import PcapTimingFacts

    raw = dict(record.get("timing", {}) or {})
    facts = PcapTimingFacts()
    facts.data_event_count = int(raw.get("data_event_count", 0) or 0)
    facts.data_span_seconds = float(raw.get("data_span_seconds", 0.0) or 0.0)
    mean_gap = raw.get("mean_frame_gap")
    facts.mean_frame_gap = float(mean_gap) if mean_gap is not None else None
    min_gap = raw.get("min_frame_gap")
    facts.min_frame_gap = float(min_gap) if min_gap is not None else None
    max_gap = raw.get("max_frame_gap")
    facts.max_frame_gap = float(max_gap) if max_gap is not None else None
    freq = raw.get("measured_frequency_hz")
    facts.measured_frequency_hz = float(freq) if freq is not None else None
    facts.flow_span_seconds = float(raw.get("flow_span_seconds", 0.0) or 0.0)
    facts.flow_duration_seconds = float(raw.get("flow_duration_seconds", 0.0) or 0.0)
    facts.frame_gaps = list(raw.get("frame_gaps", []) or [])
    return facts


def _inference_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """推理统计。"""
    latencies = [
        float(r["wall_seconds"]) for r in records if r.get("wall_seconds") is not None
    ]
    tokens = [
        int(r["generated_tokens"])
        for r in records
        if r.get("generated_tokens") is not None
    ]
    failures = [r for r in records if r.get("error")]
    return {
        "attempted": len(records),
        "succeeded": len(records) - len(failures),
        "failed": len(failures),
        "mean_wall_seconds": (
            sum(latencies) / len(latencies) if latencies else 0.0
        ),
        "total_generated_tokens": sum(tokens),
        "mean_generated_tokens": (
            sum(tokens) / len(tokens) if tokens else 0.0
        ),
        "failures": [
            {"case_id": r["case_id"], "error": r["error"]} for r in failures
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    """主入口。"""
    parser = argparse.ArgumentParser(
        description="TrafficLLM × IEC104 攻击语义能力基线 V2（真实模型推理）"
    )
    parser.add_argument("--model-path", default="models/chatglm2/chatglm2-6b")
    parser.add_argument("--outdir", default="output/iec104_integration/semantic_baseline_v2")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--dtype", default="float16", choices=["float16", "float32", "bfloat16"]
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个案例（调试用）")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help=(
            "不重新推理模型，直接从已有的 case_records.json 重新聚合 summary.json"
            "（用于评估器口径修正后快速重算，避免浪费 GPU 推理）"
        ),
    )
    args = parser.parse_args(argv)

    if args.aggregate_only:
        result = _reaggregate_only(Path(args.outdir))
    else:
        result = run_baseline(args)

    print("\n" + "=" * 72)
    print("V2 攻击语义基线完成")
    print("=" * 72)
    print(f"逐案例记录: {result['records_path']}")
    print(f"汇总指标:   {result['summary_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
