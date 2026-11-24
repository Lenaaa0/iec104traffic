"""TrafficLLM × IEC104 集成的**端到端**运行器（真实模型推理）。

本脚本做三件事：

1. **真实模型推理** —— 用 ChatGLM2 基座模型（无 PEFT，``pre_seq_len=None``）
   对 5 个标准攻击场景逐个生成事件计划（Event-Plan DSL），
   把**原始输出、推理耗时、生成 Token 数、解析失败原因**完整落盘。
2. **确定性翻译 + 双向 Flow + PCAP** —— 用模型输出的语义计划经确定性层
   翻译成完整 IEC104 场景，编码成完整双向 TCP/IEC104 Flow 并写出 PCAP。
3. **三层质量评估** —— 分别报告：
   * 层次 A：模型输出质量（结构化成功率 / 目标 IOA / 业务数值）
   * 层次 B：协议生成质量（复用既有 FlowValidator）
   * 层次 C：攻击行为质量（IOA / 数值 / 时长 / 频率 / 攻击行为）

.. important::
   **模型贡献与规则贡献严格分离。**

   模型直接给出的字段（IOA / VALUE）会逐字保留并单独评估；
   TypeID / COT / CA / 序号 / 时序 / 会话骨架由确定性层补全，
   补全量记录在 ``deterministic_fields`` 中，评估报告会把两者分开呈现。

用法::

    python run_iec104_integration.py \
        --model-path models/chatglm2/chatglm2-6b \
        --outdir output/iec104_integration
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from iec104_generation.evaluator import Evaluator
from iec104_generation.event_plan import EventPlanTranslator
from iec104_generation.event_validator import validate_scenario_dict
from iec104_generation.flow_validator import FlowValidator
from iec104_generation.llm_adapter import TrafficLLMAdapter
from iec104_generation.pcap_writer import read_pcap_meta, write_pcap
from iec104_generation.quality_eval import (
    QualityEvaluation,
    QualityReport,
    evaluate_attack_behavior,
    evaluate_model_output,
)
from iec104_generation.scenarios import (
    ScenarioBuilder,
    standard_expectations,
    standard_specs,
)
from iec104_generation.schema import AttackScenario
from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    default_peft_paths,
    inventory_weights,
)


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _interval_for(spec) -> float:
    """按攻击策略给出事件间隔（秒）。"""
    if spec.attack_type.value == "flood":
        points = len(spec.telemetry) or 1
        return spec.flood_interval / points
    return 0.01


def _repetitions_for(spec) -> int:
    """按攻击策略给出数据事件重复轮数。"""
    if spec.attack_type.value == "replay":
        return max(1, spec.replay_repetitions)
    if spec.attack_type.value == "flood":
        return max(1, spec.flood_repetitions)
    return 1


def _originator_for(spec) -> int:
    """按攻击策略给出发起者地址 (OA)。

    模型不表达 OA —— 它是**授权关系**的载体，由攻击策略给定。
    """
    if spec.attack_type.value == "unauthorized":
        return spec.unauthorized_originator
    return 0


def _build_flow(scenario: AttackScenario) -> List[object]:
    """构造完整双向 TCP/IEC104 Flow。"""
    builder = TcpFlowBuilder(
        client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
        server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        client_isn=1000,
        server_isn=5000,
        base_timestamp=1_700_000_000.0,
    )
    return builder.build_scenario_flow(scenario)


def _protocol_report(scenario: AttackScenario) -> Dict[str, Any]:
    """协议层评估（层次 B）。"""
    packets = _build_flow(scenario)
    report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
    return {
        "overall_rate": report.overall_rate,
        "rates": report.rates,
        "counts": {
            k: {"passed": p, "total": t} for k, (p, t) in report.counts.items()
        },
        "flow_issues": [i.to_dict() for i in report.flow_issues],
        "packet_count": len(packets),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_real_inference(args: argparse.Namespace) -> Dict[str, Any]:
    """执行真实模型推理 + 确定性翻译 + PCAP 生成 + 三层评估。"""
    specs = standard_specs()
    expectations = standard_expectations()
    builder = ScenarioBuilder(provenance="rule")
    baseline = builder.build_normal(specs["normal"])

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=args.peft_path,
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=args.pre_seq_len,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
    )

    records: List[Dict[str, Any]] = []
    reports: List[QualityReport] = []
    evaluations = []
    evaluator = Evaluator()

    for attack_type, spec in specs.items():
        print(f"\n[{attack_type}] {spec.description}", flush=True)

        translator = EventPlanTranslator(
            ca=spec.ca,
            interval=_interval_for(spec),
            repeat_data_events=_repetitions_for(spec),
            target_duration=spec.duration_seconds,
        )
        adapter = TrafficLLMAdapter(backend=backend, translator=translator)

        wall_start = time.perf_counter()
        outcome = adapter.generate_event_plan(
            spec.description,
            name=spec.name,
            source_device=spec.source_device,
            target_device=spec.target_device,
            source_ip=spec.source_ip,
            target_ip=spec.target_ip,
            source_port=spec.source_port,
            target_port=spec.target_port,
            description=spec.description,
            parameters=spec.model_parameters or None,
            originator=_originator_for(spec),
        )
        wall_seconds = time.perf_counter() - wall_start

        raw_record = getattr(backend, "last_record", None)
        print(
            f"  原始输出: {outcome.raw_output[:200]!r}",
            flush=True,
        )
        print(
            f"  耗时 {wall_seconds:.2f}s  生成Token {outcome.generated_tokens}  "
            f"错误: {outcome.error or '无'}",
            flush=True,
        )

        record: Dict[str, Any] = {
            "attack_type": attack_type,
            "description": spec.description,
            "model_parameters": spec.model_parameters,
            "mode": outcome.mode,
            "provenance": outcome.provenance,
            "ok": outcome.ok,
            "error": outcome.error,
            "wall_seconds": wall_seconds,
            "latency_seconds": outcome.latency_seconds,
            "generated_tokens": outcome.generated_tokens,
            "prompt_tokens": outcome.prompt_tokens,
            "raw_output": outcome.raw_output,
            "plan_parse": outcome.plan_parse.to_dict() if outcome.plan_parse else None,
            "model_provided_ioas": outcome.model_provided_ioas,
            "model_provided_values": outcome.model_provided_values,
            "deterministic_fields": outcome.deterministic_fields,
            "validation": outcome.validation.to_dict() if outcome.validation else None,
            "model_config": {
                "model_path": str(args.model_path),
                "peft_path": str(args.peft_path) if args.peft_path else None,
                "pre_seq_len": args.pre_seq_len,
                "device": args.device,
                "dtype": args.dtype,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.do_sample,
            },
        }

        if outcome.scenario is None:
            print("  !! 模型未产出可用场景", flush=True)
            records.append(record)
            reports.append(
                QualityReport(
                    name=spec.name,
                    mode=outcome.mode,
                    provenance=outcome.provenance,
                    model_output=evaluate_model_output(
                        outcome, spec, expectations[attack_type]
                    ),
                    error=outcome.error,
                )
            )
            continue

        scenario = outcome.scenario
        record["scenario_event_count"] = len(scenario.events)

        # --- 校验 ---
        validation = validate_scenario_dict(scenario.to_dict())
        record["semantic_validation_ok"] = validation.ok
        record["semantic_validation_errors"] = [str(e) for e in validation.errors]

        # --- PCAP ---
        case_dir = outdir / f"model_{attack_type}"
        case_dir.mkdir(parents=True, exist_ok=True)
        packets = _build_flow(scenario)
        pcap_path = write_pcap(packets, case_dir / "flow.pcap")
        scenario_path = scenario.save(case_dir / "scenario.json")
        record["pcap_path"] = str(pcap_path)
        record["scenario_json_path"] = str(scenario_path)

        # --- 逐包解析结果（供 TShark 第三方离线交叉验证使用）---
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

        # --- 三层评估 ---
        model_quality = evaluate_model_output(
            outcome, spec, expectations[attack_type]
        )
        protocol = _protocol_report(scenario)
        behavior = evaluate_attack_behavior(
            scenario, spec, expectations[attack_type], baseline
        )

        record["layer_a"] = model_quality.to_dict()
        record["layer_b"] = protocol
        record["layer_c"] = behavior.to_dict()

        print(
            f"  LayerA 结构化={model_quality.json_valid} "
            f"IOA={model_quality.target_ioa_correct} "
            f"数值={model_quality.business_value_correct}  "
            f"LayerB 协议={protocol['overall_rate']:.4%}  "
            f"LayerC 行为={behavior.score:.2%}",
            flush=True,
        )

        records.append(record)
        reports.append(
            QualityReport(
                name=scenario.name,
                mode=outcome.mode,
                provenance=outcome.provenance,
                model_output=model_quality,
                protocol=protocol,
                attack_behavior=behavior,
                error="" if validation.ok else "Schema/语义校验未通过",
            )
        )

        evaluation = evaluator.evaluate_scenario(
            scenario,
            packets=packets,
            pcap_path=pcap_path,
            scenario_path=scenario_path,
        )
        evaluations.append(evaluation)

    # --- 落盘 ---
    records_path = outdir / "model_inference_records.json"
    with records_path.open("w", encoding="utf-8") as fin:
        json.dump(records, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    quality = QualityEvaluation(reports=reports)
    quality_path = quality.save(outdir / "model_quality_report.json")

    if evaluations:
        batch = evaluator.evaluate_batch(evaluations, pcap_root=outdir)
        batch_path = batch.save(outdir / "model_protocol_report.json")
    else:
        batch_path = None

    return {
        "records": records,
        "records_path": records_path,
        "quality_path": quality_path,
        "protocol_path": batch_path,
    }


def run_weight_inventory(args: argparse.Namespace) -> Dict[str, Any]:
    """清点权重现状。"""
    inventory = inventory_weights(args.model_path, args.peft_root)
    return inventory.to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    """主入口。"""
    parser = argparse.ArgumentParser(
        description="TrafficLLM × IEC104 集成端到端运行器（真实模型推理）"
    )
    parser.add_argument("--model-path", required=True, help="ChatGLM2 基座模型目录")
    parser.add_argument("--peft-path", default=None, help="prefix-tuning checkpoint")
    parser.add_argument("--peft-root", default="models/chatglm2/peft", help="PEFT 根目录")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--pre-seq-len", type=int, default=0,
                        help="prefix 长度；0 表示禁用 prefix-tuning（纯基座模型）")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--outdir", default="output/iec104_integration")
    parser.add_argument("--inventory-only", action="store_true",
                        help="只做权重清点，不做推理")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # --- 权重清点 ---
    inventory = run_weight_inventory(args)
    inventory["peft_paths"] = default_peft_paths(args.peft_root)
    inventory["runtime"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    inventory_path = outdir / "weight_inventory.json"
    with inventory_path.open("w", encoding="utf-8") as fin:
        json.dump(inventory, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    print(f"权重清点: {inventory_path}")
    print(f"  基座分片数: {inventory['base_shard_count']}")
    print(f"  基座含 prefix_encoder: {inventory['base_has_prefix_encoder']}")
    print(f"  PEFT checkpoint 数: {len(inventory['peft_checkpoints'])}")
    print(f"  存在 IEC104 专用 checkpoint: {inventory['has_iec104_checkpoint']}")

    if args.inventory_only:
        return 0

    result = run_real_inference(args)
    print("\n" + "=" * 72)
    print("真实模型推理完成")
    print("=" * 72)
    print(f"推理记录: {result['records_path']}")
    print(f"质量报告: {result['quality_path']}")
    if result["protocol_path"]:
        print(f"协议报告: {result['protocol_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
