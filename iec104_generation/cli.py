"""IEC104 流量生成与评估 CLI。

用法示例::

    # 从 fixture 生成一条完整双向流（PCAP + JSON + 解析结果 + 统计报告）
    python -m iec104_generation.cli generate \\
        --scenario iec104_generation/fixtures/iec104_normal_session.json \\
        --outdir output/normal_session

    # 评估一个已有的 PCAP
    python -m iec104_generation.cli evaluate --pcap output/normal_session/flow.pcap

    # 批量生成 + 评估
    python -m iec104_generation.cli batch \\
        --scenarios "iec104_generation/fixtures/*.json" --outdir output/batch

    # 用 LLM（TrafficLLM）生成结构化事件（需要已微调的 IEC104 checkpoint）
    python -m iec104_generation.cli llm-generate \\
        --description "SCADA 主机向 RTU 发送大量伪造遥测" \\
        --model-path models/chatglm2/chatglm2-6b \\
        --peft-path models/chatglm2/peft/iec104-generation/checkpoint-10000

.. note::
   本 CLI 生成的是**离线构造的合成通信记录**，用于协议语义评估与检测器
   测试，**不等同于**真实操作系统 TCP Socket 会话。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .evaluator import Evaluator, ScenarioEvaluation
from .event_validator import validate_scenario
from .flow_validator import FlowValidator
from .pcap_writer import read_pcap_meta, write_pcap
from .schema import AttackScenario
from .tcp_flow_builder import TcpEndpoint, TcpFlowBuilder


def _default_outdir(scenario_path: Path) -> Path:
    """根据场景文件名推导默认输出目录。"""
    return Path("output") / scenario_path.stem


def _build_non_strict_flow(scenario: AttackScenario, builder: TcpFlowBuilder):
    """以非严格模式构造流（允许越界数值，用于协议异常型攻击样本）。

    与严格模式的区别仅在于「允许把越界的数值型业务值按协议位宽截断编码」。
    **不会**修复任何字段；越界值会原样进入 PCAP 并被校验器判为不合规。
    """
    from .event_generator import ScenarioEncoder

    encoder = ScenarioEncoder(scenario, allow_out_of_range=True)
    builder.handshake()
    for event, apdu_bytes, direction in encoder.iter_encoded_events():
        builder.send_data(direction, apdu_bytes, delay=event.offset_seconds)
        builder.send_ack(direction)
    builder.teardown()
    return builder.packets


def _generate_flow(
    scenario: AttackScenario,
    outdir: Path,
    base_timestamp: float = 1_700_000_000.0,
    client_isn: int = 1000,
    server_isn: int = 5000,
    non_strict: bool = False,
) -> Tuple[Path, Path, dict]:
    """生成一条流的 PCAP、场景 JSON 与统计，返回路径与统计。

    Args:
        non_strict: ``True`` 时允许越界的数值型业务值（截断编码），
            用于生成**协议异常型攻击**样本。非法字段不会被修复，
            只会原样出现在 PCAP 中并被校验器标记为不合规。
    """
    outdir.mkdir(parents=True, exist_ok=True)

    builder = TcpFlowBuilder(
        client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
        server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
        client_isn=client_isn,
        server_isn=server_isn,
        base_timestamp=base_timestamp,
    )
    if non_strict:
        # 非严格模式：直接构造包，跳过会抛异常的正常编码路径
        packets = _build_non_strict_flow(scenario, builder)
    else:
        packets = builder.build_scenario_flow(scenario)

    pcap_path = outdir / "flow.pcap"
    write_pcap(packets, pcap_path)

    json_path = outdir / "scenario.json"
    scenario.save(json_path)

    # 每个数据包的解析结果
    meta = read_pcap_meta(pcap_path)
    report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
    packet_details = []
    for entry, pkt_report in zip(meta, report.packets):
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

    stats = {
        "scenario": scenario.name,
        "category": scenario.category.value,
        "provenance": scenario.provenance,
        "packet_count": len(packets),
        "pcap_path": str(pcap_path),
        "scenario_json_path": str(json_path),
        "overall_rate": report.overall_rate,
        "rates": report.rates,
        "counts": {k: {"passed": p, "total": t} for k, (p, t) in report.counts.items()},
        "flow_issues": [i.to_dict() for i in report.flow_issues],
        "protocol_state": report.protocol_state,
        "packets": packet_details,
        "disclaimer": (
            "该 PCAP 为离线构造的合成通信记录，用于协议语义评估与检测器测试；"
            "它不包含真实网络中的重传、拥塞控制、窗口自适应等行为，"
            "不等同于真实操作系统 TCP Socket 会话。"
        ),
    }

    stats_path = outdir / "generation_report.json"
    with stats_path.open("w", encoding="utf-8") as fin:
        json.dump(stats, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    return pcap_path, json_path, stats


def _print_summary(stats: dict) -> None:
    """打印生成摘要。"""
    print("=" * 72)
    print(f"场景: {stats['scenario']}")
    print(f"分类: {stats['category']}   数据来源: {stats['provenance']}")
    print(f"数据包数: {stats['packet_count']}")
    print(f"PCAP: {stats['pcap_path']}")
    print(f"场景 JSON: {stats['scenario_json_path']}")
    print("-" * 72)
    print(f"{'维度':<22}{'合规率':>10}   {'通过/总数'}")
    for dim, rate in stats["rates"].items():
        c = stats["counts"][dim]
        print(f"{dim:<22}{rate:>9.4%}   {c['passed']}/{c['total']}")
    print("-" * 72)
    print(f"总体合规率: {stats['overall_rate']:.4%}")
    if stats["flow_issues"]:
        print("流级问题:")
        for issue in stats["flow_issues"]:
            print(f"  - [{issue['dimension']}] {issue['message']}")
    print("=" * 72)


def cmd_generate(args: argparse.Namespace) -> int:
    """从场景 JSON 生成一条双向 IEC104 流。"""
    scenario = AttackScenario.load(Path(args.scenario))
    result = validate_scenario(scenario)
    if not result.ok and not args.non_strict:
        print("场景校验未通过，拒绝生成：", file=sys.stderr)
        print("（如需生成协议异常型攻击样本，请加 --non-strict）", file=sys.stderr)
        for issue in result.errors:
            print(f"  - {issue}", file=sys.stderr)
        return 1
    if not result.ok:
        print("场景存在非法字段，将以非严格模式生成（异常不会被修复）：", file=sys.stderr)
        for issue in result.errors:
            print(f"  - {issue}", file=sys.stderr)

    outdir = Path(args.outdir) if args.outdir else _default_outdir(Path(args.scenario))
    _, _, stats = _generate_flow(scenario, outdir, non_strict=args.non_strict)
    _print_summary(stats)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """批量生成并评估多个场景。"""
    scenario_paths: List[Path] = []
    for pattern in args.scenarios:
        scenario_paths.extend(sorted(Path().glob(pattern)))
    if not scenario_paths:
        print(f"没有匹配到任何场景文件: {args.scenarios}", file=sys.stderr)
        return 1

    outdir = Path(args.outdir)
    evaluator = Evaluator()
    evaluations: List[ScenarioEvaluation] = []

    for path in scenario_paths:
        scenario = AttackScenario.load(path)
        result = validate_scenario(scenario)
        if not result.ok and not args.non_strict:
            print(f"[跳过] {path.name}: 场景校验未通过", file=sys.stderr)
            for issue in result.errors:
                print(f"    - {issue}", file=sys.stderr)
            print(
                "    （如需把协议异常型攻击纳入批量评估，请加 --non-strict）",
                file=sys.stderr,
            )
            continue

        case_dir = outdir / path.stem
        pcap_path, json_path, stats = _generate_flow(
            scenario, case_dir, non_strict=args.non_strict
        )
        evaluation = evaluator.evaluate_scenario(
            scenario, packets=None, pcap_path=pcap_path, scenario_path=json_path
        )
        evaluations.append(evaluation)
        print(f"[完成] {path.name}: 总体合规率 {evaluation.flow.overall_rate:.4%}")

    batch = evaluator.evaluate_batch(evaluations, pcap_root=outdir)
    report_path = batch.save(outdir / "evaluation_report.json")

    summary = batch.summary()
    print("=" * 72)
    print("批量评估汇总")
    print("=" * 72)
    for key, label in (
        ("protocol_valid", "协议合法型攻击"),
        ("protocol_invalid", "协议异常型攻击"),
        ("all", "全部"),
    ):
        block = summary[key]
        if block["scenario_count"] == 0:
            continue
        print(
            f"{label} (场景数 {block['scenario_count']}): "
            f"总体合规率 {block['overall_rate']:.4%}"
        )
        for dim, rate in block["rates"].items():
            c = block["counts"][dim]
            print(f"    {dim:<22}{rate:>9.4%}   {c['passed']}/{c['total']}")
    print("-" * 72)
    print(f"报告已写入: {report_path}")
    print("=" * 72)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """评估一个已有的 PCAP 文件。"""
    pcap_path = Path(args.pcap)
    if not pcap_path.exists():
        print(f"PCAP 不存在: {pcap_path}", file=sys.stderr)
        return 1

    evaluator = Evaluator()
    reports = evaluator.evaluate_pcap(pcap_path)

    print("=" * 72)
    print(f"PCAP 评估: {pcap_path}")
    print(f"流数量: {len(reports)}")
    print("=" * 72)
    for report in reports:
        print(f"[流 {report.flow_index}] {report.endpoints} 包数 {report.packet_count}")
        print(f"    总体合规率: {report.overall_rate:.4%}")
        for dim, rate in report.rates.items():
            c = report.counts[dim]
            print(f"      {dim:<22}{rate:>9.4%}   {c['passed']}/{c['total']}")
        for issue in report.flow_issues:
            print(f"    ! [{issue.dimension}] {issue.message}")
        for pkt in report.packets:
            for issue in pkt.issues:
                print(
                    f"    ! pkt[{pkt.packet_index}] "
                    f"[{issue.dimension}] {issue.message}"
                )

    if args.out:
        payload = {
            "pcap_path": str(pcap_path),
            "flow_count": len(reports),
            "flows": [r.to_dict() for r in reports],
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fin:
            json.dump(payload, fin, ensure_ascii=False, indent=2)
            fin.write("\n")
        print(f"\n详细报告已写入: {out}")
    return 0


def cmd_llm_generate(args: argparse.Namespace) -> int:
    """用 TrafficLLM 生成结构化攻击事件并落盘。

    支持两条生成路径：

    * ``--mode json`` —— 要求模型直接输出完整 AttackScenario JSON
      （**实测基座模型通过率 0/5**）。
    * ``--mode event_plan`` —— 要求模型输出紧凑事件计划 DSL，
      再由确定性层翻译成完整场景（**实测基座模型通过率 5/5**）。
    """
    from .llm_adapter import TrafficLLMAdapter
    from .trafficllm_backend import ChatGLM2Backend

    backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=args.peft_path,
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=args.pre_seq_len,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
    )
    adapter = TrafficLLMAdapter(backend=backend)

    if args.mode == "event_plan":
        outcome = adapter.generate_event_plan(
            args.description, name=args.name or "TrafficLLM 生成的 IEC104 攻击场景"
        )
    else:
        outcome = adapter.generate(args.description)

    print("=" * 72)
    print(f"生成路径: {outcome.mode}")
    print(f"推理耗时: {outcome.latency_seconds} 秒")
    print(f"生成 Token: {outcome.generated_tokens} / Prompt Token: {outcome.prompt_tokens}")
    print("=" * 72)

    if not outcome.ok:
        print("模型生成未通过校验：", file=sys.stderr)
        print(f"  错误: {outcome.error}", file=sys.stderr)
        if outcome.validation:
            for issue in outcome.validation.errors:
                print(f"  - {issue}", file=sys.stderr)
        print("\n原始输出（前 2000 字符）:", file=sys.stderr)
        print(outcome.raw_output[:2000], file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else Path("output") / "llm_generated.json"
    adapter.save(outcome, out)
    print(f"模型生成成功，已保存: {out}")
    print(f"场景: {outcome.scenario.name}")
    print(f"事件数: {len(outcome.scenario.events)}")
    return 0


def cmd_scenarios(args: argparse.Namespace) -> int:
    """生成 5 类标准攻击场景（JSON + PCAP + 评估报告）。"""
    from .scenarios import ScenarioBuilder, standard_expectations, standard_specs
    from .quality_eval import (
        QualityEvaluation,
        QualityReport,
        evaluate_attack_behavior,
        evaluate_model_output,
    )
    from .llm_adapter import GenerationOutcome
    from .evaluator import Evaluator
    from .flow_validator import FlowValidator

    specs = standard_specs()
    expectations = standard_expectations()
    builder = ScenarioBuilder(provenance="rule")
    baseline = builder.build_normal(specs["normal"])

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator()
    reports = []
    evaluations = []

    for attack_type, spec in specs.items():
        scenario = builder.build(spec)
        case_dir = outdir / attack_type
        case_dir.mkdir(parents=True, exist_ok=True)

        flow_builder = TcpFlowBuilder(
            client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
            server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
            base_timestamp=1_700_000_000.0,
        )
        packets = flow_builder.build_scenario_flow(scenario)
        pcap_path = write_pcap(packets, case_dir / "flow.pcap")
        scenario_path = scenario.save(case_dir / "scenario.json")

        flow_report = FlowValidator().validate_flow(packets, 0, scenario=scenario)
        evaluation = evaluator.evaluate_scenario(
            scenario, packets=packets, pcap_path=pcap_path, scenario_path=scenario_path
        )
        evaluations.append(evaluation)

        # 规则生成没有「模型输出」，层次 A 用规则基线填充
        outcome = GenerationOutcome(
            scenario=scenario,
            validation=validate_scenario(scenario),
            provenance="rule",
            mode="rule",
        )
        model_quality = evaluate_model_output(outcome, spec, expectations[attack_type])
        behavior = evaluate_attack_behavior(
            scenario, spec, expectations[attack_type], baseline
        )
        reports.append(
            QualityReport(
                name=scenario.name,
                mode="rule",
                provenance="rule",
                model_output=model_quality,
                protocol={
                    "overall_rate": flow_report.overall_rate,
                    "rates": flow_report.rates,
                    "counts": {
                        k: {"passed": p, "total": t}
                        for k, (p, t) in flow_report.counts.items()
                    },
                },
                attack_behavior=behavior,
            )
        )
        print(
            f"[{attack_type:13s}] 事件 {len(scenario.events):4d}  "
            f"协议合规 {flow_report.overall_rate:.4%}  行为得分 {behavior.score:.2%}  "
            f"→ {case_dir}"
        )

    quality = QualityEvaluation(reports=reports)
    quality.save(outdir / "quality_report.json")
    batch = evaluator.evaluate_batch(evaluations, pcap_root=outdir)
    batch.save(outdir / "evaluation_report.json")
    print(f"\n质量报告: {outdir / 'quality_report.json'}")
    print(f"协议报告: {outdir / 'evaluation_report.json'}")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    """运行 A/B/C/D 四组对比实验。"""
    from .experiments import ComparativeExperiment, save_experiment_report

    adapter = None
    if args.model_path:
        from .llm_adapter import TrafficLLMAdapter
        from .trafficllm_backend import ChatGLM2Backend

        backend = ChatGLM2Backend(
            model_path=args.model_path,
            peft_path=args.peft_path,
            device=args.device,
            dtype=args.dtype,
            pre_seq_len=args.pre_seq_len,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
        )
        adapter = TrafficLLMAdapter(backend=backend)

    experiment = ComparativeExperiment(adapter=adapter)
    report = experiment.run_all(mode=args.mode)

    out = Path(args.out) if args.out else Path("output") / "iec104_integration" / "experiment_report.json"
    save_experiment_report(report, out)

    print("=" * 88)
    print("A/B/C/D 四组对比实验")
    print("=" * 88)
    header = (
        f"{'组':<4}{'说明':<34}{'结构化率':>10}{'协议合规':>10}"
        f"{'行为准确':>10}{'平均耗时':>10}"
    )
    print(header)
    print("-" * 88)
    for group_key, block in report["comparison"].items():
        print(
            f"{group_key:<4}{block['label']:<34}"
            f"{block['structured_output_rate']:>9.2%} "
            f"{block['mean_protocol_overall_rate']:>9.2%} "
            f"{block['mean_attack_behavior_score']:>9.2%} "
            f"{block['mean_generation_seconds']:>9.3f}s"
        )
    print("-" * 88)
    print(f"报告已写入: {out}")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    """打印 JSON Schema。"""
    from .schema import ATTACK_SCENARIO_SCHEMA

    print(json.dumps(ATTACK_SCENARIO_SCHEMA, ensure_ascii=False, indent=2))
    return 0


def cmd_supported(args: argparse.Namespace) -> int:
    """打印当前支持的协议字段与功能清单。"""
    from .constants import SUPPORTED_TYPE_IDS, UNSUPPORTED_TYPE_IDS

    print("=" * 72)
    print("当前支持的 IEC104 TypeID（可编码 + 可解析）")
    print("=" * 72)
    for tid, name in sorted(SUPPORTED_TYPE_IDS.items()):
        print(f"  {tid:>3}  {name}")
    print("=" * 72)
    print("已登记但尚未实现的 TypeID（生成时会明确报错）")
    print("=" * 72)
    for tid, name in sorted(UNSUPPORTED_TYPE_IDS.items()):
        print(f"  {tid:>3}  {name}")
    print("=" * 72)
    print("帧类型: I / S / U")
    print("U 帧功能: STARTDT act/con, STOPDT act/con, TESTFR act/con")
    print(
        "ASDU 字段: TypeID, VSQ(SQ/对象数), COT(原因码/NEGA/TEST), OA, CA, IOA, 元素数据区"
    )
    print("质量描述符: QDS (OV/BL/SB/NT/IV), SIQ, DIQ, QL/QLS")
    print("=" * 72)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="iec104_generation",
        description="IEC 60870-5-104 有状态流量生成与合规评估",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="从场景 JSON 生成一条双向流")
    p_gen.add_argument("--scenario", required=True, help="场景 JSON 路径")
    p_gen.add_argument("--outdir", default=None, help="输出目录")
    p_gen.add_argument(
        "--non-strict",
        action="store_true",
        help=(
            "允许把越界的数值型业务值按协议位宽截断编码，"
            "用于生成协议异常型攻击样本；不会修复任何字段"
        ),
    )
    p_gen.set_defaults(func=cmd_generate)

    p_batch = sub.add_parser("batch", help="批量生成并评估")
    p_batch.add_argument(
        "--scenarios", nargs="+", required=True, help="场景 JSON 的 glob 模式"
    )
    p_batch.add_argument("--outdir", default="output/batch", help="输出目录")
    p_batch.add_argument(
        "--non-strict",
        action="store_true",
        help=(
            "把协议异常型攻击也纳入批量评估：允许越界的数值型业务值按"
            "协议位宽截断编码，不会修复任何字段"
        ),
    )
    p_batch.set_defaults(func=cmd_batch)

    p_eval = sub.add_parser("evaluate", help="评估一个 PCAP")
    p_eval.add_argument("--pcap", required=True, help="PCAP 路径")
    p_eval.add_argument("--out", default=None, help="评估报告 JSON 输出路径")
    p_eval.set_defaults(func=cmd_evaluate)

    p_llm = sub.add_parser("llm-generate", help="用 TrafficLLM 生成结构化事件")
    p_llm.add_argument("--description", required=True, help="攻击场景描述")
    p_llm.add_argument("--model-path", required=True, help="ChatGLM2 基座模型路径")
    p_llm.add_argument("--peft-path", default=None, help="prefix-tuning 权重路径")
    p_llm.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_llm.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    p_llm.add_argument("--pre-seq-len", type=int, default=128,
                       help="prefix 长度；传 0 表示禁用 prefix-tuning（纯基座模型）")
    p_llm.add_argument("--max-new-tokens", type=int, default=256)
    p_llm.add_argument("--do-sample", action="store_true")
    p_llm.add_argument("--mode", default="event_plan", choices=["json", "event_plan"],
                       help="生成路径：json=完整 JSON（实测 0/5）；event_plan=事件计划 DSL（实测 5/5）")
    p_llm.add_argument("--name", default=None, help="场景名")
    p_llm.add_argument("--out", default=None, help="输出 JSON 路径")
    p_llm.set_defaults(func=cmd_llm_generate)

    p_scn = sub.add_parser("scenarios", help="生成 5 类标准攻击场景（JSON + PCAP + 报告）")
    p_scn.add_argument("--outdir", default="output/iec104_integration/scenarios")
    p_scn.set_defaults(func=cmd_scenarios)

    p_exp = sub.add_parser("experiment", help="运行 A/B/C/D 四组对比实验")
    p_exp.add_argument("--model-path", default=None,
                       help="ChatGLM2 基座模型路径；不提供则跳过 B/C 组的模型推理")
    p_exp.add_argument("--peft-path", default=None, help="prefix-tuning 权重路径")
    p_exp.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_exp.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    p_exp.add_argument("--pre-seq-len", type=int, default=128)
    p_exp.add_argument("--max-new-tokens", type=int, default=200)
    p_exp.add_argument("--do-sample", action="store_true")
    p_exp.add_argument("--mode", default="event_plan", choices=["json", "event_plan"])
    p_exp.add_argument("--out", default=None, help="实验报告输出路径")
    p_exp.set_defaults(func=cmd_experiment)

    p_schema = sub.add_parser("schema", help="打印攻击场景 JSON Schema")
    p_schema.set_defaults(func=cmd_schema)

    p_sup = sub.add_parser("supported", help="打印支持的协议字段清单")
    p_sup.set_defaults(func=cmd_supported)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())