#!/usr/bin/env python
# coding=utf-8
"""生成一个演示用的真实 IEC-104 PCAP（完整 Hybrid 链路）。

链路：
    Session Planner (确定性时序)
      + Header PEFT   (真实模型：五元组 / 源端口)
      + Payload PEFT  (真实模型：ASDU hex)
      + ASDU 语义校验器
      + ProtocolState (N(S)/N(R)、APCI)
      + TcpFlowBuilder (三次握手、Seq/Ack、拆除)

由于两个 6B 模型无法同时驻留一张 31GB 卡，采用两趟执行：
第一趟加载 Header PEFT 采集五元组，第二趟加载 Payload PEFT 组装 PCAP。

用法::

    python3 iec104_native/scripts/make_demo_pcap.py \\
        --sessions 3 --max-events 8 \\
        --out iec104_native/output/demo/iec104_demo.pcap
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: v1 权重必须使用 v1 固定指令，否则 prefix-tuning 会塌缩。
V1_INSTRUCTION = "Please generate a packet of IEC104 traffic."


def _dedupe_port(
    candidate: HeaderCandidate,
    used_ports: set,
    normalizer: Any,
    *,
    max_attempts: int = 64,
) -> HeaderCandidate:
    """若临时端口已被本 PCAP 内其他会话占用，则换一个新的可用端口。

    端口复用会让 Wireshark 把两条独立 TCP 连接合并成同一条流，
    从而破坏 N(S)/N(R) 连续性检查并造成"看起来像重传"的假象。
    这里只改**端口数值**，不改 IP，也不改模型采样到的端口风格
    （仍保持在临时端口区间内）。

    Args:
        candidate: 归一化后的候选端点。
        used_ports: 已占用的客户端临时端口集合（会被就地修改）。
        normalizer: 归一化器（用于记录审计）。
        max_attempts: 最多尝试的备用端口数量。

    Returns:
        端口不冲突的候选端点。
    """
    if candidate.sport not in used_ports:
        return candidate

    rng = random.Random(candidate.sport * 7919 + len(used_ports))
    for _ in range(max_attempts):
        alt = rng.randint(32768, 60999)
        if alt == 2404 or alt in used_ports:
            continue
        normalizer.corrections.append(
            {
                "model_output": {
                    "src": candidate.src,
                    "dst": candidate.dst,
                    "sport": candidate.sport,
                    "dport": candidate.dport,
                },
                "normalized": {
                    "client_ip": candidate.src,
                    "client_port": alt,
                    "server_ip": candidate.dst,
                    "server_port": candidate.dport,
                },
                "reason": "ephemeral_port_reuse",
            }
        )
        from iec104_native.scripts.build_planner_flow import HeaderCandidate
        return HeaderCandidate(
            candidate.src,
            candidate.dst,
            alt,
            candidate.dport,
            candidate.frame_type,
        )
    return candidate


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成演示用 IEC-104 PCAP")
    parser.add_argument(
        "--data_dir",
        default=str(ROOT / "iec104_native/data_sherlock_gen_v3"),
    )
    parser.add_argument("--mode", choices=("bootstrap", "markov", "hybrid"), default="hybrid")
    parser.add_argument(
        "--timing_mode",
        choices=("synthetic", "sherlock", "replay"),
        default="sherlock",
    )
    parser.add_argument("--engine", choices=("sandi-peft", "sandi2", "sandi", "sandi-v1", "sherlock"),
                        help="中文指令默认使用 sandi-peft，sandi2 为冻结 ChatGLM2 基线")
    parser.add_argument("--sandi-adapter", type=Path, help="sandi-peft 权重文件")
    parser.add_argument("--sandi-station", type=int, help="按训练集匿名站点编号固定生成端点")
    from iec104_native.sandi_flow.generate import add_options
    add_options(parser)
    parser.add_argument("--instruction", help="按中文指令生成精确包数的普通 IEC-104 PCAP")
    parser.add_argument("--instruction-peft", default=str(ROOT / "iec104_native/output/instruction_v1/instruction_peft"))
    parser.add_argument("--sessions", type=int)
    parser.add_argument("--max-events", type=int)
    parser.add_argument(
        "--keep-alive",
        action="store_true",
        help=(
            "让连接像真实变电站一样长期保持：不发送 FIN/ACK 挥手，"
            "并在事件之间插入 TESTFR 心跳（U 帧）。"
            "真实 IEC-104 连接通常持续数小时到数天。"
        ),
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=15.0,
        help="TESTFR 心跳间隔（秒），仅在 --keep-alive 时生效。",
    )
    parser.add_argument(
        "--session-gap",
        type=float,
        default=5.0,
        help=(
            "相邻 session 之间的间隔（秒）。下一个 session 从上一个 "
            "session 结束后这么久开始，保证全局时间戳单调递增。"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--model_path", default=str(ROOT / "models/chatglm2/chatglm2-6b"))
    parser.add_argument("--header_peft", default=str(ROOT / "iec104_native/peft/sherlock_header"))
    parser.add_argument("--payload_peft", default=str(ROOT / "iec104_native/peft/sherlock_payload"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--out")
    parser.add_argument("--report")
    args = parser.parse_args()
    legacy_options = (args.device != "cuda" or args.dtype != "float16"
                      or args.flow_peft != str(ROOT / "iec104_native/output/sandi_flow_v1/unified_prefix")
                      or Path(args.model_path).resolve() != (ROOT / "models/chatglm2/chatglm2-6b").resolve())
    if args.engine is None:
        if args.instruction is not None or args.packets is not None:
            args.engine = "sandi-v1" if legacy_options and args.sandi_adapter is None else "sandi-peft"
        else:
            args.engine = "sherlock"
    if args.sandi_adapter is not None and args.engine != "sandi-peft":
        parser.error("--sandi-adapter 适用于 sandi-peft")
    if args.sandi_station is not None and args.engine not in ("sandi-peft", "sandi2", "sandi"):
        parser.error("--sandi-station 适用于 sandi-peft 和 sandi2")
    if args.engine == "sherlock" and args.packets is not None:
        parser.error("--packets 适用于 SANDI。Sherlock 可以通过 --instruction 指定包数")
    if args.engine in ("sandi-peft", "sandi2", "sandi", "sandi-v1"):
        if args.max_events is not None or args.keep_alive:
            parser.error("SANDI 使用完整连接和总包数，请用 --packets 或 --instruction")
        if args.instruction is not None and (args.sessions is not None or args.packets is not None):
            parser.error("使用中文指令时请在指令中指定连接数")
        args.packets = 32 if args.packets is None else args.packets
        args.sessions = 1 if args.sessions is None else args.sessions
        if args.engine == "sandi" and legacy_options and args.sandi_station is None:
            args.engine = "sandi-v1"
        if args.engine == "sandi-peft" and args.device != "cuda":
            parser.error("sandi-peft 需要 CUDA")
        folder = {"sandi-peft": "sandi_peft", "sandi2": "sandi2", "sandi": "sandi2",
                  "sandi-v1": "sandi_flow_v1"}[args.engine]
        args.out = args.out or str(ROOT / "iec104_native/output" / folder / "flow.pcap")
        return args
    if args.instruction is not None and (args.sessions is not None or args.max_events is not None):
        parser.error("使用 --instruction 时，请在中文指令中指定连接数和包数")
    args.sessions = 3 if args.sessions is None else args.sessions
    args.max_events = 8 if args.max_events is None else args.max_events
    default_dir = ROOT / "iec104_native/output"
    if args.instruction is not None:
        args.out = args.out or str(default_dir / "instruction_v1/capture.pcap")
        args.report = args.report or str(Path(args.out).with_suffix(".report.json"))
    else:
        args.out = args.out or str(default_dir / "demo/iec104_demo.pcap")
        args.report = args.report or str(default_dir / "demo/iec104_demo.report.json")
    return args


def _make_backend(args: argparse.Namespace, which: str) -> Any:
    from iec104_generation.trafficllm_backend import ChatGLM2Backend

    peft_path = args.header_peft if which == "header" else args.payload_peft
    return ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=peft_path,
        device=args.device,
        dtype=args.dtype,
        pre_seq_len=128,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8,
        top_p=0.8,
    )


def _release(backend: Optional[Any]) -> None:
    import gc

    if backend is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    del backend
    gc.collect()


def main() -> int:
    args = get_args()
    if args.engine in ("sandi-peft", "sandi2", "sandi", "sandi-v1"):
        if args.engine == "sandi-peft":
            from iec104_native.sandi_peft.generate import generate
        elif args.engine in ("sandi2", "sandi"):
            from iec104_native.sandi2.generate import generate
        else:
            from iec104_native.sandi_flow.generate import generate
        generate(args)
        return 0
    from iec104_generation.flow_validator import FlowValidator
    from iec104_native.asdu_validator import validate_asdu
    from iec104_native.endpoint_normalizer import EndpointNormalizer
    from iec104_native.session_planner import SessionPlanner, load_templates
    from iec104_native.scripts.build_planner_flow import (
        AssemblyReport,
        FixedHeaderProvider,
        HeaderCandidate,
        build_plan_pcap,
    )
    from iec104_native.time_sampler import TimeSampler, load_timing_observations

    budgets = None
    intent_info = {}
    if args.instruction is not None:
        from dataclasses import asdict
        from iec104_generation.trafficllm_backend import ChatGLM2Backend
        from iec104_native.packet_instruction import checked_request

        if args.keep_alive:
            raise ValueError("精确包数模式生成完整关闭的连接")
        if Path(args.out).resolve() == Path(args.report).resolve():
            raise ValueError("PCAP 和报告需要不同的输出路径")
        instruction_model = ChatGLM2Backend(args.model_path, args.instruction_peft,
                                           device=args.device, dtype=args.dtype, max_new_tokens=64)
        request, prediction = checked_request(args.instruction, instruction_model)
        budgets = request.budgets()
        args.sessions = request.sessions
        intent_info = dict(instruction=args.instruction, request=asdict(request),
                           model_prediction=asdict(prediction), instruction_peft=args.instruction_peft)
        del instruction_model

    data_dir = Path(args.data_dir)
    templates = load_templates(data_dir / "manifest.json", data_dir, allowed_splits=("train",))
    if budgets is not None:
        templates = [t for t in templates if any(
            e.frame_type == "I" and e.type_id == 13 and e.direction == "monitor_to_control"
            for e in t.events)]
    observations, timelines = load_timing_observations(data_dir, allowed_splits=("train",))

    planner = SessionPlanner(templates, seed=args.seed, mode=args.mode)
    normalizer = EndpointNormalizer()
    used_ports: set = set()
    sampler = TimeSampler(
        observations,
        timelines,
        mode=args.timing_mode,
        seed=args.seed,
        synthetic_interval=0.01,
    )

    # ---- 第一趟：Planner 出计划 + Header PEFT 出五元组 --------------------
    print("[demo] 第一趟：Planner + Header PEFT")
    plans = []
    header_cache: List[Optional[HeaderCandidate]] = []
    header_raws: List[str] = []
    header_backend = _make_backend(args, "header")
    try:
        for index in range(args.sessions):
            plan = planner.plan(session_id=f"demo_{index:06d}")
            if budgets is None and args.max_events > 0:
                from iec104_generation.session_plan import SessionPlan

                plan = SessionPlan(
                    session_id=plan.session_id,
                    events=plan.events[: args.max_events],
                    mode=plan.mode,
                    metadata=plan.metadata,
                )
            plans.append(plan)
            record = header_backend.generate_with_record(V1_INSTRUCTION)
            header_raws.append(record.raw_output)
            header = json.loads(
                record.raw_output.strip().replace("'", '"')
            )
            # 端点角色归一化：主站=client 主动发起，子站=server 监听 2404。
            normalized = normalizer.normalize(
                str(header["src"]),
                str(header["dst"]),
                int(header["sport"]),
                int(header["dport"]),
            )
            # 端口去重：同一 PCAP 内不同会话不复用同一个临时端口，
            # 避免 Wireshark 把它们合并成同一条 TCP 流。
            candidate = HeaderCandidate(
                normalized.client_ip,
                normalized.server_ip,
                normalized.client_port,
                normalized.server_port,
                plan.events[0].frame_type,
            )
            candidate = _dedupe_port(candidate, used_ports, normalizer)
            used_ports.add(candidate.sport)
            header_cache.append(candidate)
            print(
                f"[demo]   session {index}: {candidate.src}:{candidate.sport}"
                f" -> {candidate.dst}:{candidate.dport}"
                f"{'  [方向已纠正]' if normalized.swapped else ''}"
            )
    finally:
        del header_backend

    # ---- 第二趟：Payload PEFT + 组装 PCAP --------------------------------
    print("[demo] 第二趟：Payload PEFT + 组装")
    from iec104_native.peft_providers import PeftPayloadProvider

    payload_backend = _make_backend(args, "payload")
    validator = FlowValidator()
    report = AssemblyReport()
    all_packets: List[object] = []
    sessions_info: List[Dict[str, Any]] = []

    try:
        # 各 session 的时间轴必须**顺序累加**，不能是 base + index*固定间隔。
        # 真实 session 的持续时间由 TimeSampler 采样得到，常常超过 100s；
        # 若用固定间隔，后一个 session 的起点会落进前一个 session 的时间
        # 范围内部，Wireshark 按时间排序后就会出现"时间戳倒流"。
        next_base_timestamp = 1700000000.0
        for index, plan in enumerate(plans):
            cached = header_cache[index]
            header = FixedHeaderProvider(
                cached.src, cached.dst, cached.sport, cached.dport
            )
            payload = PeftPayloadProvider(
                payload_backend, instruction_template=V1_INSTRUCTION
            )
            try:
                packets = build_plan_pcap(
                    plan,
                    header=header,
                    payload=payload,
                    sampler=sampler,
                    base_timestamp=next_base_timestamp,
                    client_isn=1000 + index * 10000,
                    server_isn=5000 + index * 10000,
                    report=report,
                    packet_budget=None if budgets is None else budgets[index],
                    keep_alive=args.keep_alive,
                    heartbeat_interval=args.heartbeat_interval,
                )
            except Exception as exc:
                if budgets is not None:
                    raise
                print(f"[demo] session {index} 组流失败: {exc}")
                continue

            all_packets.extend(packets)
            # 下一个 session 从本 session 结束之后开始，保证全局时间单调。
            session_span = (
                max(float(p.time) for p in packets)
                - min(float(p.time) for p in packets)
                if packets
                else 0.0
            )
            next_base_timestamp = (
                max(float(p.time) for p in packets) + args.session_gap
            )
            flow_report = validator.validate_flow(packets, flow_index=index)
            sessions_info.append(
                {
                    "session_id": plan.session_id,
                    "endpoint": f"{cached.src}:{cached.sport} -> {cached.dst}:{cached.dport}",
                    "header_model_raw": header_raws[index],
                    "events": len(plan.events) if budgets is None else budgets[index] - 8,
                    "packets": len(packets),
                    "time_span_seconds": round(session_span, 6),
                    "start_timestamp": round(
                        min(float(p.time) for p in packets), 6
                    ),
                    "end_timestamp": round(
                        max(float(p.time) for p in packets), 6
                    ),
                    "checks": {
                        dim: {"passed": p, "total": t}
                        for dim, (p, t) in flow_report.counts.items()
                    },
                    "issues": [i.to_dict() for i in flow_report.issues]
                    if hasattr(flow_report, "issues")
                    else [],
                }
            )
            print(f"[demo]   session {index}: {len(packets)} 包, 检查通过 "
                  f"{flow_report.counts}")
    finally:
        _release(payload_backend)

    # ---- 落盘 -------------------------------------------------------------
    from scapy.all import wrpcap

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if budgets is not None:
        from tempfile import TemporaryDirectory
        from iec104_native.verify_packet_budget import verify

        with TemporaryDirectory(dir=out_path.parent) as staging:
            pending = Path(staging) / "capture.pcap"
            wrpcap(str(pending), all_packets)
            intent_info["verification"] = verify(pending, budgets)
            pending.replace(out_path)
    elif all_packets:
        wrpcap(str(out_path), all_packets)
    print(f"[demo] PCAP: {out_path}  ({len(all_packets)} 包)")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                **intent_info,
                "assembly": report.to_dict(),
                "sessions": sessions_info,
                "endpoint_normalization": normalizer.to_dict(),
                "pcap": str(out_path),
                "packet_count": len(all_packets),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[demo] 报告: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
