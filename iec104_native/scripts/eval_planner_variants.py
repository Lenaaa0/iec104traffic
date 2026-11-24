#!/usr/bin/env python
# coding=utf-8
"""阶段 6：端到端对照评估。

对照三条生成链路，用**同一套**指标口径衡量各自贡献：

===============================  ==========================================
组别                              说明
===============================  ==========================================
``baseline_deterministic``        Planner + 确定性 Header/Payload provider
                                  （无模型，纯规则），作为对照组
``planner_payload_peft``          Planner + 真实 Payload PEFT
                                  （Header 仍用确定性 provider）
``planner_header_payload_peft``   Planner + 真实 Header PEFT + 真实 Payload PEFT
===============================  ==========================================

指标口径（严格区分四个层级，不混用 ``valid_rate``）：

* ``model_valid``     模型原始输出本身是否可解析 / 可校验；
* ``preserved_valid`` 模型输出未经修改直接进入组装后是否合规；
* ``repaired_valid``  经过规则修复（长度回填、状态机覆盖序号）后是否合规；
* ``strict_valid``    最终 PCAP 上所有检查点是否全部通过。

包级指标
    APDU 合法率、TypeID ASDU 合规率、帧型合法率、Payload 生成率、
    模型原始失败率。

会话级指标
    双向状态转换合法率、N(S)/N(R) 连续率、请求/响应关联率、
    会话长度、方向交替率、I/S/U 与 TypeID 分布、五元组多样性。

PCAP 级指标
    TCP Seq/Ack 连续率、双向流完整性、IP/TCP 校验和、APDU 识别率、
    独立连接实例数。

用法::

    python3 iec104_native/scripts/eval_planner_variants.py \\
        --groups baseline_deterministic planner_payload_peft \\
        --sessions 20 --max-events 32 \\
        --out iec104_native/output/session_planner_v1/variant_eval.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import parse_apdu
from iec104_generation.flow_validator import FlowValidator
from iec104_generation.session_plan import SessionPlan
from iec104_native.asdu_validator import validate_asdu
from iec104_native.endpoint_normalizer import EndpointNormalizer
from iec104_native.scripts.build_planner_flow import (
    AssemblyReport,
    FixedHeaderProvider,
    build_plan_pcap,
)
from iec104_native.session_planner import SessionPlanner, load_templates
from iec104_native.time_sampler import TimeSampler, load_timing_observations

#: Payload PEFT provider（仅在需要模型时导入，保持基线组无模型依赖）。
PeftPayloadProvider: Any = None


def _payload_provider_class() -> Any:
    global PeftPayloadProvider
    if PeftPayloadProvider is None:
        from iec104_native.peft_providers import PeftPayloadProvider as _cls

        PeftPayloadProvider = _cls
    return PeftPayloadProvider


# ---------------------------------------------------------------------------
# 确定性 Payload provider（对照组）
# ---------------------------------------------------------------------------


class DeterministicPayloadProvider:
    """规则生成的合法 TypeID 13 ASDU（对照组，不调用模型）。"""

    def __init__(self, *, seed: int = 20261115) -> None:
        self.rng = random.Random(seed)

    def asdu(self, type_id: int) -> bytes:
        from iec104_generation.asdu_encoder import encode_asdu
        from iec104_generation.schema import AsduEvent

        if type_id != 13:
            raise ValueError(f"确定性 provider 仅支持 TypeID 13，收到 {type_id}")
        event = AsduEvent(
            type_id=13,
            cot=1,
            ca=self.rng.randint(100, 140),
            ioa=self.rng.randint(10000, 10100),
            value=round(self.rng.uniform(0.0, 100.0), 3),
            quality=0,
            originator=0,
        )
        return encode_asdu(event)


def _ratio(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


def _pick_free_port(seed_port: int, used_ports: set, *, max_attempts: int = 64) -> Optional[int]:
    """在临时端口区间内挑一个未被占用的端口。

    端口复用会让 Wireshark 把两条独立 TCP 连接合并成同一条流，
    破坏 N(S)/N(R) 连续性检查，并产生"像重传"的假象。
    """
    rng = random.Random(seed_port * 7919 + len(used_ports))
    for _ in range(max_attempts):
        alt = rng.randint(32768, 60999)
        if alt == 2404 or alt in used_ports:
            continue
        return alt
    return None


def _port_stats(ports: Sequence[int]) -> Dict[str, Any]:
    """端口分布统计。

    真实抓包的源端口是**不规则**的（由操作系统临时端口分配），
    而规则生成的端口往往是**连续**的。用 ``sequential_ratio``
    量化「端口是否呈人工序列」，作为真实感的负向指标。
    """
    if not ports:
        return {}
    ordered = sorted(ports)
    unique = sorted(set(ports))
    consecutive = sum(
        1 for a, b in zip(unique, unique[1:]) if b - a == 1
    )
    return {
        "count": len(ports),
        "distinct": len(unique),
        "min": min(ports),
        "max": max(ports),
        "mean": round(statistics.mean(ports), 3),
        "sequential_ratio": _ratio(consecutive, max(0, len(unique) - 1)),
    }


# ---------------------------------------------------------------------------
# 指标收集
# ---------------------------------------------------------------------------


@dataclass
class VariantMetrics:
    """某一组（variant）的累计指标。"""

    name: str

    sessions: int = 0
    packets: int = 0
    events_planned: int = 0
    events_assembled: int = 0
    events_rejected: int = 0

    # 包级
    apdu_total: int = 0
    apdu_valid: int = 0
    asdu_total: int = 0
    asdu_valid: int = 0
    frame_types: Counter = field(default_factory=Counter)
    type_ids: Counter = field(default_factory=Counter)
    payload_requests: int = 0
    payload_success: int = 0

    # 模型原始输出
    model_attempts: int = 0
    model_parse_failed: int = 0
    model_semantic_failed: int = 0
    model_conflicts: int = 0

    # 会话级
    five_tuples: set = field(default_factory=set)
    session_lengths: List[int] = field(default_factory=list)
    direction_alternations: List[float] = field(default_factory=list)
    request_response_pairs: int = 0
    unmatched_requests: int = 0
    unmatched_responses: int = 0

    # PCAP 级（来自 FlowValidator）
    check_pass: int = 0
    check_total: int = 0
    dimension_pass: Counter = field(default_factory=Counter)
    dimension_total: Counter = field(default_factory=Counter)
    checksum_pass: int = 0
    checksum_total: int = 0
    tcp_seq_ok: int = 0
    tcp_seq_total: int = 0
    state_transitions_total: int = 0
    state_transitions_ok: int = 0
    ns_nr_total: int = 0
    ns_nr_ok: int = 0

    # 五元组真实感（Header PEFT 的主要贡献维度）
    source_ports: List[int] = field(default_factory=list)
    destination_ports: List[int] = field(default_factory=list)
    destination_hosts: List[str] = field(default_factory=list)

    # 计时
    elapsed_seconds: float = 0.0
    #: 被拒事件的失败原因分布。
    rejection_reasons: Counter = field(default_factory=Counter)

    def to_dict(self) -> Dict[str, Any]:
        def ratio(num: int, den: int) -> float:
            return round(num / den, 6) if den else 0.0

        return {
            "name": self.name,
            "sessions": self.sessions,
            "packets": self.packets,
            "events": {
                "planned": self.events_planned,
                "assembled": self.events_assembled,
                "rejected": self.events_rejected,
                "assembly_rate": ratio(self.events_assembled, self.events_planned),
                "rejection_reasons": dict(self.rejection_reasons),
            },
            "packet_level": {
                "apdu_valid_rate": ratio(self.apdu_valid, self.apdu_total),
                "asdu_valid_rate": ratio(self.asdu_valid, self.asdu_total),
                "payload_generation_rate": ratio(self.payload_success, self.payload_requests),
                "frame_types": dict(self.frame_types),
                "type_ids": {str(k): v for k, v in sorted(self.type_ids.items())},
            },
            "model_level": {
                "attempts": self.model_attempts,
                "parse_failure_rate": ratio(self.model_parse_failed, self.model_attempts),
                "semantic_failure_rate": ratio(
                    self.model_semantic_failed, self.model_attempts
                ),
                "conflict_count": self.model_conflicts,
            },
            "session_level": {
                "state_transition_valid_rate": ratio(
                    self.state_transitions_ok, self.state_transitions_total
                ),
                "ns_nr_continuity_rate": ratio(self.ns_nr_ok, self.ns_nr_total),
                "request_response_pair_rate": ratio(
                    self.request_response_pairs,
                    self.request_response_pairs + self.unmatched_requests,
                ),
                "mean_session_length": (
                    round(statistics.mean(self.session_lengths), 3)
                    if self.session_lengths
                    else 0.0
                ),
                "median_session_length": (
                    statistics.median(self.session_lengths) if self.session_lengths else 0
                ),
                "mean_direction_alternation": (
                    round(statistics.mean(self.direction_alternations), 6)
                    if self.direction_alternations
                    else 0.0
                ),
                "distinct_five_tuples": len(self.five_tuples),
                "source_port_stats": _port_stats(self.source_ports),
                "destination_port_stats": _port_stats(self.destination_ports),
                "destination_host_diversity": (
                    len(set(self.destination_hosts)) if self.destination_hosts else 0
                ),
            },
            "pcap_level": {
                "overall_check_rate": ratio(self.check_pass, self.check_total),
                "checksum_valid_rate": ratio(self.checksum_pass, self.checksum_total),
                "tcp_seq_continuity_rate": ratio(self.tcp_seq_ok, self.tcp_seq_total),
                "dimensions": {
                    dim: {
                        "passed": self.dimension_pass.get(dim, 0),
                        "total": self.dimension_total.get(dim, 0),
                        "rate": ratio(
                            self.dimension_pass.get(dim, 0), self.dimension_total.get(dim, 0)
                        ),
                    }
                    for dim in sorted(self.dimension_total)
                },
            },
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


# ---------------------------------------------------------------------------
# 单会话生成与统计
# ---------------------------------------------------------------------------


def _collect_plan_stats(metrics: VariantMetrics, plan: SessionPlan) -> None:
    """从 Planner 计划中统计请求/响应配对与方向交替率。"""
    request_ids = {e.request_id for e in plan.events if e.request_id}
    response_ids = {e.response_id for e in plan.events if e.response_id}
    metrics.request_response_pairs += len(request_ids & response_ids)
    metrics.unmatched_requests += len(request_ids - response_ids)
    metrics.unmatched_responses += len(response_ids - request_ids)

    directions = [e.direction for e in plan.events]
    if len(directions) > 1:
        alternations = sum(
            1 for a, b in zip(directions, directions[1:]) if a != b
        )
        metrics.direction_alternations.append(alternations / (len(directions) - 1))

    metrics.events_planned += len(plan.events)
    metrics.session_lengths.append(len(plan.events))


def _inspect_packets(metrics: VariantMetrics, packets: Sequence[object]) -> None:
    """逐包检查 APDU / ASDU 合规性，并记录帧型与 TypeID 分布。"""
    from scapy.all import TCP

    for packet in packets:
        raw = bytes(packet[TCP].payload) if TCP in packet else b""
        if not raw:
            continue
        metrics.apdu_total += 1
        try:
            parsed = parse_apdu(raw)
        except Exception:
            parsed = None
        if parsed is not None:
            metrics.apdu_valid += 1
            frame_type = parsed.apdu_type.name if hasattr(parsed, "apdu_type") else None
            if frame_type:
                metrics.frame_types[frame_type] += 1
            asdu_bytes = getattr(parsed, "asdu_bytes", b"") or b""
            if asdu_bytes:
                metrics.asdu_total += 1
                result = validate_asdu(asdu_bytes, strict=False)
                if result.valid:
                    metrics.asdu_valid += 1
                metrics.type_ids[result.type_id] += 1
            else:
                metrics.frame_types[frame_type or "unknown"] += 1
        else:
            metrics.frame_types["unparsable"] += 1


def _collect_flow_report(metrics: VariantMetrics, report: Any) -> None:
    """把 FlowValidator 的结果折算成累计指标。

    ``FlowReport.counts`` 以**维度**为键，值为 ``(通过数, 总数)``。
    ``protocol_state['transitions']`` 是状态转换记录列表。
    """
    for dim, (passed, total) in report.counts.items():
        metrics.dimension_pass[dim] += passed
        metrics.dimension_total[dim] += total
        metrics.check_pass += passed
        metrics.check_total += total

    for packet in report.packets:
        if not packet.payload_len:
            continue
        metrics.tcp_seq_total += 1
        if not any(issue.dimension == "tcp_session" for issue in packet.issues):
            metrics.tcp_seq_ok += 1
        metrics.checksum_total += 1
        if not any(issue.dimension == "checksum" for issue in packet.issues):
            metrics.checksum_pass += 1

    state = report.protocol_state or {}
    transitions = state.get("transitions") or []
    metrics.state_transitions_total += len(transitions)
    for transition in transitions:
        if isinstance(transition, dict):
            valid = transition.get("valid", transition.get("passed", True))
        else:
            valid = bool(transition)
        if valid:
            metrics.state_transitions_ok += 1

    # N(S)/N(R) 连续性：由 message_order 维度承担
    ns_pass, ns_total = report.counts.get("message_order", (0, 0))
    metrics.ns_nr_ok += ns_pass
    metrics.ns_nr_total += ns_total


# ---------------------------------------------------------------------------
# 三条链路
# ---------------------------------------------------------------------------


def _build_backends(
    group: str, args: argparse.Namespace, which: str
) -> Optional[Any]:
    """创建单个模型后端。

    .. important::
       两个 6B 模型不能同时驻留在一张 31GB 显存的卡上
       （每个约 15GB，加 KV cache 会 OOM）。因此
       ``planner_header_payload_peft`` 组采用**两趟**执行：
       先跑 Header（收集五元组），释放显存，再跑 Payload。

    Args:
        group: 组名。
        args: 命令行参数。
        which: ``"header"`` 或 ``"payload"``。
    """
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


def _release_backend(backend: Optional[Any]) -> None:
    """释放后端占用的显存。"""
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


def _build_providers(
    group: str,
    args: argparse.Namespace,
    index: int,
    header_backend: Optional[Any] = None,
    payload_backend: Optional[Any] = None,
    normalizer: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """按组别构造 (header, payload)。

    Args:
        normalizer: 端点角色归一化器。仅 ``planner_header_payload_peft``
            组需要——它使用模型给出的五元组，必须归一化为
            「主站=client 主动发起 / 子站=server 监听 2404」，
            否则 Wireshark 无法识别该连接的 IEC-104 负载。
    """
    if group == "baseline_deterministic":
        header = FixedHeaderProvider(
            src=f"172.16.1.{2 + index % 250}",
            dst=f"172.16.3.{2 + index % 250}",
            sport=40000 + index,
            dport=2404,
        )
        return header, DeterministicPayloadProvider(seed=args.seed + index)

    from iec104_native.peft_providers import (
        PeftHeaderProvider,
        PeftPayloadProvider,
    )

    if group == "planner_payload_peft":
        header = FixedHeaderProvider(
            src=f"172.16.1.{2 + index % 250}",
            dst=f"172.16.3.{2 + index % 250}",
            sport=40000 + index,
            dport=2404,
        )
    else:
        header = PeftHeaderProvider(
            header_backend,
            instruction_template="Please generate a packet of IEC104 traffic.",
            normalizer=normalizer,
        )
    payload = PeftPayloadProvider(
        payload_backend,
        instruction_template="Please generate a packet of IEC104 traffic.",
    )
    return header, payload


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段 6 端到端对照评估")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=[
            "baseline_deterministic",
            "planner_payload_peft",
            "planner_header_payload_peft",
        ],
        choices=[
            "baseline_deterministic",
            "planner_payload_peft",
            "planner_header_payload_peft",
        ],
    )
    parser.add_argument(
        "--data_dir", default=str(ROOT / "iec104_native/data_sherlock_gen_v3")
    )
    parser.add_argument("--mode", choices=("bootstrap", "markov", "hybrid"), default="hybrid")
    parser.add_argument("--timing_mode", choices=("synthetic", "sherlock", "replay"), default="synthetic")
    parser.add_argument("--sessions", type=int, default=20)
    parser.add_argument("--max-events", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--model_path", default=str(ROOT / "models/chatglm2/chatglm2-6b"))
    parser.add_argument("--header_peft", default=str(ROOT / "iec104_native/peft/sherlock_header"))
    parser.add_argument("--payload_peft", default=str(ROOT / "iec104_native/peft/sherlock_payload"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument(
        "--out",
        default=str(
            ROOT / "iec104_native/output/session_planner_v1/variant_eval.json"
        ),
    )
    parser.add_argument("--pcap-dir", default=None, help="可选：把各组 PCAP 落盘到此目录")
    return parser.parse_args()


def main() -> int:
    import time

    from scapy.all import wrpcap

    args = get_args()
    data_dir = Path(args.data_dir)
    templates = load_templates(
        data_dir / "manifest.json", data_dir, allowed_splits=("train",)
    )
    observations, timelines = load_timing_observations(
        data_dir, allowed_splits=("train",)
    )

    results: Dict[str, Any] = {}
    for group in args.groups:
        print(f"[eval] 组别: {group}")
        metrics = VariantMetrics(name=group)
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
        validator = FlowValidator()
        report = AssemblyReport()
        group_packets: List[object] = []
        # 各 session 的时间轴顺序累加，保证全局时间戳单调递增。
        next_base_timestamp = 1700000000.0

        # ---- 第一趟：生成计划与 Header 五元组 -----------------------------
        plans: List[SessionPlan] = []
        header_cache: List[Optional[Tuple[str, str, int, int]]] = []
        header_failures: List[Any] = []
        started = time.time()

        header_backend = None
        if group == "planner_header_payload_peft":
            print("[eval]   第一趟：加载 Header PEFT，生成五元组")
            header_backend = _build_backends(group, args, "header")

        for index in range(args.sessions):
            plan = planner.plan(session_id=f"{group}_{index:06d}")
            if args.max_events > 0:
                plan = SessionPlan(
                    session_id=plan.session_id,
                    events=plan.events[: args.max_events],
                    mode=plan.mode,
                    metadata=plan.metadata,
                )
            _collect_plan_stats(metrics, plan)
            plans.append(plan)

            if group == "planner_header_payload_peft":
                header, _ = _build_providers(
                    group, args, index, header_backend, None, normalizer
                )
                try:
                    candidate = header.candidate(plan.events[0].frame_type)
                    # 端口去重：同一 PCAP 内不同会话不复用临时端口，
                    # 否则 Wireshark 会把它们合并成同一条 TCP 流。
                    if candidate.sport in used_ports:
                        alt = _pick_free_port(candidate.sport, used_ports)
                        if alt is not None:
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
                            candidate = FixedHeaderProvider(
                                candidate.src,
                                candidate.dst,
                                alt,
                                candidate.dport,
                            ).candidate(plan.events[0].frame_type)
                    used_ports.add(candidate.sport)
                    header_cache.append(
                        (
                            candidate.src,
                            candidate.dst,
                            candidate.sport,
                            candidate.dport,
                        )
                    )
                except Exception:
                    header_cache.append(None)
                header_failures.extend(getattr(header, "failures", []))
            else:
                header_cache.append(None)

        _release_backend(header_backend)
        header_backend = None

        # ---- 第二趟：组装 PCAP（Payload PEFT） ----------------------------
        payload_backend = None
        if group != "baseline_deterministic":
            print("[eval]   第二趟：加载 Payload PEFT，组装 PCAP")
            payload_backend = _build_backends(group, args, "payload")

        for index, plan in enumerate(plans):
            if group == "planner_header_payload_peft":
                cached = header_cache[index]
                if cached is None:
                    # Header 模型失败：该会话无法建立端点，显式跳过并记录。
                    metrics.events_rejected += len(plan.events)
                    metrics.rejection_reasons["header_unavailable"] += len(plan.events)
                    continue
                src, dst, sport, dport = cached
                header = FixedHeaderProvider(src, dst, sport, dport)
                payload = _payload_provider_class()(
                    payload_backend,
                    instruction_template="Please generate a packet of IEC104 traffic.",
                )
            else:
                header, payload = _build_providers(
                    group, args, index, None, payload_backend
                )
            if hasattr(header, "reset_session"):
                header.reset_session()

            payload_requests = sum(
                1 for e in plan.events if e.frame_type == "I" and e.type_id is not None
            )
            metrics.payload_requests += payload_requests

            rejected_before = len(report.rejected_events)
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
                )
            except Exception as exc:  # pragma: no cover - 防御性
                print(f"[eval] 会话 {index} 组流失败: {exc}")
                continue

            # 下一个 session 从本 session 结束之后开始，保证全局时间单调。
            if packets:
                next_base_timestamp = max(float(p.time) for p in packets) + 5.0

            # 成功进入 APDU 的 I 帧即 payload 生成成功。
            rejected_i = sum(
                1
                for r in report.rejected_events[rejected_before:]
                if r.get("event", {}).get("frame_type") == "I"
            )
            metrics.payload_success += payload_requests - rejected_i

            group_packets.extend(packets)
            metrics.sessions += 1
            metrics.packets += len(packets)

            # provider 失败统计
            provider_failures = list(getattr(header, "failures", []))
            provider_failures += list(getattr(payload, "failures", []))
            for failure in provider_failures:
                metrics.model_attempts += 1
                if failure.reason.endswith("parse_failed"):
                    metrics.model_parse_failed += 1
                elif "semantic_violation" in failure.reason:
                    metrics.model_semantic_failed += 1
                elif "conflict" in failure.reason:
                    metrics.model_conflicts += 1

            try:
                candidate = header.candidate(plan.events[0].frame_type)
            except Exception:
                candidate = None
            if candidate is not None:
                metrics.five_tuples.add(
                    (candidate.src, candidate.dst, candidate.sport, candidate.dport)
                )
                metrics.source_ports.append(candidate.sport)
                metrics.destination_ports.append(candidate.dport)
                metrics.destination_hosts.append(candidate.dst)

            flow_report = validator.validate_flow(packets, flow_index=index)
            _collect_flow_report(metrics, flow_report)

        # Header 阶段的失败也要计入模型级指标。
        for failure in header_failures:
            metrics.model_attempts += 1
            if failure.reason.endswith("parse_failed"):
                metrics.model_parse_failed += 1
            elif "semantic_violation" in failure.reason:
                metrics.model_semantic_failed += 1
            elif "conflict" in failure.reason:
                metrics.model_conflicts += 1

        _release_backend(payload_backend)
        payload_backend = None

        metrics.events_assembled = report.events
        metrics.events_rejected = len(report.rejected_events)
        for rejected in report.rejected_events:
            metrics.rejection_reasons[str(rejected.get("reason", "unknown"))] += 1
        metrics.elapsed_seconds = time.time() - started

        _inspect_packets(metrics, group_packets)

        if args.pcap_dir:
            pcap_dir = Path(args.pcap_dir)
            pcap_dir.mkdir(parents=True, exist_ok=True)
            pcap_path = pcap_dir / f"{group}.pcap"
            if group_packets:
                wrpcap(str(pcap_path), group_packets)
            print(f"[eval] PCAP: {pcap_path}")

        results[group] = metrics.to_dict()
        results[group]["endpoint_normalization"] = normalizer.to_dict()
        print(json.dumps(results[group], ensure_ascii=False, indent=2))

    # 相对基线的增量
    baseline = results.get("baseline_deterministic")
    if baseline:
        for group, data in results.items():
            if group == "baseline_deterministic":
                continue
            data["delta_vs_baseline"] = {
                "apdu_valid_rate": round(
                    data["packet_level"]["apdu_valid_rate"]
                    - baseline["packet_level"]["apdu_valid_rate"],
                    6,
                ),
                "asdu_valid_rate": round(
                    data["packet_level"]["asdu_valid_rate"]
                    - baseline["packet_level"]["asdu_valid_rate"],
                    6,
                ),
                "overall_check_rate": round(
                    data["pcap_level"]["overall_check_rate"]
                    - baseline["pcap_level"]["overall_check_rate"],
                    6,
                ),
                "elapsed_seconds": round(
                    data["elapsed_seconds"] - baseline["elapsed_seconds"], 3
                ),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[eval] 报告: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
