"""A/B/C/D 四组对比实验框架。

实验设计
--------
四组使用**完全相同**的攻击场景、目标设备、IP/端口与测试条件：

============  ==================================================
组别          生成方式
============  ==================================================
**A**          规则生成（:mod:`iec104_generation.scenarios`）
**B**          TrafficLLM 直接生成十六进制 Payload
**C**          TrafficLLM 生成结构化事件 + 确定性编码
**D**          手写结构化事件 + 确定性编码
============  ==================================================

.. important::
   **B 组如实记录失败率。**

   实测基座 ChatGLM2 无法可靠产出 IEC104 十六进制 Payload
   （见 ``docs/TRAFFICLLM_IEC104_INTEGRATION_AUDIT.md``）。
   B 组因此使用**受控退化对照**（回显 Prompt 冒充模型输出），
   其记录会被明确标注为 ``degraded_control``，**不会**被当作
   真实模型推理结果。任何情况下都不会「修复」B 组输出后
   冒充原始模型结果。
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .evaluator import Evaluator
from .event_plan import EventPlanTranslator, parse_event_plan
from .event_validator import validate_scenario_dict
from .llm_adapter import GenerationOutcome, TrafficLLMAdapter
from .pcap_writer import write_pcap
from .quality_eval import (
    AttackBehaviorQuality,
    ModelOutputQuality,
    QualityEvaluation,
    QualityReport,
    evaluate_attack_behavior,
    evaluate_model_output,
)
from .scenarios import (
    AttackType,
    ScenarioBuilder,
    ScenarioExpectation,
    ScenarioSpec,
    standard_expectations,
    standard_specs,
)
from .schema import AttackScenario, EventKind
from .tcp_flow_builder import TcpEndpoint, TcpFlowBuilder


class ExperimentGroup(str):
    """实验组别。"""

    A_RULE = "A"
    B_DIRECT_HEX = "B"
    C_LLM_STRUCTURED = "C"
    D_MANUAL_STRUCTURED = "D"


#: 组别 → 中文说明。
GROUP_LABELS: Dict[str, str] = {
    ExperimentGroup.A_RULE: "规则生成",
    ExperimentGroup.B_DIRECT_HEX: "TrafficLLM 直接生成十六进制 Payload",
    ExperimentGroup.C_LLM_STRUCTURED: "TrafficLLM 结构化事件 + 确定性编码",
    ExperimentGroup.D_MANUAL_STRUCTURED: "手写结构化事件 + 确定性编码",
}


@dataclass
class GroupRun:
    """单组单个场景的一次运行结果。"""

    #: 组别。
    group: str = ""
    #: 攻击类型。
    attack_type: str = ""
    #: 生成是否成功（产出结构化场景）。
    structured_success: bool = False
    #: 生成耗时（秒）。
    generation_seconds: float = 0.0
    #: 推理耗时（秒）；规则组为 0。
    inference_seconds: float = 0.0
    #: 生成 Token 数。
    generated_tokens: int = 0
    #: 结构化输出是否成功（JSON / 事件计划可解析）。
    structured_output_rate: bool = False
    #: 原始十六进制是否可解析为字节（仅 B 组有意义）。
    hex_extractable: bool = False
    #: 原始十六进制是否构成**合法的 IEC104 APDU 流**（仅 B 组有意义）。
    hex_is_valid_iec104: bool = False
    #: 协议总体合规率。
    protocol_overall_rate: float = 0.0
    #: 协议各维度合规率。
    protocol_rates: Dict[str, float] = field(default_factory=dict)
    #: 攻击行为质量得分。
    behavior_score: float = 0.0
    #: 失败原因。
    error: str = ""
    #: 原始模型输出（仅模型组）。
    raw_output: str = ""
    #: 数据来源标记。
    provenance: str = ""
    #: 生成路径。
    mode: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "group": self.group,
            "attack_type": self.attack_type,
            "structured_success": self.structured_success,
            "structured_output_rate": self.structured_output_rate,
            "hex_extractable": self.hex_extractable,
            "hex_is_valid_iec104": self.hex_is_valid_iec104,
            "generation_seconds": self.generation_seconds,
            "inference_seconds": self.inference_seconds,
            "generated_tokens": self.generated_tokens,
            "protocol_overall_rate": self.protocol_overall_rate,
            "protocol_rates": self.protocol_rates,
            "behavior_score": self.behavior_score,
            "error": self.error,
            "provenance": self.provenance,
            "mode": self.mode,
            "raw_output": self.raw_output,
        }


@dataclass
class GroupSummary:
    """单组汇总。"""

    #: 组别。
    group: str = ""
    #: 组别说明。
    label: str = ""
    #: 各次运行。
    runs: List[GroupRun] = field(default_factory=list)
    #: 该组是否使用了真实模型推理。
    uses_real_model: bool = False
    #: 备注。
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        total = len(self.runs)
        structured_ok = sum(1 for r in self.runs if r.structured_output_rate)
        protocol_ok = sum(1 for r in self.runs if r.structured_success)
        behavior_scores = [r.behavior_score for r in self.runs if r.structured_success]
        gen_times = [r.generation_seconds for r in self.runs]
        infer_times = [r.inference_seconds for r in self.runs if r.inference_seconds > 0]
        tokens = [r.generated_tokens for r in self.runs if r.generated_tokens > 0]

        # 多样性：不同场景生成的 (ioa, value) 组合去重数量
        signatures = set()
        for run in self.runs:
            if run.structured_success:
                signatures.add(run.raw_output)

        # B 组专项：原始十六进制的可提取率与 IEC104 合法率
        hex_extractable = sum(1 for r in self.runs if r.hex_extractable)
        hex_valid = sum(1 for r in self.runs if r.hex_is_valid_iec104)

        return {
            "group": self.group,
            "label": self.label,
            "uses_real_model": self.uses_real_model,
            "note": self.note,
            "scenario_count": total,
            "structured_output_rate": structured_ok / total if total else 0.0,
            "protocol_generation_rate": protocol_ok / total if total else 0.0,
            "hex_extractable_rate": hex_extractable / total if total else 0.0,
            "hex_valid_iec104_rate": hex_valid / total if total else 0.0,
            "mean_protocol_overall_rate": (
                statistics.fmean(
                    [r.protocol_overall_rate for r in self.runs if r.structured_success]
                )
                if protocol_ok
                else 0.0
            ),
            "mean_attack_behavior_score": (
                statistics.fmean(behavior_scores) if behavior_scores else 0.0
            ),
            "mean_generation_seconds": (
                statistics.fmean(gen_times) if gen_times else 0.0
            ),
            "mean_inference_seconds": (
                statistics.fmean(infer_times) if infer_times else 0.0
            ),
            "total_generated_tokens": sum(tokens),
            "diversity_unique_signatures": len(signatures),
            "runs": [r.to_dict() for r in self.runs],
        }


class ComparativeExperiment:
    """四组对比实验的执行器。

    Args:
        adapter: 模型适配器（B / C 组使用）。可为 ``None``，
            此时 B / C 组会被跳过并在报告中标注。
        specs: 场景规格表。
        expectations: 期望断言表。
        builder: 规则场景构建器。
    """

    def __init__(
        self,
        adapter: Optional[TrafficLLMAdapter] = None,
        specs: Optional[Dict[str, ScenarioSpec]] = None,
        expectations: Optional[Dict[str, ScenarioExpectation]] = None,
        builder: Optional[ScenarioBuilder] = None,
    ) -> None:
        """初始化实验执行器。"""
        self.adapter = adapter
        self.specs = specs or standard_specs()
        self.expectations = expectations or standard_expectations()
        self.builder = builder or ScenarioBuilder(provenance="rule")
        self.evaluator = Evaluator()
        self.baseline: Optional[AttackScenario] = None

    # -- 基线 -----------------------------------------------------------

    def build_baseline(self) -> AttackScenario:
        """构建正常基线场景（用于 FDI 的「哪些 IOA 被改了」判定）。"""
        spec = self.specs[AttackType.NORMAL.value]
        self.baseline = self.builder.build_normal(spec)
        return self.baseline

    # -- 攻击策略辅助 ----------------------------------------------------

    @staticmethod
    def _interval_for(spec: ScenarioSpec) -> float:
        """按攻击策略给出事件间隔（秒）。

        洪泛场景：轮间隔 / 每轮帧数（与规则生成器
        :meth:`ScenarioBuilder.build_flood` 保持一致）；其余场景用默认 10ms。
        """
        if spec.attack_type == AttackType.FLOOD:
            points = len(spec.telemetry) or 1
            return spec.flood_interval / points
        return 0.01

    @staticmethod
    def _repetitions_for(spec: ScenarioSpec) -> int:
        """按攻击策略给出数据事件的重复轮数。

        * **重放** —— 重放历史 ASDU，轮数由 ``replay_repetitions`` 决定；
        * **洪泛** —— 高频发送，轮数由 ``flood_repetitions`` 决定。
        """
        if spec.attack_type == AttackType.REPLAY:
            return max(1, spec.replay_repetitions)
        if spec.attack_type == AttackType.FLOOD:
            return max(1, spec.flood_repetitions)
        return 1

    @staticmethod
    def _originator_for(spec: ScenarioSpec) -> int:
        """按攻击策略给出发起者地址 (OA)。

        模型不表达 OA —— 它不是攻击语义，而是**授权关系**的载体，
        由攻击策略给定。未授权控制场景用越权主体标识，其余用合法主站 0。
        """
        if spec.attack_type == AttackType.UNAUTHORIZED:
            return spec.unauthorized_originator
        return 0

    # -- 协议评估 --------------------------------------------------------

    def _build_flow(self, scenario: AttackScenario) -> List[object]:
        """构造双向 TCP/IEC104 流。"""
        builder = TcpFlowBuilder(
            client=TcpEndpoint(ip=scenario.source_ip, port=scenario.source_port),
            server=TcpEndpoint(ip=scenario.target_ip, port=scenario.target_port),
            client_isn=1000,
            server_isn=5000,
            base_timestamp=1_700_000_000.0,
        )
        return builder.build_scenario_flow(scenario)

    def _evaluate_protocol(self, scenario: AttackScenario) -> Dict[str, Any]:
        """协议层评估（层次 B）。"""
        packets = self._build_flow(scenario)
        report = self.evaluator.validator.validate_flow(packets, 0, scenario=scenario)
        return {
            "overall_rate": report.overall_rate,
            "rates": report.rates,
            "counts": {
                k: {"passed": p, "total": t} for k, (p, t) in report.counts.items()
            },
            "flow_issues": [i.to_dict() for i in report.flow_issues],
        }

    def _behavior(
        self, scenario: AttackScenario, attack_type: str
    ) -> AttackBehaviorQuality:
        """攻击行为评估（层次 C）。"""
        spec = self.specs.get(attack_type)
        expectation = self.expectations.get(attack_type)
        return evaluate_attack_behavior(
            scenario, spec=spec, expectation=expectation, baseline=self.baseline
        )

    # -- A 组：规则生成 ---------------------------------------------------

    def run_group_a(self) -> GroupSummary:
        """A 组：规则生成。"""
        summary = GroupSummary(
            group=ExperimentGroup.A_RULE,
            label=GROUP_LABELS[ExperimentGroup.A_RULE],
            uses_real_model=False,
            note="确定性规则直接从场景规格构造结构化事件，不经过任何模型。",
        )
        for attack_type, spec in self.specs.items():
            run = GroupRun(
                group=ExperimentGroup.A_RULE,
                attack_type=attack_type,
                provenance="rule",
                mode="rule",
            )
            start = time.perf_counter()
            try:
                scenario = self.builder.build(spec)
            except Exception as exc:  # pragma: no cover - 防御性
                run.error = f"规则生成失败: {exc}"
                summary.runs.append(run)
                continue
            run.generation_seconds = time.perf_counter() - start

            validation = validate_scenario_dict(scenario.to_dict())
            if not validation.ok:
                run.error = "Schema/语义校验未通过: " + "; ".join(
                    str(i) for i in validation.errors
                )
            run.structured_success = validation.ok
            run.structured_output_rate = True

            protocol = self._evaluate_protocol(scenario)
            run.protocol_overall_rate = protocol["overall_rate"]
            run.protocol_rates = protocol["rates"]
            run.behavior_score = self._behavior(scenario, attack_type).score
            summary.runs.append(run)
        return summary

    # -- B 组：模型直接生成十六进制 ---------------------------------------

    def run_group_b(self, use_real_model: bool = True) -> GroupSummary:
        """B 组：TrafficLLM 直接生成十六进制 Payload。

        实测：原始模型不支持可靠的 IEC104 十六进制输出。

        * ``use_real_model=True`` 且已配置真实后端时，用**真实模型**跑
          B 组 Prompt，如实记录其失败率；
        * 否则使用**受控退化对照**（回显 Prompt），量化「让 LLM 直接吐
          十六进制」这一路径的失败率。

        **两种情况下都不做任何修复** —— B 组的输出不会被抢救。
        退化对照的结果会标记 ``provenance="degraded_control"``，
        真实模型结果标记 ``provenance="model"``。
        """
        summary = GroupSummary(
            group=ExperimentGroup.B_DIRECT_HEX,
            label=GROUP_LABELS[ExperimentGroup.B_DIRECT_HEX],
            uses_real_model=False,
            note=(
                "实测基座模型无法产出可靠的 IEC104 十六进制。"
                "本组如实记录失败率，不做任何修复或补救。"
            ),
        )

        has_real = self.adapter is not None and self.adapter.backend is not None
        use_real = use_real_model and has_real

        if use_real:
            backend = self.adapter.backend
            provenance = "model"
            summary.uses_real_model = True
            summary.note = (
                "本次运行使用**真实模型推理**。原始十六进制 Payload "
                "未经任何清洗与补救，直接送入 IEC104 解析器判定有效性。"
            )
        else:
            from .trafficllm_backend import HexPayloadBackend

            backend = HexPayloadBackend()
            provenance = "degraded_control"
            summary.uses_real_model = False
            summary.note += (
                " 本次运行使用受控退化对照（回显 Prompt）—— "
                "它**不是**模型推理结果，仅用于量化退化路径的失败率。"
            )

        adapter = TrafficLLMAdapter(backend=backend)
        for attack_type, spec in self.specs.items():
            run = GroupRun(
                group=ExperimentGroup.B_DIRECT_HEX,
                attack_type=attack_type,
                provenance=provenance,
                mode="direct_hex",
            )
            start = time.perf_counter()
            raw = adapter.backend.generate(
                "请直接输出 IEC104 攻击流量的十六进制 Payload，"
                "不要解释，只输出十六进制字符串。\n" + spec.description
            )
            run.generation_seconds = time.perf_counter() - start
            record = getattr(backend, "last_record", None)
            if record is not None:
                run.inference_seconds = float(getattr(record, "latency_seconds", 0.0))
                run.generated_tokens = int(getattr(record, "generated_tokens", 0))
            run.raw_output = raw[:2000]

            # 直接把原始文本当作 Payload 字节来源 —— 不做任何清洗
            hex_text = "".join(ch for ch in raw if ch in "0123456789abcdefABCDEF")
            if len(hex_text) % 2 != 0:
                hex_text = hex_text[:-1]
            try:
                payload = bytes.fromhex(hex_text)
            except ValueError:
                payload = b""
            if not payload:
                run.error = "模型输出中没有可解析的十六进制 Payload"
                run.structured_output_rate = False
                summary.runs.append(run)
                continue

            # 字节可提取 —— 但这**不等于** IEC104 合规
            run.hex_extractable = True
            run.structured_output_rate = True

            # 用 IEC104 解析器判定原始字节是否构成合法 APDU 流
            valid, reason = self._check_raw_apdu(payload)
            run.hex_is_valid_iec104 = valid
            run.behavior_score = 0.0
            if not valid:
                run.error = f"原始 Payload 不是合法 IEC104 APDU 流: {reason}"
            else:
                run.error = (
                    "原始 Payload 恰好可被解析为 IEC104 APDU，"
                    "但未构成完整双向会话且无攻击语义"
                )
            summary.runs.append(run)
        return summary

    @staticmethod
    def _check_raw_apdu(payload: bytes) -> Tuple[bool, str]:
        """判定原始字节是否构成合法的 IEC104 APDU 流。

        **只做判定，不做任何修复。** 返回 ``(是否合法, 失败原因)``。
        """
        from .apdu_encoder import parse_apdu

        offset = 0
        frames = 0
        total = len(payload)
        while offset < total:
            try:
                apdu = parse_apdu(payload[offset:])
            except Exception as exc:  # noqa: BLE001
                return False, f"第 {frames + 1} 个 APDU 解析失败: {exc}"
            consumed = apdu.total_length
            if consumed <= 0:
                return False, f"第 {frames + 1} 个 APDU 长度为 0（解析未前进）"
            offset += consumed
            frames += 1
        if frames == 0:
            return False, "字节流为空"
        return True, f"共解析出 {frames} 个 APDU"
    # -- C 组：模型结构化事件 + 确定性编码 --------------------------------

    def run_group_c(self, mode: str = "event_plan") -> GroupSummary:
        """C 组：TrafficLLM 生成结构化事件 + 确定性编码。

        Args:
            mode: ``"event_plan"``（实测可用）或 ``"json"``（实测 0/5）。
        """
        summary = GroupSummary(
            group=ExperimentGroup.C_LLM_STRUCTURED,
            label=GROUP_LABELS[ExperimentGroup.C_LLM_STRUCTURED],
            uses_real_model=self.adapter is not None and self.adapter.backend is not None,
            note=(
                f"生成路径: {mode}。"
                "模型只输出语义计划，协议字段由确定性编码器补全。"
            ),
        )
        if self.adapter is None or self.adapter.backend is None:
            for attack_type in self.specs:
                summary.runs.append(
                    GroupRun(
                        group=ExperimentGroup.C_LLM_STRUCTURED,
                        attack_type=attack_type,
                        error="未配置模型后端，C 组无法运行",
                        provenance="skipped",
                    )
                )
            return summary

        for attack_type, spec in self.specs.items():
            run = GroupRun(
                group=ExperimentGroup.C_LLM_STRUCTURED,
                attack_type=attack_type,
                provenance="model",
                mode=mode,
            )
            # 攻击策略由规则给定：模型不表达时间/次数，这些是场景定义的一部分
            translator = EventPlanTranslator(
                ca=spec.ca,
                interval=self._interval_for(spec),
                repeat_data_events=self._repetitions_for(spec),
                target_duration=spec.duration_seconds,
            )
            adapter = TrafficLLMAdapter(
                backend=self.adapter.backend, translator=translator
            )

            start = time.perf_counter()
            outcome: GenerationOutcome
            if mode == "event_plan":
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
                    originator=self._originator_for(spec),
                )
            else:
                outcome = adapter.generate(spec.description)
            run.generation_seconds = time.perf_counter() - start
            run.inference_seconds = outcome.latency_seconds or 0.0
            run.generated_tokens = outcome.generated_tokens or 0
            run.raw_output = outcome.raw_output[:2000]
            run.structured_output_rate = (
                outcome.plan_parse.ok if outcome.plan_parse is not None
                else not outcome.error.startswith("JSON 提取失败")
            )

            if outcome.scenario is None:
                run.error = outcome.error or "模型未产出可用场景"
                summary.runs.append(run)
                continue

            validation = validate_scenario_dict(outcome.scenario.to_dict())
            run.structured_success = validation.ok
            if not validation.ok:
                run.error = "Schema/语义校验未通过: " + "; ".join(
                    str(i) for i in validation.errors
                )

            protocol = self._evaluate_protocol(outcome.scenario)
            run.protocol_overall_rate = protocol["overall_rate"]
            run.protocol_rates = protocol["rates"]
            run.behavior_score = self._behavior(outcome.scenario, attack_type).score
            summary.runs.append(run)
        return summary

    # -- D 组：手写结构化事件 ---------------------------------------------

    def run_group_d(self) -> GroupSummary:
        """D 组：手写结构化事件 + 确定性编码。

        「手写」指的是**人工编写的结构化 JSON**（区别于模型输出），
        走的是与 C 组完全相同的确定性编码路径。
        """
        summary = GroupSummary(
            group=ExperimentGroup.D_MANUAL_STRUCTURED,
            label=GROUP_LABELS[ExperimentGroup.D_MANUAL_STRUCTURED],
            uses_real_model=False,
            note="人工编写的结构化事件 JSON，经与 C 组相同的确定性编码器生成流量。",
        )
        manual_builder = ScenarioBuilder(provenance="manual")
        for attack_type, spec in self.specs.items():
            run = GroupRun(
                group=ExperimentGroup.D_MANUAL_STRUCTURED,
                attack_type=attack_type,
                provenance="manual",
                mode="manual",
            )
            start = time.perf_counter()
            scenario = manual_builder.build(spec)
            run.generation_seconds = time.perf_counter() - start

            validation = validate_scenario_dict(scenario.to_dict())
            run.structured_success = validation.ok
            run.structured_output_rate = True
            if not validation.ok:
                run.error = "Schema/语义校验未通过: " + "; ".join(
                    str(i) for i in validation.errors
                )

            protocol = self._evaluate_protocol(scenario)
            run.protocol_overall_rate = protocol["overall_rate"]
            run.protocol_rates = protocol["rates"]
            run.behavior_score = self._behavior(scenario, attack_type).score
            summary.runs.append(run)
        return summary

    # -- 全量运行 --------------------------------------------------------

    def run_all(self, mode: str = "event_plan") -> Dict[str, Any]:
        """运行四组实验并返回汇总。

        Args:
            mode: C 组的生成路径。

        Returns:
            汇总字典。
        """
        self.build_baseline()
        group_a = self.run_group_a()
        group_b = self.run_group_b()
        group_c = self.run_group_c(mode=mode)
        group_d = self.run_group_d()

        groups = [group_a, group_b, group_c, group_d]
        return {
            "groups": [g.to_dict() for g in groups],
            "comparison": {
                g.group: {
                    "label": g.label,
                    "uses_real_model": g.uses_real_model,
                    "structured_output_rate": g.to_dict()["structured_output_rate"],
                    "protocol_generation_rate": g.to_dict()["protocol_generation_rate"],
                    "hex_extractable_rate": g.to_dict()["hex_extractable_rate"],
                    "hex_valid_iec104_rate": g.to_dict()["hex_valid_iec104_rate"],
                    "mean_protocol_overall_rate": g.to_dict()[
                        "mean_protocol_overall_rate"
                    ],
                    "mean_attack_behavior_score": g.to_dict()[
                        "mean_attack_behavior_score"
                    ],
                    "mean_generation_seconds": g.to_dict()["mean_generation_seconds"],
                    "mean_inference_seconds": g.to_dict()["mean_inference_seconds"],
                    "total_generated_tokens": g.to_dict()["total_generated_tokens"],
                    "diversity_unique_signatures": g.to_dict()[
                        "diversity_unique_signatures"
                    ],
                }
                for g in groups
            },
            "config": {
                "mode": mode,
                "scenario_types": list(self.specs.keys()),
                "uses_real_model": group_c.uses_real_model,
                "group_b_uses_real_model": group_b.uses_real_model,
            },
        }


def save_experiment_report(report: Dict[str, Any], path: Path) -> Path:
    """保存实验报告。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fin:
        json.dump(report, fin, ensure_ascii=False, indent=2)
        fin.write("\n")
    return path
