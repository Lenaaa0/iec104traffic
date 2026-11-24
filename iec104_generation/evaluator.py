"""IEC104 流量的批量评估器。

对多个 PCAP / 多条流进行批量评估，输出：

* 单个数据包检查结果（由 :mod:`iec104_generation.flow_validator` 提供）；
* 单条 Flow 检查结果；
* 批量 PCAP 评估结果；
* 总体合规率统计；
* 失败原因及具体报文位置。

.. important::
   **协议合法型攻击**与**协议异常型攻击**分开评估。

   * 协议合法型（``protocol_valid``）—— 协议字段全部合法，攻击性体现在
     语义层面（重放、洪泛等）。这类流量**应当**达到高合规率。
   * 协议异常型（``protocol_invalid``）—— 故意包含越界 / 非法字段。
     这类流量**本来就应当**被判为不合规；校验器**不得**为了让它"通过"
     而自动修复非法字段。

   因此，汇总统计会把两类分开呈现，不做混合平均。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .flow_validator import FlowReport, FlowValidator
from .pcap_writer import read_pcap, split_flows
from .schema import AttackCategory, AttackScenario


@dataclass
class ScenarioEvaluation:
    """单个场景的评估结果。"""

    #: 场景名。
    name: str
    #: 场景分类。
    category: str
    #: 数据来源标记（fixture / model）。
    provenance: str = "fixture"
    #: 流级报告。
    flow: Optional[FlowReport] = None
    #: 评估时使用的 PCAP 路径。
    pcap_path: Optional[str] = None
    #: 评估时使用的场景 JSON 路径。
    scenario_path: Optional[str] = None

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "name": self.name,
            "category": self.category,
            "provenance": self.provenance,
            "pcap_path": self.pcap_path,
            "scenario_path": self.scenario_path,
            "overall_rate": self.flow.overall_rate if self.flow else 0.0,
            "rates": self.flow.rates if self.flow else {},
            "counts": (
                {k: {"passed": p, "total": t} for k, (p, t) in self.flow.counts.items()}
                if self.flow
                else {}
            ),
            "flow_issues": [i.to_dict() for i in self.flow.flow_issues] if self.flow else [],
            "packet_issues": (
                [
                    issue.to_dict()
                    for pkt in self.flow.packets
                    for issue in pkt.issues
                ]
                if self.flow
                else []
            ),
        }


@dataclass
class BatchEvaluation:
    """批量评估结果。"""

    #: 所有场景的评估结果。
    scenarios: List[ScenarioEvaluation] = field(default_factory=list)
    #: 评估的 PCAP 根目录（若有）。
    pcap_root: Optional[str] = None

    def _by_category(self, category: AttackCategory) -> List[ScenarioEvaluation]:
        """按分类筛选场景。"""
        return [s for s in self.scenarios if s.category == category.value]

    @property
    def valid_attacks(self) -> List[ScenarioEvaluation]:
        """协议合法型攻击的评估结果。"""
        return self._by_category(AttackCategory.PROTOCOL_VALID)

    @property
    def invalid_attacks(self) -> List[ScenarioEvaluation]:
        """协议异常型攻击的评估结果。"""
        return self._by_category(AttackCategory.PROTOCOL_INVALID)

    @staticmethod
    def _aggregate(items: Sequence[ScenarioEvaluation]) -> Dict:
        """把多个场景的检查点合并统计。"""
        totals: Dict[str, List[int]] = {}
        for item in items:
            if not item.flow:
                continue
            for dim, (passed, total) in item.flow.counts.items():
                slot = totals.setdefault(dim, [0, 0])
                slot[0] += passed
                slot[1] += total
        total_pass = sum(p for p, _ in totals.values())
        total_all = sum(t for _, t in totals.values())
        return {
            "scenario_count": len(items),
            "rates": {
                dim: (p / t if t else 0.0) for dim, (p, t) in totals.items()
            },
            "counts": {dim: {"passed": p, "total": t} for dim, (p, t) in totals.items()},
            "overall_rate": (total_pass / total_all) if total_all else 0.0,
        }

    def summary(self) -> Dict:
        """生成汇总报告。"""
        valid = self.valid_attacks
        invalid = self.invalid_attacks
        return {
            "total_scenarios": len(self.scenarios),
            "pcap_root": self.pcap_root,
            "protocol_valid": self._aggregate(valid),
            "protocol_invalid": self._aggregate(invalid),
            "all": self._aggregate(self.scenarios),
            "note": (
                "协议合法型攻击的合规率应当高（协议字段全部合法，攻击性体现在语义层）；"
                "协议异常型攻击的合规率应当低（故意包含非法字段），"
                "校验器不会自动修复非法字段。两类分开统计，不做混合平均。"
            ),
            "scenarios": [s.to_dict() for s in self.scenarios],
        }

    def save(self, path: Path) -> Path:
        """把汇总报告写入 JSON 文件。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fin:
            json.dump(self.summary(), fin, ensure_ascii=False, indent=2)
            fin.write("\n")
        return path


class Evaluator:
    """IEC104 流量评估器。"""

    def __init__(self, validator: Optional[FlowValidator] = None) -> None:
        """初始化评估器。"""
        self.validator = validator or FlowValidator()

    def evaluate_packets(self, packets: Sequence[object], flow_index: int = 0) -> FlowReport:
        """评估一组包（视为一条流）。"""
        return self.validator.validate_flow(packets, flow_index)

    def evaluate_pcap(self, pcap_path: Path) -> List[FlowReport]:
        """评估一个 PCAP 文件中的所有流。

        使用**双向五元组**划分流（与 TrafficLLM 原生实现不同，后者
        的 ``flow bytes`` 分支完全不分流）。
        """
        packets = read_pcap(pcap_path)
        flows = split_flows(packets)
        reports = []
        for idx, flow_packets in enumerate(flows.values()):
            reports.append(self.validator.validate_flow(flow_packets, idx))
        return reports

    def evaluate_scenario(
        self,
        scenario: AttackScenario,
        packets: Optional[Sequence[object]] = None,
        pcap_path: Optional[Path] = None,
        scenario_path: Optional[Path] = None,
    ) -> ScenarioEvaluation:
        """评估一个场景。

        Args:
            scenario: 场景定义。
            packets: 已构造的包（若不提供则从 ``pcap_path`` 读取）。
            pcap_path: PCAP 路径。
            scenario_path: 场景 JSON 路径（用于报告溯源）。
        """
        if packets is None and pcap_path is not None:
            packets = read_pcap(pcap_path)
        report = self.validator.validate_flow(packets or [], 0, scenario=scenario)
        return ScenarioEvaluation(
            name=scenario.name,
            category=scenario.category.value,
            provenance=scenario.provenance,
            flow=report,
            pcap_path=str(pcap_path) if pcap_path else None,
            scenario_path=str(scenario_path) if scenario_path else None,
        )

    def evaluate_batch(
        self,
        items: Sequence["ScenarioEvaluation"],
        pcap_root: Optional[Path] = None,
    ) -> BatchEvaluation:
        """汇总多个场景的评估结果。"""
        return BatchEvaluation(
            scenarios=list(items), pcap_root=str(pcap_root) if pcap_root else None
        )