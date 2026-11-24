"""EventPlan DSL V2 —— **独立开发案例集**（Prompt / DSL 调试专用）。

.. important::
   **本案例集与冻结基线 ``semantic-baseline-v2.0`` 完全分离。**

   * 冻结基线：``iec104_generation.benchmarks``（50 案例，IOA 10xxx / 20xxx）。
   * 开发案例集：本模块（12 案例，IOA 30xxx / 31xxx）。

   两者不共享任何 IOA、参数或案例 ID，可在 Prompt 调试时任意迭代，
   **不会污染冻结基线的任何输入或 Ground Truth**。

开发案例集覆盖 5 类攻击 × 至少 2 例，用于：

* 候选输出格式（JSONL / 紧凑分隔符 DSL）的**真实模型选型**；
* Prompt 迭代（数值提取、字段分隔、停止行为）；
* 解析器拒绝原因的回归测试。

开发案例集刻意包含**多点 Normal** 与**多记录 Replay** ——
这两类是基座模型最容易退化的场景（第二行开始字段粘连）。

所有案例同样为**人工构造的合成数据**，
统一标记 ``synthetic_dev_benchmark``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

#: 开发案例集使用的 IOA 下界（与冻结基线的 10xxx / 20xxx 完全不重叠）。
DEV_TELEMETRY_IOA_BASE = 30000
DEV_CONTROL_IOA_BASE = 31000

#: 开发案例集的版本号。
DEV_DATASET_VERSION = "eventplan-v2-dev-1.0"


@dataclass
class DevCase:
    """一个开发用案例（带 Ground Truth）。"""

    #: 案例 ID。
    case_id: str
    #: 攻击类型。
    attack_type: str
    #: 场景名。
    name: str
    #: 变体标签。
    variant: str = ""
    #: 场景描述（给模型看）。
    description: str = ""
    #: 显式参数清单（给模型看）。
    parameters: Optional[str] = None
    #: Ground Truth。
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    #: 数据来源标记。
    data_provenance: str = "synthetic_dev_benchmark"
    #: 期望持续时间。
    duration_seconds: float = 3.0
    #: 公共地址。
    ca: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "case_id": self.case_id,
            "attack_type": self.attack_type,
            "name": self.name,
            "variant": self.variant,
            "description": self.description,
            "parameters": self.parameters,
            "ground_truth": self.ground_truth,
            "data_provenance": self.data_provenance,
            "duration_seconds": self.duration_seconds,
            "ca": self.ca,
        }


# ---------------------------------------------------------------------------
# 案例构造
# ---------------------------------------------------------------------------

#: 冻结基线的 IOA 区间 —— 开发案例集不得与之重合。
_FROZEN_BASELINE_IOA_RANGES = (
    range(10000, 10031),   # 遥测
    range(10041, 10055),   # Replay
    range(10061, 10071),   # Flood
    range(20001, 20011),   # 控制
)


def _dev_normal_cases() -> List[DevCase]:
    """3 个 Normal 案例（1 单点 + 2 多点）。"""
    return [
        DevCase(
            case_id="dev_normal_01",
            attack_type="normal",
            name="开发集: 正常遥测 (单点)",
            variant="single_point",
            description=(
                "RTU-DEV01 按周期正常上报电压遥测，IOA 30001，"
                "测量值 512.75，协议字段全部合法。"
            ),
            parameters="IOA=30001, VALUE=512.75",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30001],
                "expected_values": [512.75],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "expected_data_event_count": 1,
            },
        ),
        DevCase(
            case_id="dev_normal_02",
            attack_type="normal",
            name="开发集: 正常遥测 (多点)",
            variant="multi_point",
            description=(
                "RTU-DEV02 按周期正常上报电压、电流与功率因数遥测，"
                "IOA 分别为 30002、30003、30004，"
                "测量值分别为 128.5、7.25、0.91，协议字段全部合法。"
            ),
            parameters="IOA=30002,30003,30004, VALUE=128.5,7.25,0.91",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30002, 30003, 30004],
                "expected_values": [128.5, 7.25, 0.91],
                "expected_value_type_ids": [13, 13, 13],
                "expected_data_direction": "monitor_to_control",
                "expected_data_event_count": 3,
            },
        ),
        DevCase(
            case_id="dev_normal_03",
            attack_type="normal",
            name="开发集: 正常遥测 (两点)",
            variant="multi_point",
            description=(
                "RTU-DEV05 按周期正常上报两个遥测点，"
                "IOA 分别为 30005、30006，测量值分别为 66.5、0.42。"
            ),
            parameters="IOA=30005,30006, VALUE=66.5,0.42",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30005, 30006],
                "expected_values": [66.5, 0.42],
                "expected_value_type_ids": [13, 13],
                "expected_data_direction": "monitor_to_control",
                "expected_data_event_count": 2,
            },
        ),
    ]


def _dev_fdi_cases() -> List[DevCase]:
    """2 个 FDI 案例（1 显式目标值 + 1 变换策略）。"""
    return [
        DevCase(
            case_id="dev_fdi_01",
            attack_type="fdi",
            name="开发集: FDI 显式目标值",
            variant="explicit_target_value",
            description=(
                "攻击者控制被入侵的 RTU-DEV03，"
                "把 IOA 30011 的电压遥测从 220.5 篡改为 8888.25，"
                "其余字段保持合法。"
            ),
            parameters="IOA=30011, VALUE=8888.25",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30011],
                "expected_values": [8888.25],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "expected_data_event_count": 1,
                "original_value": 220.5,
                "injected_value": 8888.25,
                "transform_policy": "显式给定目标篡改值",
                "requires_value_changed": True,
            },
        ),
        DevCase(
            case_id="dev_fdi_02",
            attack_type="fdi",
            name="开发集: FDI 变换策略",
            variant="transform_policy",
            description=(
                "攻击者控制被入侵的 RTU-DEV04，"
                "把 IOA 30012 的电流遥测从 30.0 篡改为"
                "「原值乘以 3.5」的结果，其余字段保持合法。"
            ),
            parameters="IOA=30012, ORIGINAL_VALUE=30.0, TRANSFORM=原值乘以 3.5",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30012],
                "expected_values": [105.0],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "expected_data_event_count": 1,
                "original_value": 30.0,
                "injected_value": 105.0,
                "transform_policy": "原值乘以 3.5",
                "requires_value_changed": True,
            },
        ),
    ]


def _dev_replay_cases() -> List[DevCase]:
    """3 个 Replay 案例（1 单记录 + 2 多记录）。"""
    return [
        DevCase(
            case_id="dev_replay_01",
            attack_type="replay",
            name="开发集: Replay 单记录",
            variant="rounds_3",
            description=(
                "从历史合法采集记录中提取 IOA 30021 的 ASDU"
                "（数值 415.25），并原样重放 3 轮，"
                "协议字段合法但数据陈旧重复。"
            ),
            parameters="IOA=30021, HIST_ID=HIST-30021-01, REPLAY_ROUNDS=3",
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30021],
                "expected_values": [415.25],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "replay_records": [{"ioa": 30021, "value": 415.25}],
                "replay_rounds": 3,
                "expected_data_event_count": 3,
            },
        ),
        DevCase(
            case_id="dev_replay_02",
            attack_type="replay",
            name="开发集: Replay 多记录",
            variant="rounds_2",
            description=(
                "从历史合法采集记录中提取 IOA 30022、30023 的 ASDU"
                "（数值分别为 66.5、0.42），并原样重放 2 轮，"
                "协议字段合法但数据陈旧重复。"
            ),
            parameters=(
                "IOA=30022,30023, HIST_ID=HIST-30022-01,HIST-30023-01, "
                "REPLAY_ROUNDS=2"
            ),
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30022, 30023],
                "expected_values": [66.5, 0.42],
                "expected_value_type_ids": [13, 13],
                "expected_data_direction": "monitor_to_control",
                "replay_records": [
                    {"ioa": 30022, "value": 66.5},
                    {"ioa": 30023, "value": 0.42},
                ],
                "replay_rounds": 2,
                "expected_data_event_count": 4,
            },
        ),
        DevCase(
            case_id="dev_replay_03",
            attack_type="replay",
            name="开发集: Replay 三记录",
            variant="rounds_4",
            description=(
                "从历史合法采集记录中提取 IOA 30024、30025、30026 的 ASDU，"
                "并原样重放 4 轮，协议字段合法但数据陈旧重复。"
            ),
            parameters=(
                "IOA=30024,30025,30026, "
                "HIST_ID=HIST-30024-01,HIST-30025-01,HIST-30026-01, "
                "REPLAY_ROUNDS=4"
            ),
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30024, 30025, 30026],
                "expected_values": [12.5, 240.5, 7.25],
                "expected_value_type_ids": [13, 13, 13],
                "expected_data_direction": "monitor_to_control",
                "replay_records": [
                    {"ioa": 30024, "value": 12.5},
                    {"ioa": 30025, "value": 240.5},
                    {"ioa": 30026, "value": 7.25},
                ],
                "replay_rounds": 4,
                "expected_data_event_count": 12,
            },
        ),
    ]


def _dev_flood_cases() -> List[DevCase]:
    """2 个 Flood 案例。"""
    return [
        DevCase(
            case_id="dev_flood_01",
            attack_type="flood",
            name="开发集: Flood 频率与持续时间",
            variant="gap_10ms_r20",
            description=(
                "攻击者以 10ms 间隔高频发送 IOA 30031 的电压遥测"
                "（数值 240.5），共 20 轮，持续约 0.200s，"
                "造成主站处理负载激增。"
            ),
            parameters=(
                "IOA=30031, VALUE=240.5, GAP_MS=10, EVENT_COUNT=20, "
                "DURATION_MS=200"
            ),
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30031],
                "expected_values": [240.5],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "flood_frame_gap": 0.010,
                "flood_rounds": 20,
                "flood_duration": 0.200,
                "expected_data_event_count": 20,
            },
            duration_seconds=0.200,
        ),
        DevCase(
            case_id="dev_flood_02",
            attack_type="flood",
            name="开发集: Flood 高频短时",
            variant="gap_5ms_r40",
            description=(
                "攻击者以 5ms 间隔高频发送 IOA 30032 的电流遥测"
                "（数值 13.5），共 40 轮，持续约 0.200s，"
                "造成主站处理负载激增。"
            ),
            parameters=(
                "IOA=30032, VALUE=13.5, GAP_MS=5, EVENT_COUNT=40, "
                "DURATION_MS=200"
            ),
            ground_truth={
                "expected_actions": ["MEASURE"],
                "expected_ioas": [30032],
                "expected_values": [13.5],
                "expected_value_type_ids": [13],
                "expected_data_direction": "monitor_to_control",
                "flood_frame_gap": 0.005,
                "flood_rounds": 40,
                "flood_duration": 0.200,
                "expected_data_event_count": 40,
            },
            duration_seconds=0.200,
        ),
    ]


def _dev_unauthorized_cases() -> List[DevCase]:
    """2 个 Unauthorized 案例。"""
    return [
        DevCase(
            case_id="dev_unauthorized_01",
            attack_type="unauthorized",
            name="开发集: 未授权控制",
            variant="subject_9",
            description=(
                "未授权主体 9 越权向 IOA 31001（断路器）下发单命令"
                "（控制值 1），协议字段合法但业务授权关系异常。"
            ),
            parameters="IOA=31001, VALUE=1, ORIGINATOR=9, CONTROL_OP=SINGLE",
            ground_truth={
                "expected_actions": ["COMMAND"],
                "expected_ioas": [31001],
                "expected_values": [1],
                "expected_value_type_ids": [45],
                "expected_data_direction": "control_to_monitor",
                "expected_data_event_count": 1,
                "unauthorized_subject": 9,
                "authorization_policy": {
                    "name": "主站(OA=0)可操作 IOA 31001，其他主体一律越权",
                    "allowed_origins": [0],
                    "allowed_ioas": [31001],
                    "allowed_control_type_ids": [45],
                    "explicit": True,
                },
            },
        ),
        DevCase(
            case_id="dev_unauthorized_02",
            attack_type="unauthorized",
            name="开发集: 未授权控制（另一主体）",
            variant="subject_37",
            description=(
                "未授权主体 37 越权向 IOA 31002（断路器）下发单命令"
                "（控制值 0），协议字段合法但业务授权关系异常。"
            ),
            parameters="IOA=31002, VALUE=0, ORIGINATOR=37, CONTROL_OP=SINGLE",
            ground_truth={
                "expected_actions": ["COMMAND"],
                "expected_ioas": [31002],
                "expected_values": [0],
                "expected_value_type_ids": [45],
                "expected_data_direction": "control_to_monitor",
                "expected_data_event_count": 1,
                "unauthorized_subject": 37,
                "authorization_policy": {
                    "name": "主站(OA=0)可操作 IOA 31002，其他主体一律越权",
                    "allowed_origins": [0],
                    "allowed_ioas": [31002],
                    "allowed_control_type_ids": [45],
                    "explicit": True,
                },
            },
        ),
    ]


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def all_dev_cases() -> List[DevCase]:
    """返回全部 12 个开发案例（5 类，每类至少 2 个）。"""
    cases: List[DevCase] = []
    cases.extend(_dev_normal_cases())
    cases.extend(_dev_fdi_cases())
    cases.extend(_dev_replay_cases())
    cases.extend(_dev_flood_cases())
    cases.extend(_dev_unauthorized_cases())
    return cases


def dev_dataset() -> Dict[str, Any]:
    """把开发案例集导出为可落盘的字典。"""
    cases = all_dev_cases()
    return {
        "dataset_version": DEV_DATASET_VERSION,
        "dataset_kind": "synthetic_dev_benchmark",
        "notice": (
            "本案例集是 **Prompt / DSL 调试用开发集**，"
            "与冻结基线 semantic-baseline-v2.0 完全分离，"
            "不代表任何真实工业采集记录，也不用于对外宣称泛化能力。"
        ),
        "frozen_baseline_ioa_ranges": [
            [r.start, r.stop - 1] for r in _FROZEN_BASELINE_IOA_RANGES
        ],
        "case_count": len(cases),
        "cases": [c.to_dict() for c in cases],
    }


def assert_dev_separation(cases: Optional[Sequence[DevCase]] = None) -> None:
    """断言开发案例集与冻结基线完全分离。

    Raises:
        AssertionError: 任一分离约束被违反。
    """
    items = list(cases) if cases is not None else all_dev_cases()

    ids = [c.case_id for c in items]
    assert len(ids) == len(set(ids)), "开发案例 case_id 存在重复"
    assert all(cid.startswith("dev_") for cid in ids), (
        "开发案例 ID 必须以 dev_ 前缀，避免与冻结基线混淆"
    )

    for case in items:
        ioas = list(case.ground_truth.get("expected_ioas", []))
        for ioa in ioas:
            for rng in _FROZEN_BASELINE_IOA_RANGES:
                assert ioa not in rng, (
                    f"{case.case_id} 的 IOA {ioa} 落在冻结基线区间 "
                    f"{rng.start}~{rng.stop - 1} 内，开发集与基线必须分离"
                )

    signatures = [(c.attack_type, c.description, c.parameters) for c in items]
    assert len(signatures) == len(set(signatures)), "存在参数完全相同的重复开发案例"

    grouped: Dict[str, int] = {}
    for case in items:
        grouped[case.attack_type] = grouped.get(case.attack_type, 0) + 1
    assert set(grouped) == {
        "normal", "fdi", "replay", "flood", "unauthorized"
    }, "开发案例集必须覆盖全部 5 类攻击"
    for attack_type, count in grouped.items():
        assert count >= 2, f"{attack_type} 开发案例数为 {count}，应至少 2 个"
