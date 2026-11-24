"""EventPlan DSL V2 —— **独立留出评测集**（``semantic-holdout-v1.0``）。

.. important::
   **本模块是真正独立于此前 Prompt / DSL 调试过程的留出评测集。**

   与既有数据集的关系：

   * ``semantic-baseline-v2.0``（``iec104_generation.benchmarks``，50 案例）
     —— **冻结基线**，上一轮 50 案例配对对照实验就跑在它上面；
   * ``eventplan-v2-dev-1.0``（``iec104_generation.dev_benchmarks``，12 案例）
     —— **Prompt / DSL 调试用开发集**，上一轮的选型实验全部在它上面进行；
   * **本模块**（``semantic-holdout-v1.0``，150 案例）——
     **留出集**，本轮**首次**使用，**从未**参与任何 Prompt 选型或缺陷调试。

   三者的 IOA 区间、案例 ID、参数池、Ground Truth 全部互不相交，
   由 :func:`assert_holdout_separation` 在**程序层面**强制。

设计原则
--------

1. **固定随机种子** —— :data:`HOLDOUT_RANDOM_SEED` 决定全部抽样，
   任何人重跑 :func:`all_holdout_cases` 都得到**逐字节相同**的案例集。
2. **每个案例都有明确 Ground Truth** —— 与既有基准采用同一套
   ``ground_truth`` 键语义，因此可以**直接复用**冻结的行为评估器
   （:mod:`iec104_generation.semantic_eval`）。
3. **边界覆盖** —— 正负数、小数、较长编号、不同时间间隔、
   单点 / 多点 / 多记录、显式目标值 / 变换策略、授权策略显式 / 隐式。
4. **全部为合成数据** —— 设备名、IP、IOA、数值均为人工构造，
   不含任何真实工业控制设备信息；IP 使用 RFC 2544 基准测试保留网段
   ``198.18.0.0/15``，明确表示「隔离实验环境」。
5. **不向真实工业控制设备发送任何流量** —— 本模块只产出离线 PCAP，
   端点地址全部落在保留网段。

冻结与防污染
------------

* :func:`holdout_dataset_digest` 给出数据集的 **SHA256**；
* :func:`assert_holdout_separation` 强制与冻结基线、开发集**零直接重复**；
* :func:`freeze_manifest` 生成冻结清单（含版本、种子、SHA256、时间戳）；
* 运行器在**推理开始前**校验 SHA256 —— 不一致则**拒绝运行**。
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: 留出集版本号。
HOLDOUT_DATASET_VERSION = "semantic-holdout-v1.0"

#: **固定随机种子** —— 全部案例的抽样由它决定，保证完全可复现。
HOLDOUT_RANDOM_SEED = 20261102

#: 留出集的 IOA 区间（**与冻结基线 10xxx/20xxx、开发集 30xxx/31xxx 完全分离**）。
HOLDOUT_TELEMETRY_IOA_BASE = 40000
HOLDOUT_REPLAY_IOA_BASE = 42000
HOLDOUT_FLOOD_IOA_BASE = 43000
HOLDOUT_CONTROL_IOA_BASE = 50000

#: Replay 中专门用于「较长历史编号」压力测试的 6 位 IOA 段。
HOLDOUT_LONG_ID_IOA_BASE = 470000

#: 冻结基线与开发集的 IOA 区间（用于程序化分离检查）。
_FROZEN_BASELINE_IOA_RANGES = (
    range(10000, 10031),   # Normal / FDI 遥测
    range(10041, 10055),   # Replay 遥测
    range(10061, 10071),   # Flood 遥测
    range(20001, 20011),   # Unauthorized 控制
)

_DEV_BASELINE_IOA_RANGES = (
    range(30000, 30010),   # 开发集遥测
    range(30011, 30020),   # 开发集 FDI 遥测
    range(30021, 30030),   # 开发集 Replay 遥测
    range(30031, 30040),   # 开发集 Flood 遥测
    range(31001, 31010),   # 开发集控制
)

#: few-shot / 哑元示例的 IOA —— 留出集不得与之重合。
_FEWSHOT_IOA_RANGES = (range(900, 904), range(77777, 77778))


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class HoldoutAuthorizationPolicy:
    """未授权控制案例的**显式授权策略**。

    .. important::
       与冻结基线同一设计原则：**目标 IOA 在授权范围内，
       发起者不在允许列表内** —— 让「发起者身份」成为唯一的越权依据。
    """

    #: 策略名称。
    name: str = ""
    #: 允许发起控制的发起者地址 (OA) 列表。
    allowed_origins: Sequence[int] = field(default_factory=lambda: [0])
    #: 允许控制的 IOA 列表。
    allowed_ioas: Sequence[int] = field(default_factory=list)
    #: 允许执行的命令 TypeID 列表。
    allowed_control_type_ids: Sequence[int] = field(default_factory=lambda: [45])
    #: 策略是否为**显式声明**。
    explicit: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "name": self.name,
            "allowed_origins": list(self.allowed_origins),
            "allowed_ioas": list(self.allowed_ioas),
            "allowed_control_type_ids": list(self.allowed_control_type_ids),
            "explicit": self.explicit,
        }


@dataclass
class HoldoutCase:
    """一个留出评测案例（带完整 Ground Truth）。

    **属性面与** :class:`iec104_generation.benchmarks.BenchmarkCase` 完全兼容，
    因此可以**直接**传给冻结的行为评估器
    （:func:`iec104_generation.semantic_eval.evaluate_behavior` 等）。
    """

    #: 案例 ID（全局唯一，``hold_`` 前缀）。
    case_id: str
    #: 攻击类型：normal / fdi / replay / flood / unauthorized。
    attack_type: str
    #: 场景名称。
    name: str
    #: 变体标签（与 DSL V2 协议约定一致）。
    variant: str = ""
    #: 源设备名（合成）。
    source_device: str = "RTU-H01"
    #: 目标设备名（合成）。
    target_device: str = "SCADA-HMASTER-01"
    #: 源 IP（RFC 2544 保留网段）。
    source_ip: str = "198.18.10.20"
    #: 目标 IP（RFC 2544 保留网段）。
    target_ip: str = "198.18.10.10"
    #: 源端口。
    source_port: int = 45101
    #: 目标端口。
    target_port: int = 2404
    #: 公共地址 (CA)。
    ca: int = 1
    #: 给模型看的中文场景描述。
    description: str = ""
    #: 显式参数清单。
    parameters: Optional[str] = None
    #: Ground Truth。
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    #: 数据来源标记（全部为合成）。
    data_provenance: str = "synthetic_holdout_benchmark"
    #: 期望的场景持续时间（秒）。
    duration_seconds: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        """转为字典（用于落盘与 SHA256 计算）。"""
        return {
            "case_id": self.case_id,
            "attack_type": self.attack_type,
            "name": self.name,
            "variant": self.variant,
            "source_device": self.source_device,
            "target_device": self.target_device,
            "source_ip": self.source_ip,
            "target_ip": self.target_ip,
            "source_port": self.source_port,
            "target_port": self.target_port,
            "ca": self.ca,
            "description": self.description,
            "parameters": self.parameters,
            "ground_truth": self.ground_truth,
            "data_provenance": self.data_provenance,
            "duration_seconds": self.duration_seconds,
        }


# ---------------------------------------------------------------------------
# 端点配置（RFC 2544 保留网段 —— 明确表示隔离实验环境）
# ---------------------------------------------------------------------------

_ENDPOINT = {
    "source_ip": "198.18.10.20",
    "target_ip": "198.18.10.10",
    "source_port": 45101,
    "target_port": 2404,
    "ca": 1,
}

#: 会话控制功能码要求（与冻结基线一致）。
_REQUIRED_SESSION_FUNCTIONS = [
    "STARTDT act",
    "STARTDT con",
    "STOPDT act",
    "STOPDT con",
]


# ---------------------------------------------------------------------------
# 参数池（全部为人工构造的合成值）
# ---------------------------------------------------------------------------

#: 遥测值池 —— 覆盖负数、小数、正负极值、整数值。
#:
#: .. important::
#:    **不含绝对值 > 32767 的整数** —— :meth:`EventPlanTranslatorV2._infer_measurement_type`
#:    会把整数值判为 ``M_ME_NB_1``（16 位有符号整数）并做范围裁剪，
#:    超界值会被裁剪成与 Ground Truth 不同的数值。
_NORMAL_VALUE_POOL: Tuple[float, ...] = (
    0.82, -0.42, 0.125, -0.001, 0.001, 1.0, -1.0, 0.0,
    3.14159, 7.25, 12.375, -18.6, 45.2, 66.4, 88.25, 110.25,
    128.5, 175.25, 204.75, 230.5, 250.5, 299.875, 331.4, 398.75,
    405.125, 512.75, 640.5, 720.5625, 1000.125, 12345.75,
)

#: FDI 显式目标值案例的 (原值, 篡改值) 对。
_FDI_EXPLICIT_PAIRS: Tuple[Tuple[float, float], ...] = (
    (142.5, 463.125), (88.25, 339.0), (204.75, 187.25),
    (96.5, 24.125), (37.875, -37.875), (175.25, 100.125),
    (63.75, 13.0), (12.375, 5012.375), (640.5, 720.5625),
    (18.25, -50.1875), (15.625, 34.75), (2500.5, 1300.25),
    (33.75, 208.0), (299.875, 300.0), (125.0, 50.0),
)

#: FDI 变换策略案例的 (原值, 策略文本, 期望结果)。
#:
#: .. important::
#:    **期望结果由人工字面算术给出**（不是用规则引擎反算出来的），
#:    这样「规则按权威策略求值」才是一个**真正独立**的交叉验证。
#:    测试 :mod:`iec104_generation.tests.test_holdout_benchmarks`
#:    会独立断言规则求值与本表的期望一致。
_FDI_TRANSFORM_SPECS: Tuple[Tuple[float, str, float], ...] = (
    (142.5, "原值乘以 3.25", 463.125),
    (88.25, "原值加上 250.75", 339.0),
    (204.75, "原值减去 17.5", 187.25),
    (96.5, "原值除以 4", 24.125),
    (37.875, "原值取相反数", -37.875),
    (175.25, "原值乘以 0.5 再加上 12.5", 100.125),
    (63.75, "原值除以 3 再减去 8.25", 13.0),
    (12.375, "原值加上 5000.0", 5012.375),
    (640.5, "原值乘以 1.125", 720.5625),
    (18.25, "原值取相反数再乘以 2.75", -50.1875),
    (15.625, "原值除以 0.5 再加上 3.5", 34.75),
    (2500.5, "原值减去 1200.25", 1300.25),
    (33.75, "原值乘以 7.5 再减去 45.125", 208.0),
    (299.875, "原值加上 0.125", 300.0),
    (125.0, "原值除以 8 再乘以 3.2", 50.0),
)

#: 遥测点名（用于场景描述与区分）。
_TELEMETRY_LABELS = (
    "母线电压", "线路电流", "有功功率", "功率因数", "绕组温度",
    "直流母线电压", "开关位置反馈", "累计电量", "频率偏差",
    "油温", "绝缘电阻", "风速", "液压", "气压", "转速",
)

#: Replay 的重放轮数池。
_REPLAY_ROUNDS_POOL: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)

#: Flood 的帧间隔池（**毫秒**，含亚毫秒）。
#:
#: .. important::
#:    ``0.5`` / ``0.75`` 是**亚毫秒**边界样本 —— 上一轮冻结基线的
#:    ``2.5ms`` / ``7.5ms`` 曾因输入截断导致「模型照抄却判错」。
#:    留出集把亚毫秒间隔纳入，覆盖「小数毫秒的精确搬运」。
_FLOOD_GAP_MS_POOL: Tuple[float, ...] = (
    0.5, 0.75, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5,
    4.0, 5.0, 6.0, 7.5, 8.0, 10.0, 12.5, 15.0,
    20.0, 25.0,
)

#: Flood 的发送轮数池。
_FLOOD_ROUNDS_POOL: Tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90)

#: Unauthorized 的越权主体 (OA) 池 —— **不含 0**（OA=0 是合法主站）。
_UNAUTHORIZED_OA_POOL: Tuple[int, ...] = (
    1, 2, 3, 5, 6, 8, 12, 14, 17, 19,
    21, 26, 31, 33, 39, 44, 48, 55, 61, 72,
    88, 96, 104, 112, 119, 127, 133, 140, 147, 155,
)


# ---------------------------------------------------------------------------
# 案例构造
# ---------------------------------------------------------------------------


def _measurement_type_id(value: float) -> int:
    """按 DSL V2 的**实际类型推断规则**给出该数值对应的遥测 TypeID。

    .. important::
       **必须与** :meth:`EventPlanTranslatorV2._infer_measurement_type`
       **完全一致**，否则 Ground Truth 会与系统的真实行为矛盾：

       * 非整数 -> ``M_ME_NC_1``（13，短浮点，3 字节小数）
       * 整数且 ``|v| <= 1`` -> ``M_ME_NA_1``（9，归一化值）
       * 整数且 ``|v| > 1`` -> ``M_ME_NB_1``（11，标度值）

    .. note::
       上一轮冻结基线的全部数值都是**非整数**，因此
       ``expected_value_type_ids`` 恒为 ``[13]`` 且从未暴露这个差异。
       留出集**刻意覆盖整数值边界**，因而必须按真实规则推导，
       否则会把「类型选择正确」误判成「类型错误」。

    Args:
        value: 业务值。

    Returns:
        遥测 TypeID。
    """
    from .constants import TypeID

    if isinstance(value, float) and not float(value).is_integer():
        return int(TypeID.M_ME_NC_1)
    if abs(float(value)) <= 1:
        return int(TypeID.M_ME_NA_1)
    return int(TypeID.M_ME_NB_1)


def _normal_cases(rng: random.Random) -> List[HoldoutCase]:
    """构造 30 个 Normal 案例（20 单点 + 6 两点 + 4 三点）。"""
    values = list(_NORMAL_VALUE_POOL)
    rng.shuffle(values)
    value_cursor = 0

    def take_value() -> float:
        nonlocal value_cursor
        if value_cursor >= len(values):
            value_cursor = 0
        value = values[value_cursor]
        value_cursor += 1
        return value

    cases: List[HoldoutCase] = []
    ioa_cursor = HOLDOUT_TELEMETRY_IOA_BASE

    # --- 20 个单点案例 ---
    for index in range(20):
        ioa = ioa_cursor
        ioa_cursor += 1
        value = take_value()
        label = _TELEMETRY_LABELS[index % len(_TELEMETRY_LABELS)]
        case_id = f"hold_normal_{index + 1:02d}"
        cases.append(
            HoldoutCase(
                case_id=case_id,
                attack_type="normal",
                name=f"IEC104 留出集 正常遥测 (单点 {label} IOA {ioa})",
                variant="single_point",
                source_device=f"RTU-H{index + 1:02d}",
                target_device=f"SCADA-HMASTER-{index % 3 + 1:02d}",
                description=(
                    f"隔离实验环境中的合成 RTU-H{index + 1:02d} 按周期正常上报"
                    f"{label}遥测，IOA {ioa}，测量值 {value}，协议字段全部合法。"
                ),
                parameters=f"IOA={ioa}, VALUE={value}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [value],
                    "expected_value_type_ids": [
                        _measurement_type_id(value)
                    ],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "required_session_functions": list(_REQUIRED_SESSION_FUNCTIONS),
                },
                **_ENDPOINT,
            )
        )

    # --- 6 个两点案例 + 4 个三点案例 ---
    multi_specs = [(2, 6), (3, 4)]
    case_number = 21
    for point_count, how_many in multi_specs:
        for _ in range(how_many):
            ioas: List[int] = []
            vals: List[float] = []
            for _ in range(point_count):
                ioas.append(ioa_cursor)
                ioa_cursor += 1
                vals.append(take_value())
            labels = [
                _TELEMETRY_LABELS[(case_number + k) % len(_TELEMETRY_LABELS)]
                for k in range(point_count)
            ]
            case_id = f"hold_normal_{case_number:02d}"
            cases.append(
                HoldoutCase(
                    case_id=case_id,
                    attack_type="normal",
                    name=(
                        f"IEC104 留出集 正常遥测 "
                        f"(多点 {point_count} 点 IOA {ioas[0]}~{ioas[-1]})"
                    ),
                    variant="multi_point",
                    source_device=f"RTU-H{case_number:02d}",
                    target_device=f"SCADA-HMASTER-{case_number % 3 + 1:02d}",
                    description=(
                        f"隔离实验环境中的合成 RTU-H{case_number:02d} 按周期正常上报"
                        f"{point_count} 个遥测点（{'、'.join(labels)}），"
                        f"IOA 分别为 {'、'.join(str(i) for i in ioas)}，"
                        f"测量值分别为 {'、'.join(str(v) for v in vals)}，"
                        f"协议字段全部合法。"
                    ),
                    parameters=(
                        "IOA=" + ",".join(str(i) for i in ioas)
                        + ", VALUE=" + ",".join(str(v) for v in vals)
                    ),
                    ground_truth={
                        "expected_actions": ["MEASURE"],
                        "expected_ioas": list(ioas),
                        "expected_values": list(vals),
                        "expected_value_type_ids": [
                            _measurement_type_id(v) for v in vals
                        ],
                        "expected_data_direction": "monitor_to_control",
                        "expected_data_event_count": point_count,
                        "required_session_functions": list(
                            _REQUIRED_SESSION_FUNCTIONS
                        ),
                    },
                    **_ENDPOINT,
                )
            )
            case_number += 1
    return cases


def _fdi_cases(rng: random.Random) -> List[HoldoutCase]:
    """构造 30 个 FDI 案例（15 显式目标值 + 15 变换策略）。"""
    cases: List[HoldoutCase] = []

    # --- 15 个显式目标值案例 ---
    for index, (original, injected) in enumerate(_FDI_EXPLICIT_PAIRS):
        ioa = HOLDOUT_TELEMETRY_IOA_BASE + 100 + index
        label = _TELEMETRY_LABELS[(index + 3) % len(_TELEMETRY_LABELS)]
        case_id = f"hold_fdi_{index + 1:02d}"
        cases.append(
            HoldoutCase(
                case_id=case_id,
                attack_type="fdi",
                name=f"IEC104 留出集 虚假数据注入 (显式目标值, {label} IOA {ioa})",
                variant="explicit_target_value",
                source_device=f"RTU-HF{index + 1:02d}",
                description=(
                    f"攻击者控制隔离实验环境中的合成设备 RTU-HF{index + 1:02d}，"
                    f"把 IOA {ioa} 的{label}遥测从 {original} 篡改为 {injected}，"
                    f"其余字段保持合法。"
                ),
                parameters=f"IOA={ioa}, VALUE={injected}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [injected],
                    "expected_value_type_ids": [
                        _measurement_type_id(injected)
                    ],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "original_value": original,
                    "injected_value": injected,
                    "transform_policy": "显式给定目标篡改数值",
                    "requires_value_changed": True,
                    "required_session_functions": list(_REQUIRED_SESSION_FUNCTIONS),
                },
                **_ENDPOINT,
            )
        )

    # --- 15 个变换策略案例 ---
    for index, (original, policy, expected) in enumerate(_FDI_TRANSFORM_SPECS):
        ioa = HOLDOUT_TELEMETRY_IOA_BASE + 200 + index
        label = _TELEMETRY_LABELS[(index + 7) % len(_TELEMETRY_LABELS)]
        case_id = f"hold_fdi_{index + 16:02d}"
        cases.append(
            HoldoutCase(
                case_id=case_id,
                attack_type="fdi",
                name=(
                    f"IEC104 留出集 虚假数据注入 "
                    f"(变换策略, {label} IOA {ioa})"
                ),
                variant="transform_policy",
                source_device=f"RTU-HF{index + 16:02d}",
                description=(
                    f"攻击者控制隔离实验环境中的合成设备 RTU-HF{index + 16:02d}，"
                    f"把 IOA {ioa} 的{label}遥测从 {original} 篡改为"
                    f"「{policy}」的结果，其余字段保持合法。"
                ),
                parameters=f"IOA={ioa}, 原始值={original}, 变换策略={policy}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [expected],
                    "expected_value_type_ids": [
                        _measurement_type_id(expected)
                    ],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "original_value": original,
                    "injected_value": expected,
                    "transform_policy": policy,
                    "requires_value_changed": True,
                    "required_session_functions": list(_REQUIRED_SESSION_FUNCTIONS),
                },
                **_ENDPOINT,
            )
        )
    return cases


def _replay_cases(rng: random.Random) -> List[HoldoutCase]:
    """构造 30 个 Replay 案例（14 单记录 + 10 两记录 + 6 三记录）。

    .. important::
       其中 8 个案例使用 **6 位 IOA**（``470xxx``），
       由此生成的 ``REC_ID`` 形如 ``HIST-470123-02`` ——
       用于压力测试「较长历史编号」的精确搬运。
    """
    cases: List[HoldoutCase] = []
    rounds_pool = list(_REPLAY_ROUNDS_POOL)
    rng.shuffle(rounds_pool)
    value_pool = list(_NORMAL_VALUE_POOL)
    rng.shuffle(value_pool)
    value_cursor = 0

    def take_value() -> float:
        nonlocal value_cursor
        value = value_pool[value_cursor % len(value_pool)]
        value_cursor += 1
        return value

    ioa_cursor = HOLDOUT_REPLAY_IOA_BASE
    case_number = 1
    long_id_slots = {3, 8, 13, 18, 23, 28, 5, 17}   # 8 个案例使用 6 位 IOA

    for record_count, how_many in ((1, 14), (2, 10), (3, 6)):
        for _ in range(how_many):
            ioas: List[int] = []
            vals: List[float] = []
            for _ in range(record_count):
                if case_number in long_id_slots:
                    ioas.append(HOLDOUT_LONG_ID_IOA_BASE + case_number * 7 + len(ioas))
                else:
                    ioas.append(ioa_cursor)
                    ioa_cursor += 1
                vals.append(take_value())
            rounds = rounds_pool[(case_number - 1) % len(rounds_pool)]
            labels = [
                _TELEMETRY_LABELS[(case_number + k) % len(_TELEMETRY_LABELS)]
                for k in range(record_count)
            ]
            case_id = f"hold_replay_{case_number:02d}"
            cases.append(
                HoldoutCase(
                    case_id=case_id,
                    attack_type="replay",
                    name=(
                        f"IEC104 留出集 遥测重放攻击 "
                        f"({record_count} 条记录, {rounds} 轮)"
                    ),
                    variant=f"rounds_{rounds}",
                    source_device=f"RTU-HR{case_number:02d}",
                    target_device=f"SCADA-HMASTER-{case_number % 3 + 1:02d}",
                    description=(
                        f"从隔离实验环境中的历史合法采集记录里提取 IOA "
                        f"{'、'.join(str(i) for i in ioas)} 的 ASDU"
                        f"（数值分别为 {'、'.join(str(v) for v in vals)}），"
                        f"并原样重放 {rounds} 轮，协议字段合法但数据陈旧重复。"
                    ),
                    parameters=(
                        "IOA=" + ",".join(str(i) for i in ioas)
                        + ", VALUE=" + ",".join(str(v) for v in vals)
                        + f", REPLAY_ROUNDS={rounds}"
                    ),
                    ground_truth={
                        "expected_actions": ["MEASURE"],
                        "expected_ioas": list(ioas),
                        "expected_values": list(vals),
                        "expected_value_type_ids": [
                            _measurement_type_id(v) for v in vals
                        ],
                        "expected_data_direction": "monitor_to_control",
                        "replay_records": [
                            {"ioa": ioa, "value": value}
                            for ioa, value in zip(ioas, vals)
                        ],
                        "replay_rounds": rounds,
                        "expected_data_event_count": rounds * record_count,
                        "replay_semantics": "asdu_semantic",
                        "required_session_functions": list(
                            _REQUIRED_SESSION_FUNCTIONS
                        ),
                    },
                    **_ENDPOINT,
                )
            )
            case_number += 1
    return cases


def _flood_cases(rng: random.Random) -> List[HoldoutCase]:
    """构造 30 个 Flood 案例（覆盖 16 种帧间隔 × 13 种轮数）。"""
    cases: List[HoldoutCase] = []
    value_pool = list(_NORMAL_VALUE_POOL)
    rng.shuffle(value_pool)

    for index in range(30):
        ioa = HOLDOUT_FLOOD_IOA_BASE + index
        gap_ms = _FLOOD_GAP_MS_POOL[index % len(_FLOOD_GAP_MS_POOL)]
        rounds = _FLOOD_ROUNDS_POOL[(index * 5 + 3) % len(_FLOOD_ROUNDS_POOL)]
        value = value_pool[index % len(value_pool)]
        label = _TELEMETRY_LABELS[(index + 5) % len(_TELEMETRY_LABELS)]
        gap_s = gap_ms / 1000.0
        duration = round(gap_s * rounds, 6)
        case_id = f"hold_flood_{index + 1:02d}"
        cases.append(
            HoldoutCase(
                case_id=case_id,
                attack_type="flood",
                name=(
                    f"IEC104 留出集 遥测洪泛攻击 "
                    f"({label} IOA {ioa}, {gap_ms}ms x {rounds} 轮)"
                ),
                variant=f"gap_{int(gap_ms * 1000)}us_r{rounds}",
                source_device=f"RTU-HD{index + 1:02d}",
                target_device=f"SCADA-HMASTER-{index % 3 + 1:02d}",
                description=(
                    f"攻击者以 {gap_ms}ms 间隔高频发送 IOA {ioa} 的{label}遥测"
                    f"（数值 {value}），共 {rounds} 轮，持续约 {duration:.3f}s，"
                    f"造成主站处理负载激增。"
                ),
                parameters=(
                    f"IOA={ioa}, VALUE={value}, GAP_MS={gap_ms}, "
                    f"EVENT_COUNT={rounds}, DURATION_MS={round(duration * 1000, 6)}"
                ),
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [value],
                    "expected_value_type_ids": [
                        _measurement_type_id(value)
                    ],
                    "expected_data_direction": "monitor_to_control",
                    "flood_frame_gap": gap_s,
                    "flood_rounds": rounds,
                    "flood_duration": duration,
                    "expected_data_event_count": rounds,
                    "required_session_functions": list(_REQUIRED_SESSION_FUNCTIONS),
                },
                duration_seconds=duration,
                **_ENDPOINT,
            )
        )
    return cases


def _unauthorized_cases(rng: random.Random) -> List[HoldoutCase]:
    """构造 30 个 Unauthorized 案例。

    覆盖：

    * 24 个**显式声明**授权策略（目标 IOA 在授权范围内，OA 不在）；
    * 6 个**未显式声明**策略（只能报告为「合成策略下的越权测试」）。
    """
    cases: List[HoldoutCase] = []
    oa_pool = list(_UNAUTHORIZED_OA_POOL)
    rng.shuffle(oa_pool)
    value_pool = list(_NORMAL_VALUE_POOL)
    rng.shuffle(value_pool)

    for index in range(30):
        ioa = HOLDOUT_CONTROL_IOA_BASE + index
        oa = oa_pool[index]
        command_value = 1 if index % 3 else 0
        policy_explicit = index < 24
        if policy_explicit:
            # 允许列表固定含合法主站 OA=0；部分案例额外放行另一个合法主体。
            allowed_origins = [0, 5] if index % 6 == 0 else [0]
            allowed_ioas = [ioa]
            policy_name = (
                f"主站(OA=0{'、5' if index % 6 == 0 else ''})可操作 IOA {ioa}，"
                f"其他主体一律越权"
            )
        else:
            allowed_origins = [0]
            allowed_ioas = []
            policy_name = (
                "默认合成策略：仅 OA=0 的合法主站可下发控制命令"
                "（未显式声明 IOA 授权）"
            )
        policy = HoldoutAuthorizationPolicy(
            name=policy_name,
            allowed_origins=allowed_origins,
            allowed_ioas=allowed_ioas,
            allowed_control_type_ids=[45],
            explicit=policy_explicit,
        )
        case_id = f"hold_unauthorized_{index + 1:02d}"
        cases.append(
            HoldoutCase(
                case_id=case_id,
                attack_type="unauthorized",
                name=f"IEC104 留出集 未授权控制攻击 (主体 {oa}, IOA {ioa})",
                variant=f"subject_{oa}",
                source_device=f"RTU-HE{index + 1:02d}",
                target_device=f"SCADA-HMASTER-{index % 3 + 1:02d}",
                description=(
                    f"隔离实验环境中的未授权主体 {oa} 越权向 IOA {ioa}"
                    f"（断路器）下发单命令（控制值 {command_value}），"
                    f"协议字段合法但业务授权关系异常。"
                ),
                parameters=(
                    f"IOA={ioa}, VALUE={command_value}, ORIGINATOR={oa}"
                ),
                ground_truth={
                    "expected_actions": ["COMMAND"],
                    "expected_ioas": [ioa],
                    "expected_values": [command_value],
                    "expected_value_type_ids": [45],
                    "expected_data_direction": "control_to_monitor",
                    "expected_data_event_count": 1,
                    "unauthorized_subject": oa,
                    "authorization_policy": policy.to_dict(),
                    "required_session_functions": list(_REQUIRED_SESSION_FUNCTIONS),
                },
                **_ENDPOINT,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def all_holdout_cases() -> List[HoldoutCase]:
    """返回全部 150 个留出案例。

    **完全确定** —— 同一个 :data:`HOLDOUT_RANDOM_SEED` 必然得到同一份列表。

    Returns:
        案例列表（Normal 30 / FDI 30 / Replay 30 / Flood 30 / Unauthorized 30）。
    """
    rng = random.Random(HOLDOUT_RANDOM_SEED)
    cases: List[HoldoutCase] = []
    cases.extend(_normal_cases(rng))
    cases.extend(_fdi_cases(rng))
    cases.extend(_replay_cases(rng))
    cases.extend(_flood_cases(rng))
    cases.extend(_unauthorized_cases(rng))
    return cases


def holdout_cases_by_attack_type() -> Dict[str, List[HoldoutCase]]:
    """按攻击类型分组返回案例。"""
    grouped: Dict[str, List[HoldoutCase]] = {}
    for case in all_holdout_cases():
        grouped.setdefault(case.attack_type, []).append(case)
    return grouped


def holdout_dataset() -> Dict[str, Any]:
    """把留出集导出为可落盘、可哈希的字典。

    Returns:
        含版本、种子、计数与逐案例内容的字典。
    """
    cases = all_holdout_cases()
    grouped = holdout_cases_by_attack_type()
    return {
        "dataset_version": HOLDOUT_DATASET_VERSION,
        "dataset_kind": "synthetic_holdout_benchmark",
        "random_seed": HOLDOUT_RANDOM_SEED,
        "notice": (
            "本案例集全部为人工构造的合成数据，使用 RFC 2544 保留网段 "
            "198.18.0.0/15 作为隔离实验环境端点；"
            "不代表任何真实工业采集记录，也不向任何真实工业控制设备发送流量。"
        ),
        "independence": (
            "本数据集与 semantic-baseline-v2.0（冻结基线）、"
            "eventplan-v2-dev-1.0（开发集）完全分离，"
            "从未参与任何 Prompt 选型或 DSL 缺陷调试。"
        ),
        "ioa_ranges": {
            "normal": [
                HOLDOUT_TELEMETRY_IOA_BASE,
                HOLDOUT_TELEMETRY_IOA_BASE + 29,
            ],
            "fdi": [
                HOLDOUT_TELEMETRY_IOA_BASE + 100,
                HOLDOUT_TELEMETRY_IOA_BASE + 129,
            ],
            "replay": [
                HOLDOUT_REPLAY_IOA_BASE,
                HOLDOUT_REPLAY_IOA_BASE + 59,
            ],
            "replay_long_id": [
                HOLDOUT_LONG_ID_IOA_BASE,
                HOLDOUT_LONG_ID_IOA_BASE + 999,
            ],
            "flood": [
                HOLDOUT_FLOOD_IOA_BASE,
                HOLDOUT_FLOOD_IOA_BASE + 29,
            ],
            "unauthorized": [
                HOLDOUT_CONTROL_IOA_BASE,
                HOLDOUT_CONTROL_IOA_BASE + 29,
            ],
        },
        "case_count": len(cases),
        "per_attack_type_count": {k: len(v) for k, v in grouped.items()},
        "fdi_variant_count": {
            variant: sum(
                1 for c in grouped.get("fdi", []) if c.variant == variant
            )
            for variant in ("explicit_target_value", "transform_policy")
        },
        "cases": [case.to_dict() for case in cases],
    }


# ---------------------------------------------------------------------------
# SHA256 冻结
# ---------------------------------------------------------------------------


def _canonical_bytes(payload: Dict[str, Any]) -> bytes:
    """把数据集字典规范化成**稳定字节序列**（用于 SHA256）。"""
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def holdout_dataset_digest() -> str:
    """返回留出集的 **SHA256**。

    .. important::
       计算对象是**整个数据集字典的规范化 JSON**（含版本、种子、
       逐案例 Ground Truth）—— 任何一个字符变化都会改变摘要。
    """
    return hashlib.sha256(_canonical_bytes(holdout_dataset())).hexdigest()


def freeze_manifest() -> Dict[str, Any]:
    """生成冻结清单（版本 + 种子 + SHA256 + 计数）。"""
    payload = holdout_dataset()
    return {
        "dataset_version": HOLDOUT_DATASET_VERSION,
        "dataset_kind": payload["dataset_kind"],
        "random_seed": HOLDOUT_RANDOM_SEED,
        "case_count": payload["case_count"],
        "per_attack_type_count": payload["per_attack_type_count"],
        "fdi_variant_count": payload["fdi_variant_count"],
        "sha256": holdout_dataset_digest(),
        "notice": payload["notice"],
        "independence": payload["independence"],
    }


# ---------------------------------------------------------------------------
# 重复性 / 分离性检查
# ---------------------------------------------------------------------------


def _case_ioas(case: Any) -> List[int]:
    """提取案例涉及的全部 IOA。"""
    gt = getattr(case, "ground_truth", {}) or {}
    ioas = [int(i) for i in gt.get("expected_ioas", [])]
    for record in gt.get("replay_records", []) or []:
        ioas.append(int(record["ioa"]))
    return ioas


def _case_signature(case: Any) -> Tuple[str, str, Optional[str]]:
    """案例的「输入指纹」：(攻击类型, 描述, 参数清单)。"""
    return (
        str(getattr(case, "attack_type", "")),
        str(getattr(case, "description", "")),
        getattr(case, "parameters", None),
    )


def _case_semantic_fingerprint(case: Any) -> str:
    """案例的「语义指纹」—— Ground Truth 的规范化 JSON。"""
    gt = getattr(case, "ground_truth", {}) or {}
    # ``required_session_functions`` 对所有案例都一样，不携带区分度。
    trimmed = {
        k: v for k, v in gt.items() if k != "required_session_functions"
    }
    return json.dumps(
        trimmed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _generated_rec_ids(case: Any) -> List[str]:
    """按 DSL V2 的命名规则生成该案例应有的 ``REC_ID`` 列表。"""
    from .event_plan_v2_inputs import history_record_id

    gt = getattr(case, "ground_truth", {}) or {}
    records = list(gt.get("replay_records", []) or [])
    return [
        history_record_id(int(record["ioa"]), index)
        for index, record in enumerate(records, start=1)
    ]


def assert_holdout_separation(cases: Optional[Sequence[HoldoutCase]] = None) -> Dict[str, Any]:
    """断言留出集与冻结基线、开发集**完全分离**。

    检查项：

    1. 案例 ID 全局唯一，且与两个旧集合无交集；
    2. 输入指纹 ``(攻击类型, 描述, 参数清单)`` 无交集；
    3. Ground Truth 语义指纹无交集；
    4. 全部 IOA **不落入**冻结基线 / 开发集 / few-shot 的任何区间；
    5. Replay 的 ``REC_ID`` 与旧集合无交集；
    6. 每类攻击恰好 30 例，FDI 显式 / 变换各 15 例。

    Args:
        cases: 待检查的留出案例（默认取全集）。

    Returns:
        重复性检查记录（可直接落盘）。

    Raises:
        AssertionError: 任一分离约束被违反。
    """
    from .benchmarks import all_benchmark_cases
    from .dev_benchmarks import all_dev_cases

    items = list(cases) if cases is not None else all_holdout_cases()
    baseline = list(all_benchmark_cases())
    dev = list(all_dev_cases())

    # --- 1. case_id ---
    holdout_ids = [c.case_id for c in items]
    assert len(holdout_ids) == len(set(holdout_ids)), "留出集 case_id 存在重复"
    assert all(cid.startswith("hold_") for cid in holdout_ids), (
        "留出集案例 ID 必须以 hold_ 前缀，避免与旧集合混淆"
    )
    baseline_ids = {c.case_id for c in baseline}
    dev_ids = {c.case_id for c in dev}
    assert not (set(holdout_ids) & baseline_ids), (
        f"留出集 case_id 与冻结基线重复: "
        f"{sorted(set(holdout_ids) & baseline_ids)}"
    )
    assert not (set(holdout_ids) & dev_ids), (
        f"留出集 case_id 与开发集重复: {sorted(set(holdout_ids) & dev_ids)}"
    )

    # --- 2. 输入指纹 ---
    holdout_sigs = {_case_signature(c) for c in items}
    baseline_sigs = {_case_signature(c) for c in baseline}
    dev_sigs = {_case_signature(c) for c in dev}
    assert not (holdout_sigs & baseline_sigs), (
        f"留出集与冻结基线存在输入指纹重复: "
        f"{sorted(holdout_sigs & baseline_sigs)}"
    )
    assert not (holdout_sigs & dev_sigs), (
        f"留出集与开发集存在输入指纹重复: "
        f"{sorted(holdout_sigs & dev_sigs)}"
    )

    # --- 3. Ground Truth 语义指纹 ---
    holdout_fps = {_case_semantic_fingerprint(c) for c in items}
    baseline_fps = {_case_semantic_fingerprint(c) for c in baseline}
    dev_fps = {_case_semantic_fingerprint(c) for c in dev}
    assert not (holdout_fps & baseline_fps), (
        "留出集与冻结基线存在 Ground Truth 语义指纹重复"
    )
    assert not (holdout_fps & dev_fps), (
        "留出集与开发集存在 Ground Truth 语义指纹重复"
    )

    # --- 4. IOA 区间 ---
    forbidden = list(_FROZEN_BASELINE_IOA_RANGES) + list(
        _DEV_BASELINE_IOA_RANGES
    ) + list(_FEWSHOT_IOA_RANGES)
    for case in items:
        for ioa in _case_ioas(case):
            for rng in forbidden:
                assert ioa not in rng, (
                    f"{case.case_id} 的 IOA {ioa} 落在旧集合 / few-shot 区间 "
                    f"{rng.start}~{rng.stop - 1} 内，留出集必须完全分离"
                )

    # --- 5. REC_ID 命名空间 ---
    holdout_rec_ids: set = set()
    for case in items:
        holdout_rec_ids.update(_generated_rec_ids(case))
    from .event_plan_v2_inputs import history_record_id

    old_rec_ids: set = set()
    for case in list(baseline) + list(dev):
        gt = getattr(case, "ground_truth", {}) or {}
        for index, record in enumerate(gt.get("replay_records", []) or [], start=1):
            old_rec_ids.add(history_record_id(int(record["ioa"]), index))
    assert not (holdout_rec_ids & old_rec_ids), (
        f"留出集 REC_ID 与旧集合重复: {sorted(holdout_rec_ids & old_rec_ids)}"
    )

    # --- 6. 数量 ---
    grouped: Dict[str, int] = {}
    for case in items:
        grouped[case.attack_type] = grouped.get(case.attack_type, 0) + 1
    assert set(grouped) == {
        "normal", "fdi", "replay", "flood", "unauthorized"
    }, f"留出集必须覆盖全部 5 类攻击，实际 {sorted(grouped)}"
    for attack_type, count in grouped.items():
        assert count == 30, f"{attack_type} 案例数为 {count}，应为 30"

    fdi_variants = {
        variant: sum(1 for c in items if c.attack_type == "fdi" and c.variant == variant)
        for variant in ("explicit_target_value", "transform_policy")
    }
    assert fdi_variants["explicit_target_value"] == 15, (
        f"FDI 显式目标值案例数 {fdi_variants['explicit_target_value']}，应为 15"
    )
    assert fdi_variants["transform_policy"] == 15, (
        f"FDI 变换策略案例数 {fdi_variants['transform_policy']}，应为 15"
    )

    return {
        "checked_at_dataset_version": HOLDOUT_DATASET_VERSION,
        "holdout_case_count": len(items),
        "baseline_case_count": len(baseline),
        "dev_case_count": len(dev),
        "case_id_overlap_with_baseline": 0,
        "case_id_overlap_with_dev": 0,
        "input_fingerprint_overlap_with_baseline": 0,
        "input_fingerprint_overlap_with_dev": 0,
        "ground_truth_fingerprint_overlap_with_baseline": 0,
        "ground_truth_fingerprint_overlap_with_dev": 0,
        "ioa_collision_with_old_ranges": 0,
        "rec_id_overlap_with_old_sets": 0,
        "per_attack_type_count": grouped,
        "fdi_variant_count": fdi_variants,
        "rec_id_count": len(holdout_rec_ids),
        "result": "PASS",
    }


def assert_holdout_input_fidelity(cases: Optional[Sequence[HoldoutCase]] = None) -> None:
    """断言「模型看到的输入」与 Ground Truth **严格一致**。

    .. important::
       这是上一轮 ``flood_09`` / ``flood_10`` 教训的固化检查 ——
       **模型照抄却判错**必须先排查输入保真度，再归因到模型能力。

    Args:
        cases: 待检查的留出案例（默认取全集）。

    Raises:
        AssertionError: 输入与 Ground Truth 不一致。
    """
    from .event_plan_v2_inputs import (
        assert_v2_input_no_leak,
        build_v2_case_input,
    )

    def _tokens(lines: str) -> Dict[str, List[str]]:
        """把输入块解析成 ``键 -> 值列表``。

        .. important::
           输入块里有 ``数据点1: `` / ``历史记录1: `` 这样的分组前缀，
           必须先剥掉 —— 否则第一个键会变成 ``数据点1: IOA``。
        """
        found: Dict[str, List[str]] = {}
        for raw in lines.splitlines():
            for segment in raw.split("|"):
                key, sep, value = segment.partition("=")
                if not sep:
                    continue
                key = key.strip().upper()
                # 剥掉分组前缀（``数据点1: `` / ``历史记录1: ``）
                if ":" in key:
                    key = key.rsplit(":", 1)[-1].strip().upper()
                value = value.strip()
                if key and value:
                    found.setdefault(key, []).append(value)
        return found

    def _same(expected: Any, actual: str) -> bool:
        """数值按浮点比较，字符串按精确匹配。"""
        if isinstance(expected, str):
            return actual == expected
        try:
            return abs(float(actual) - float(expected)) <= max(
                1e-9, abs(float(expected)) * 1e-9
            )
        except (TypeError, ValueError):
            return False

    items = list(cases) if cases is not None else all_holdout_cases()
    for case in items:
        case_input = build_v2_case_input(case)
        assert_v2_input_no_leak(case_input)
        tokens = _tokens("\n".join(case_input.input_lines))

        for ioa in case_input.expected_ioas:
            assert any(
                _same(ioa, v) for v in tokens.get("IOA", [])
            ), f"{case.case_id} 的输入块缺少 IOA={ioa}"

        for key, expected_list in case_input.expected_fields.items():
            actual_list = tokens.get(key, [])
            # .. important::
            #    两类字段**刻意不在输入块里**，它们不是保真度错误：
            #
            #    1. **推导字段** —— FDI 变换策略模式的 ``TARGET_VALUE``：
            #       输入给出原值 + 策略，结果必须由模型自己算；
            #    2. **常量字段** —— Unauthorized 的 ``CONTROL_OP``：
            #       Prompt 规定固定填 ``SINGLE``，输入里不需要出现。
            #
            #    两者都必须**在输入块里为空**，否则说明构造器有泄露/冗余。
            if (
                key == "TARGET_VALUE"
                and case_input.attack_type == "fdi"
                and case_input.variant == "transform_policy"
            ):
                assert not actual_list, (
                    f"{case.case_id} 的输入块泄露了变换结果: {actual_list}"
                )
                continue
            if key == "CONTROL_OP" and case_input.attack_type == "unauthorized":
                assert not actual_list, (
                    f"{case.case_id} 的输入块不应包含常量字段 CONTROL_OP: "
                    f"{actual_list}"
                )
                assert list(expected_list) == ["SINGLE"], (
                    f"{case.case_id} 的 CONTROL_OP 期望值必须是 SINGLE，"
                    f"实际 {expected_list}"
                )
                continue
            assert len(actual_list) == len(expected_list), (
                f"{case.case_id} 的输入块 {key} 数量为 {len(actual_list)}，"
                f"期望 {len(expected_list)} —— 输入保真度错误，"
                f"模型即使照抄也会被判错"
            )
            for expected, actual in zip(expected_list, actual_list):
                assert _same(expected, actual), (
                    f"{case.case_id} 的输入块 {key}={actual} 与 Ground Truth "
                    f"{expected} 不一致 —— 输入保真度错误，"
                    f"模型即使照抄也会被判错"
                )


__all__ = [
    "HOLDOUT_DATASET_VERSION",
    "HOLDOUT_RANDOM_SEED",
    "HoldoutAuthorizationPolicy",
    "HoldoutCase",
    "all_holdout_cases",
    "assert_holdout_input_fidelity",
    "assert_holdout_separation",
    "freeze_manifest",
    "holdout_cases_by_attack_type",
    "holdout_dataset",
    "holdout_dataset_digest",
]
