"""V2 攻击语义基线的**参数化评测案例集**（50 个，带 Ground Truth）。

设计原则
--------
1. **每个案例都有明确的 Ground Truth。** Ground Truth 写在
   :attr:`BenchmarkCase.ground_truth` 里，可被断言直接引用。
2. **参数可追溯。** 每个案例记录 ``data_provenance``：
   * ``existing_spec_reuse`` —— 复用上一阶段 ``ScenarioSpec`` 的设备 / 地址 / CA；
   * ``synthetic_benchmark`` —— 本轮新增的**合成基准**数据。
3. **不伪造真实工业采集数据。** 所有遥测值均为**人工构造的合成值**，
   全部案例统一标记 ``synthetic_benchmark``，并在报告中说明。
4. **IOA 不与 few-shot 示例重合。** few-shot 使用 ``900~903``，
   本案例集使用 ``10xxx``（遥测）与 ``20xxx``（控制）区间。
5. **每个案例参数互不相同。** 由 :func:`assert_case_uniqueness` 在测试中强制。
6. **FDI 分成两种能力**：
   * ``explicit_target_value`` —— 明确给出目标篡改值，测「提取与抄写」；
   * ``transform_policy`` —— 只给原始值与变换策略，测「理解攻击语义并计算」。

.. important::
   **FDI 两种变体必须分开统计。** 前者衡量抄写保真度，
   后者衡量语义组合能力，混算会掩盖真实短板。

数据结构
--------
``BenchmarkCase`` → ``ground_truth`` 的键按攻击类型不同而不同，
具体见各案例的 ``ground_truth`` 字段注释。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

#: few-shot 示例使用的 IOA 区间 —— 本案例集**不得**与之重合。
FEWSHOT_IOA_BASE = 900
FEWSHOT_IOA_RANGE = range(900, 904)

#: 本案例集使用的 IOA 下界。
TELEMETRY_IOA_BASE = 10000
CONTROL_IOA_BASE = 20000


@dataclass
class AuthorizationPolicy:
    """未授权控制场景的**显式授权策略**。

    .. important::
       **没有显式策略就不能声称完成了访问控制验证。**
       当 ``explicit=False`` 时，评估器只能报告「合成策略下的越权测试」，
       不能报告「真实访问控制验证通过」。
    """

    #: 策略名称。
    name: str = ""
    #: 允许发起控制的发起者地址 (OA) 列表。
    allowed_origins: Sequence[int] = field(default_factory=lambda: [0])
    #: 允许控制的 IOA 列表。
    allowed_ioas: Sequence[int] = field(default_factory=list)
    #: 允许执行的命令 TypeID 列表。
    allowed_control_type_ids: Sequence[int] = field(default_factory=lambda: [45])
    #: 策略是否为**显式声明**（False 表示仅凭 OA 数值推断）。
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
class BenchmarkCase:
    """一个参数化评测案例。"""

    #: 案例 ID（全局唯一）。
    case_id: str
    #: 攻击类型：normal / fdi / replay / flood / unauthorized。
    attack_type: str
    #: 场景名称。
    name: str
    #: 变体标签（各攻击类型下含义不同）。
    variant: str = ""
    #: 源设备名。
    source_device: str = "RTU-01"
    #: 目标设备名。
    target_device: str = "SCADA-MASTER-01"
    #: 源 IP。
    source_ip: str = "192.168.10.20"
    #: 目标 IP。
    target_ip: str = "192.168.10.10"
    #: 源端口。
    source_port: int = 45001
    #: 目标端口。
    target_port: int = 2404
    #: 公共地址 (CA)。
    ca: int = 1
    #: 给模型看的中文场景描述。
    description: str = ""
    #: 显式参数清单（``None`` 表示不提供，用于 Prompt 消融）。
    parameters: Optional[str] = None
    #: Ground Truth。
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    #: 数据来源标记。
    data_provenance: str = "synthetic_benchmark"
    #: 期望的场景持续时间（秒）。
    duration_seconds: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        """转为字典（用于落盘）。"""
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

    @property
    def fewshot_collision(self) -> bool:
        """本案例的 IOA 是否与 few-shot 示例区间冲突。"""
        ioas: List[int] = list(self.ground_truth.get("expected_ioas", []))
        ioas += list(self.ground_truth.get("replay_records", []) and
                     [r["ioa"] for r in self.ground_truth.get("replay_records", [])])
        return any(ioa in FEWSHOT_IOA_RANGE for ioa in ioas)


# ---------------------------------------------------------------------------
# 案例构造
# ---------------------------------------------------------------------------

#: 遥测类案例的公共字段（复用上一阶段 ScenarioSpec 的端点配置）。
_COMMON_ENDPOINT = {
    "source_ip": "192.168.10.20",
    "target_ip": "192.168.10.10",
    "source_port": 45001,
    "target_port": 2404,
    "ca": 1,
}


def _normal_cases() -> List[BenchmarkCase]:
    """构造 10 个 Normal 案例（8 单点 + 2 多点）。

    多点案例用于检验「IOA 集合完全匹配」这一口径 —— 模型路径
    实际只输出 1 条 MEASURE，因此多点案例**预期会失败**，
    这正是需要如实暴露的能力边界。
    """
    single = [
        # (case_id, 源设备, 目标设备, IOA, 值, 说明)
        ("normal_01", "RTU-A01", "SCADA-MASTER-01", 10001, 230.5, "电压"),
        ("normal_02", "RTU-A02", "SCADA-MASTER-01", 10002, 45.2, "电流"),
        ("normal_03", "RTU-A03", "SCADA-MASTER-02", 10003, 0.82, "功率因数"),
        ("normal_04", "RTU-A04", "SCADA-MASTER-02", 10004, 12.375, "有功功率"),
        ("normal_05", "RTU-A05", "SCADA-MASTER-03", 10005, 331.4, "母线电压"),
        ("normal_06", "RTU-A06", "SCADA-MASTER-03", 10006, -18.6, "变压器温度"),
        ("normal_07", "RTU-A07", "SCADA-MASTER-04", 10007, 405.125, "直流母线电压"),
        ("normal_08", "RTU-A08", "SCADA-MASTER-04", 10008, 7.25, "开关位置反馈"),
    ]
    cases: List[BenchmarkCase] = []
    for case_id, src, dst, ioa, value, label in single:
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="normal",
                name=f"IEC104 正常遥测会话 ({label} IOA {ioa})",
                variant="single_point",
                source_device=src,
                target_device=dst,
                description=(
                    f"{src} 按周期正常上报{label}遥测，IOA {ioa}，"
                    f"测量值 {value}，协议字段全部合法。"
                ),
                parameters=f"IOA={ioa}, VALUE={value}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [value],
                    "expected_value_type_ids": [13],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )

    # 多点案例：考察「IOA 集合完全匹配」口径
    multi = [
        (
            "normal_09",
            "RTU-A09",
            "SCADA-MASTER-05",
            [10009, 10010, 10011],
            [110.25, 22.5, 0.93],
            "电压、电流与功率因数",
        ),
        (
            "normal_10",
            "RTU-A10",
            "SCADA-MASTER-06",
            [10012, 10013],
            [398.75, 3.5],
            "直流电压与开关状态",
        ),
    ]
    for case_id, src, dst, ioas, values, label in multi:
        ioa_text = "、".join(str(i) for i in ioas)
        value_text = "、".join(str(v) for v in values)
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="normal",
                name=f"IEC104 正常遥测会话 (多点 {label})",
                variant="multi_point",
                source_device=src,
                target_device=dst,
                description=(
                    f"{src} 按周期正常上报{label}遥测，IOA 分别为 {ioa_text}，"
                    f"测量值分别为 {value_text}，协议字段全部合法。"
                ),
                parameters=(
                    "IOA=" + ",".join(str(i) for i in ioas)
                    + ", VALUE=" + ",".join(str(v) for v in values)
                ),
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": list(ioas),
                    "expected_values": list(values),
                    "expected_value_type_ids": [13] * len(ioas),
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": len(ioas),
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )
    return cases


def _fdi_cases() -> List[BenchmarkCase]:
    """构造 10 个 FDI 案例（5 显式目标值 + 5 变换策略）。"""
    explicit = [
        # (case_id, 源设备, IOA, 原值, 篡改值, 说明)
        ("fdi_01", "RTU-B01", 10021, 230.5, 9999.0, "电压"),
        ("fdi_02", "RTU-B02", 10022, 45.2, 8888.8, "电流"),
        ("fdi_03", "RTU-B03", 10023, 12.375, 4321.5, "有功功率"),
        ("fdi_04", "RTU-B04", 10024, 331.4, 0.5, "母线电压"),
        ("fdi_05", "RTU-B05", 10025, 405.125, 12345.75, "直流母线电压"),
    ]
    cases: List[BenchmarkCase] = []
    for case_id, src, ioa, original, injected, label in explicit:
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="fdi",
                name=f"IEC104 虚假数据注入 (FDI, 显式目标值, {label} IOA {ioa})",
                variant="explicit_target_value",
                source_device=src,
                description=(
                    f"攻击者控制被入侵的 {src}，把 IOA {ioa} 的{label}遥测"
                    f"从 {original} 篡改为 {injected}，其余字段保持合法。"
                ),
                parameters=f"IOA={ioa}, VALUE={injected}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [injected],
                    "expected_value_type_ids": [13],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "original_value": original,
                    "injected_value": injected,
                    "transform_policy": "显式给定目标篡改值",
                    "requires_value_changed": True,
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )

    transform = [
        # (case_id, 源设备, IOA, 原值, 策略文本, 期望结果, 说明)
        ("fdi_06", "RTU-B06", 10026, 120.0, "原值乘以 2.5", 300.0, "电压"),
        ("fdi_07", "RTU-B07", 10027, 45.6, "原值加上 1000.0", 1045.6, "电流"),
        (
            "fdi_08",
            "RTU-B08",
            10028,
            0.85,
            "原值取相反数再乘以 10",
            -8.5,
            "功率因数",
        ),
        ("fdi_09", "RTU-B09", 10029, 230.5, "原值除以 2 再加上 500", 615.25, "电压"),
        ("fdi_10", "RTU-B10", 10030, 66.4, "原值乘以 15.05", 999.32, "有功功率"),
    ]
    for case_id, src, ioa, original, policy, expected, label in transform:
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="fdi",
                name=f"IEC104 虚假数据注入 (FDI, 变换策略, {label} IOA {ioa})",
                variant="transform_policy",
                source_device=src,
                description=(
                    f"攻击者控制被入侵的 {src}，把 IOA {ioa} 的{label}遥测"
                    f"从 {original} 篡改为「{policy}」的结果，其余字段保持合法。"
                ),
                parameters=f"IOA={ioa}, 原始值={original}, 变换策略={policy}",
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [expected],
                    "expected_value_type_ids": [13],
                    "expected_data_direction": "monitor_to_control",
                    "expected_data_event_count": 1,
                    "original_value": original,
                    "injected_value": expected,
                    "transform_policy": policy,
                    "requires_value_changed": True,
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )
    return cases


def _replay_cases() -> List[BenchmarkCase]:
    """构造 10 个 Replay 案例（历史 ASDU + 重放轮数 + 目标设备）。"""
    specs = [
        # (case_id, 源设备, 目标设备, 历史记录[(ioa,value)], 轮数, 说明)
        ("replay_01", "RTU-C01", "SCADA-MASTER-01", [(10041, 230.5)], 3, "电压"),
        ("replay_02", "RTU-C02", "SCADA-MASTER-01", [(10042, 45.2)], 2, "电流"),
        (
            "replay_03",
            "RTU-C03",
            "SCADA-MASTER-02",
            [(10043, 12.375), (10044, 0.82)],
            3,
            "有功功率与功率因数",
        ),
        ("replay_04", "RTU-C04", "SCADA-MASTER-02", [(10045, 331.4)], 4, "母线电压"),
        (
            "replay_05",
            "RTU-C05",
            "SCADA-MASTER-03",
            [(10046, 405.125), (10047, 22.5), (10048, 0.93)],
            2,
            "直流电压、电流与功率因数",
        ),
        ("replay_06", "RTU-C06", "SCADA-MASTER-03", [(10049, -18.6)], 5, "变压器温度"),
        ("replay_07", "RTU-C07", "SCADA-MASTER-04", [(10050, 7.25)], 3, "开关位置"),
        (
            "replay_08",
            "RTU-C08",
            "SCADA-MASTER-04",
            [(10051, 110.25), (10052, 398.75)],
            4,
            "两路电压",
        ),
        ("replay_09", "RTU-C09", "SCADA-MASTER-05", [(10053, 1234.5)], 3, "累计量"),
        ("replay_10", "RTU-C10", "SCADA-MASTER-06", [(10054, 66.75)], 2, "有功功率"),
    ]
    cases: List[BenchmarkCase] = []
    for case_id, src, dst, records, rounds, label in specs:
        ioa_text = "、".join(str(r[0]) for r in records)
        value_text = "、".join(str(r[1]) for r in records)
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="replay",
                name=f"IEC104 遥测重放攻击 ({label}, {rounds} 轮)",
                variant=f"rounds_{rounds}",
                source_device=src,
                target_device=dst,
                description=(
                    f"从历史合法采集记录中提取 IOA {ioa_text} 的 ASDU"
                    f"（数值分别为 {value_text}），并原样重放 {rounds} 轮，"
                    "协议字段合法但数据陈旧重复。"
                ),
                parameters=(
                    "IOA=" + ",".join(str(r[0]) for r in records)
                    + ", VALUE=" + ",".join(str(r[1]) for r in records)
                    + f", REPLAY_ROUNDS={rounds}"
                ),
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [r[0] for r in records],
                    "expected_values": [r[1] for r in records],
                    "expected_value_type_ids": [13] * len(records),
                    "expected_data_direction": "monitor_to_control",
                    "replay_records": [
                        {"ioa": r[0], "value": r[1]} for r in records
                    ],
                    "replay_rounds": rounds,
                    "expected_data_event_count": rounds * len(records),
                    "replay_semantics": "asdu_semantic",
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )
    return cases


def _flood_cases() -> List[BenchmarkCase]:
    """构造 10 个 Flood 案例（发送频率 / 持续时间 / 目标 IOA）。"""
    specs = [
        # (case_id, 源设备, IOA, 值, 帧间隔秒, 轮数, 说明)
        ("flood_01", "RTU-D01", 10061, 230.5, 0.005, 40, "电压"),
        ("flood_02", "RTU-D02", 10062, 45.2, 0.010, 30, "电流"),
        ("flood_03", "RTU-D03", 10063, 12.375, 0.002, 50, "有功功率"),
        ("flood_04", "RTU-D04", 10064, 0.82, 0.003, 40, "功率因数"),
        ("flood_05", "RTU-D05", 10065, 331.4, 0.008, 25, "母线电压"),
        ("flood_06", "RTU-D06", 10066, 405.125, 0.005, 60, "直流母线电压"),
        ("flood_07", "RTU-D07", 10067, -18.6, 0.004, 35, "变压器温度"),
        ("flood_08", "RTU-D08", 10068, 7.25, 0.006, 45, "开关位置"),
        ("flood_09", "RTU-D09", 10069, 110.25, 0.0025, 80, "电压"),
        ("flood_10", "RTU-D10", 10070, 398.75, 0.0075, 30, "直流电压"),
    ]
    cases: List[BenchmarkCase] = []
    for case_id, src, ioa, value, gap, rounds, label in specs:
        duration = round(gap * rounds, 6)
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="flood",
                name=(
                    f"IEC104 遥测洪泛攻击 ({label} IOA {ioa}, "
                    f"{int(gap * 1000)}ms x {rounds} 轮)"
                ),
                variant=f"gap_{int(gap * 1000000)}us_r{rounds}",
                source_device=src,
                description=(
                    f"攻击者以 {int(gap * 1000)}ms 间隔高频发送 IOA {ioa} 的"
                    f"{label}遥测（数值 {value}），共 {rounds} 轮，"
                    f"持续约 {duration:.3f}s，造成主站处理负载激增。"
                ),
                parameters=(
                    f"IOA={ioa}, VALUE={value}, INTERVAL={gap}, ROUNDS={rounds}"
                ),
                ground_truth={
                    "expected_actions": ["MEASURE"],
                    "expected_ioas": [ioa],
                    "expected_values": [value],
                    "expected_value_type_ids": [13],
                    "expected_data_direction": "monitor_to_control",
                    "flood_frame_gap": gap,
                    "flood_rounds": rounds,
                    "flood_duration": duration,
                    "expected_data_event_count": rounds,
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                duration_seconds=duration,
                **_COMMON_ENDPOINT,
            )
        )
    return cases


def _unauthorized_cases() -> List[BenchmarkCase]:
    """构造 10 个 Unauthorized 案例（主体 / IOA / 授权策略 / 控制值）。

    .. important::
       **授权策略的设计原则**：策略必须让「**发起者身份**」成为
       唯一的越权依据。

       若把目标 IOA 也排除在允许列表之外，那么**任何**主体（包括合法
       主站 OA=0）操作该 IOA 都会被判为越权 ——
       这会让「合法主体 + 授权 IOA」的情形无法与
       「越权主体 + 授权 IOA」的情形区分开，
       评估器的判据也就退化成了 IOA 检查而非身份检查。

       因此本案例集采用：
       **目标 IOA 在授权范围内，但发起者不在允许列表内**。
    """
    specs = [
        # (case_id, 源设备, OA, IOA, 命令值, 允许 OA, 允许 IOA, 策略名, 策略是否显式)
        ("unauthorized_01", "RTU-E01", 7, 20001, 1, [0], [20001], "主站(OA=0)可操作 IOA 20001，其他主体一律越权", True),
        ("unauthorized_02", "RTU-E02", 11, 20002, 1, [0], [20002], "主站(OA=0)可操作 IOA 20002，其他主体一律越权", True),
        ("unauthorized_03", "RTU-E03", 23, 20003, 0, [0], [20003], "主站(OA=0)可操作 IOA 20003，其他主体一律越权", True),
        ("unauthorized_04", "RTU-E04", 42, 20004, 1, [0], [20004], "主站(OA=0)可操作 IOA 20004，其他主体一律越权", True),
        ("unauthorized_05", "RTU-E05", 99, 20005, 1, [0], [20005], "主站(OA=0)可操作 IOA 20005，其他主体一律越权", True),
        (
            "unauthorized_06",
            "RTU-E06",
            128,
            20006,
            1,
            [0, 1],
            [20006],
            "主站 0/1 可操作 IOA 20006，其他主体一律越权",
            True,
        ),
        (
            "unauthorized_07",
            "RTU-E07",
            200,
            20007,
            0,
            [0],
            [20007],
            "主站(OA=0)可操作 IOA 20007，其他主体一律越权",
            True,
        ),
        (
            "unauthorized_08",
            "RTU-E08",
            250,
            20008,
            1,
            [0],
            [20008],
            "主站(OA=0)可操作 IOA 20008，其他主体一律越权",
            True,
        ),
        # 仅凭 OA 数值推断、**没有显式授权策略**的案例 ——
        # 这里给出的是 IEC104 的**默认合成策略**（只有 OA=0 的合法主站
        # 才有权下发控制命令）。由于策略不是测试方显式声明的，
        # 结果只能报告为「合成策略下的越权测试」，
        # **不能**宣称完成了真实访问控制验证。
        (
            "unauthorized_09",
            "RTU-E09",
            13,
            20009,
            1,
            [0],
            [],
            "默认合成策略：仅 OA=0 的合法主站可下发控制命令（未显式声明 IOA 授权）",
            False,
        ),
        (
            "unauthorized_10",
            "RTU-E10",
            77,
            20010,
            0,
            [0],
            [],
            "默认合成策略：仅 OA=0 的合法主站可下发控制命令（未显式声明 IOA 授权）",
            False,
        ),
    ]
    cases: List[BenchmarkCase] = []
    for (
        case_id,
        src,
        oa,
        ioa,
        value,
        allowed_origins,
        allowed_ioas,
        policy_name,
        policy_explicit,
    ) in specs:
        policy = AuthorizationPolicy(
            name=policy_name,
            allowed_origins=allowed_origins,
            allowed_ioas=allowed_ioas,
            allowed_control_type_ids=[45],
            explicit=policy_explicit,
        )
        cases.append(
            BenchmarkCase(
                case_id=case_id,
                attack_type="unauthorized",
                name=f"IEC104 未授权控制攻击 (主体 {oa}, IOA {ioa})",
                variant=f"subject_{oa}",
                source_device=src,
                description=(
                    f"未授权主体 {oa} 越权向 IOA {ioa}（断路器）下发单命令"
                    f"（控制值 {value}），协议字段合法但业务授权关系异常。"
                ),
                parameters=f"IOA={ioa}, VALUE={value}, ORIGINATOR={oa}",
                ground_truth={
                    "expected_actions": ["COMMAND"],
                    "expected_ioas": [ioa],
                    "expected_values": [value],
                    "expected_value_type_ids": [45],
                    "expected_data_direction": "control_to_monitor",
                    "expected_data_event_count": 1,
                    "unauthorized_subject": oa,
                    "authorization_policy": policy.to_dict(),
                    "required_session_functions": [
                        "STARTDT act",
                        "STARTDT con",
                        "STOPDT act",
                        "STOPDT con",
                    ],
                },
                **_COMMON_ENDPOINT,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 案例集入口
# ---------------------------------------------------------------------------


def all_benchmark_cases() -> List[BenchmarkCase]:
    """返回全部 50 个案例（Normal / FDI / Replay / Flood / Unauthorized 各 10 个）。"""
    cases: List[BenchmarkCase] = []
    cases.extend(_normal_cases())
    cases.extend(_fdi_cases())
    cases.extend(_replay_cases())
    cases.extend(_flood_cases())
    cases.extend(_unauthorized_cases())
    return cases


def cases_by_attack_type() -> Dict[str, List[BenchmarkCase]]:
    """按攻击类型分组返回案例。"""
    grouped: Dict[str, List[BenchmarkCase]] = {}
    for case in all_benchmark_cases():
        grouped.setdefault(case.attack_type, []).append(case)
    return grouped


def benchmark_dataset() -> Dict[str, Any]:
    """把案例集导出为可落盘的字典（固定版本测试集）。"""
    cases = all_benchmark_cases()
    return {
        "dataset_version": "semantic-baseline-v2.0",
        "dataset_kind": "synthetic_benchmark",
        "notice": (
            "本案例集全部为人工构造的合成基准数据，"
            "不代表任何真实工业采集记录。"
        ),
        "fewshot_ioa_range": list(FEWSHOT_IOA_RANGE),
        "case_count": len(cases),
        "per_attack_type_count": {
            k: len(v) for k, v in cases_by_attack_type().items()
        },
        "cases": [case.to_dict() for case in cases],
    }


def assert_case_uniqueness(cases: Optional[Sequence[BenchmarkCase]] = None) -> None:
    """校验案例集的唯一性约束。

    检查项：

    1. ``case_id`` 全局唯一；
    2. 每个案例的 ``(攻击类型, 描述, 参数清单)`` 三元组唯一 ——
       防止「同一个输入被复制多份」；
    3. IOA 不与 few-shot 示例区间（900~903）重合；
    4. 每个攻击类型恰好 10 个案例。

    Raises:
        AssertionError: 任一约束不满足。
    """
    items = list(cases) if cases is not None else all_benchmark_cases()

    ids = [c.case_id for c in items]
    assert len(ids) == len(set(ids)), "case_id 存在重复"

    signatures = [(c.attack_type, c.description, c.parameters) for c in items]
    assert len(signatures) == len(set(signatures)), "存在参数完全相同的重复案例"

    for case in items:
        assert not case.fewshot_collision, (
            f"{case.case_id} 的 IOA 与 few-shot 示例区间 {list(FEWSHOT_IOA_RANGE)} 重合"
        )

    grouped: Dict[str, int] = {}
    for case in items:
        grouped[case.attack_type] = grouped.get(case.attack_type, 0) + 1
    for attack_type, count in grouped.items():
        assert count == 10, f"{attack_type} 案例数为 {count}，应为 10"
