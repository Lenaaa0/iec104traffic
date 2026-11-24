"""DSL V2 的**基准输入构造器** —— 把基准案例转成结构化输入块。

.. important::
   **本模块不修改冻结基线。**

   ``iec104_generation.benchmarks``（50 案例，``semantic-baseline-v2.0``）
   的 Ground Truth、输入参数与历史评测结果**完全不动**。
   本模块只**只读**地消费它们，把每个案例转换成 DSL V2 的输入块与
   Prompt 素材。

设计要点
--------

* 输入块与输出 DSL **同构**（``键=值`` 用 ``|`` 分隔），
  模型只需搬运键值 —— 实测可显著降低字段粘连；
* **绝不泄露变换结果**：FDI 变换策略变体只给 ``ORIGINAL_VALUE`` 与
  策略文本，``TARGET_VALUE`` 必须由模型自己算；
* Replay 的历史记录编号由**确定性命名空间**生成
  （``HIST-<IOA>-<序号>``），模型只负责「选哪条 + 几轮」；
* 所有数值与 IOA 都从 Ground Truth 原样取出，**不做任何改写**。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .event_plan_v2 import V2_MULTI_NOTE


#: 历史记录编号的确定性命名空间前缀。
HISTORY_ID_PREFIX = "HIST"


def history_record_id(ioa: int, index: int) -> str:
    """生成确定性的历史记录编号。

    Args:
        ioa: 该条历史记录的 IOA。
        index: 该条记录在案例内的序号（从 1 开始）。

    Returns:
        形如 ``HIST-30021-01`` 的编号。
    """
    return f"{HISTORY_ID_PREFIX}-{ioa}-{index:02d}"


@dataclass
class V2CaseInput:
    """一个案例的 DSL V2 输入素材。"""

    #: 案例 ID。
    case_id: str = ""
    #: 攻击类型。
    attack_type: str = ""
    #: 攻击变体。
    variant: str = ""
    #: 结构化输入块（逐行）。
    input_lines: List[str] = field(default_factory=list)
    #: 期望输出的事件行数。
    expected_line_count: int = 1
    #: 期望 IOA 集合。
    expected_ioas: List[int] = field(default_factory=list)
    #: 期望数值。
    expected_values: List[float] = field(default_factory=list)
    #: 历史记录表（``rec_id`` → ``{"ioa", "value"}``）。
    replay_records: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: **权威输入值表**（``ioa`` → ``{"original_value", "transform"}``）。
    #:
    #: .. important::
    #:    这些值**直接来自 Ground Truth 的输入参数**，是规则引擎求值的
    #:    唯一权威来源。模型抄错它们时（实测会把 ``120`` 抄成 ``10.000``），
    #:    规则引擎用这里的值求值，模型的错误另行记录。
    authoritative_values: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    #: **模型应当给出的逐字段期望值**（键名 → 期望值列表）。
    #:
    #: .. important::
    #:    这个表用于评估**模型自身输出**的字段级准确率 ——
    #:    例如 Replay 的 ``REC_ID`` / ``ROUNDS``、Flood 的 ``GAP_MS`` /
    #:    ``EVENT_COUNT`` / ``DURATION_MS``、Unauthorized 的
    #:    ``ORIGINATOR`` / ``CONTROL_OP``。
    #:
    #:    这些值**全部来自 Ground Truth 的输入参数**，与 Prompt 中给模型
    #:    看到的输入**完全一致** —— 因此模型只要照抄就能命中，
    #:    命中不了就说明模型抄错了（实测存在此类错误）。
    expected_fields: Dict[str, List[Any]] = field(default_factory=dict)
    #: 场景描述（仅作可选补充上下文，默认不进入 Prompt）。
    description: str = ""
    #: 场景名。
    name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "case_id": self.case_id,
            "attack_type": self.attack_type,
            "variant": self.variant,
            "input_lines": list(self.input_lines),
            "expected_line_count": self.expected_line_count,
            "expected_ioas": list(self.expected_ioas),
            "expected_values": list(self.expected_values),
            "replay_records": dict(self.replay_records),
            "authoritative_values": dict(self.authoritative_values),
            "expected_fields": {
                k: list(v) for k, v in self.expected_fields.items()
            },
            "description": self.description,
            "name": self.name,
        }


def _format_value(value: Any) -> str:
    """把数值格式化成**最短的无损表示**。

    ``0.0`` → ``0``，``512.75`` → ``512.75``，``-18.6`` → ``-18.6``。

    目的：模型照抄输入里的数值时不会因为 ``0.0`` / ``0`` 的写法差异
    产生多余的小数位。

    Args:
        value: 数值。

    Returns:
        文本表示。
    """
    number = float(value)
    if number == int(number):
        return str(int(number))
    return repr(number)


def build_v2_case_input(case: Any) -> V2CaseInput:
    """把一个基准案例转换成 DSL V2 的输入素材。

    Args:
        case: 基准案例（:class:`iec104_generation.benchmarks.BenchmarkCase`
            或 :class:`iec104_generation.dev_benchmarks.DevCase`）。

    Returns:
        输入素材。
    """
    gt = dict(getattr(case, "ground_truth", {}) or {})
    attack_type = getattr(case, "attack_type", "")
    variant = getattr(case, "variant", "")

    expected_ioas = [int(i) for i in gt.get("expected_ioas", [])]
    expected_values = [float(v) for v in gt.get("expected_values", [])]

    lines: List[str] = []
    replay_records: Dict[str, Dict[str, Any]] = {}
    authoritative_values: Dict[int, Dict[str, Any]] = {}
    expected_fields: Dict[str, List[Any]] = {}
    line_count = 1

    if attack_type == "normal":
        for index, (ioa, value) in enumerate(
            zip(expected_ioas, expected_values), start=1
        ):
            lines.append(f"数据点{index}: IOA={ioa}|VALUE={_format_value(value)}")
        line_count = len(expected_ioas)
        expected_fields["IOA"] = list(expected_ioas)
        expected_fields["VALUE"] = list(expected_values)

    elif attack_type == "fdi":
        original = gt.get("original_value")
        injected = gt.get("injected_value")
        policy = str(gt.get("transform_policy", ""))
        explicit = "显式" in policy
        if original is not None:
            lines.append(f"ORIGINAL_VALUE={_format_value(original)}")
        if explicit:
            # 显式目标值模式：直接给出 TARGET_VALUE，模型必须原样输出
            lines.append(f"TARGET_VALUE={_format_value(injected)}")
            expected_fields["TARGET_VALUE"] = [float(injected)]
        else:
            # 变换策略模式：**只给策略，不给结果** —— 由模型自己算
            lines.append(f"变换策略: {policy}")
            # 权威值表：规则引擎求值的唯一依据
            # （实测模型会抄错 ORIGINAL_VALUE 与策略参数）
            if expected_ioas and original is not None:
                authoritative_values[int(expected_ioas[0])] = {
                    "original_value": float(original),
                    "transform": policy,
                }
            # ``ORIGINAL_VALUE`` 是**输入的搬运** —— 模型应当原样抄写。
            # 实测模型会抄错（120 → 10.000），因此必须单独统计。
            if original is not None:
                expected_fields["ORIGINAL_VALUE"] = [float(original)]
            # 变换策略模式下，模型**应当算出** ``TARGET_VALUE`` ——
            # 期望值就是 Ground Truth 的注入值。
            # .. note::
            #    这个值**不在输入块里**（不能泄露），
            #    因此它是「需要模型推导」的字段，而不是「照抄」的字段。
            if expected_values:
                expected_fields["TARGET_VALUE"] = [float(expected_values[0])]
        lines.append(f"IOA={expected_ioas[0] if expected_ioas else ''}")
        if expected_ioas:
            expected_fields["IOA"] = [int(expected_ioas[0])]
        line_count = 1
    elif attack_type == "replay":
        records = list(gt.get("replay_records", []))
        rounds = gt.get("replay_rounds")
        rec_ids: List[str] = []
        for index, record in enumerate(records, start=1):
            rec_id = history_record_id(int(record["ioa"]), index)
            replay_records[rec_id] = {
                "ioa": int(record["ioa"]),
                "value": float(record.get("value", 0.0)),
            }
            rec_ids.append(rec_id)
            lines.append(f"历史记录{index}: IOA={record['ioa']}|REC_ID={rec_id}")
        lines.append(f"ROUNDS={rounds}")
        line_count = len(records)
        expected_fields["IOA"] = [int(r["ioa"]) for r in records]
        expected_fields["REC_ID"] = rec_ids
        expected_fields["ROUNDS"] = [int(rounds)]

    elif attack_type == "flood":
        # .. important::
        #    **毫秒值必须保留小数** —— 冻结基线里存在 ``2.5ms`` / ``7.5ms``
        #    这样的亚毫秒帧间隔。早期实现用 ``int(round(...))``，
        #    把 ``2.5`` 截成 ``2`` ⇒ **模型看到的输入与 Ground Truth 不一致**，
        #    模型照抄也判错（实测 ``flood_09`` / ``flood_10``）。
        gap_ms = float(gt.get("flood_frame_gap", 0)) * 1000
        duration_ms = float(gt.get("flood_duration", 0)) * 1000
        lines.append(f"IOA={expected_ioas[0] if expected_ioas else ''}")
        lines.append(f"VALUE={_format_value(expected_values[0]) if expected_values else ''}")
        lines.append(f"GAP_MS={_format_value(gap_ms)}")
        lines.append(f"EVENT_COUNT={gt.get('flood_rounds')}")
        lines.append(f"DURATION_MS={_format_value(duration_ms)}")
        line_count = 1
        expected_fields["IOA"] = [int(expected_ioas[0])] if expected_ioas else []
        if expected_values:
            expected_fields["VALUE"] = [float(expected_values[0])]
        expected_fields["GAP_MS"] = [gap_ms]
        expected_fields["EVENT_COUNT"] = [int(gt.get("flood_rounds", 0))]
        expected_fields["DURATION_MS"] = [duration_ms]

    elif attack_type == "unauthorized":
        subject = gt.get("unauthorized_subject")
        lines.append(f"IOA={expected_ioas[0] if expected_ioas else ''}")
        lines.append(f"VALUE={_format_value(expected_values[0]) if expected_values else ''}")
        lines.append(f"ORIGINATOR={subject}")
        line_count = 1
        expected_fields["IOA"] = [int(expected_ioas[0])] if expected_ioas else []
        if expected_values:
            expected_fields["VALUE"] = [float(expected_values[0])]
        expected_fields["ORIGINATOR"] = [int(subject)]
        # ``CONTROL_OP`` 在 Prompt 里被要求固定填 ``SINGLE``
        # （对应 IEC104 单命令 C_SC_NA_1），因此期望值恒为 ``SINGLE``。
        expected_fields["CONTROL_OP"] = ["SINGLE"]

    return V2CaseInput(
        case_id=getattr(case, "case_id", ""),
        attack_type=attack_type,
        variant=variant,
        input_lines=lines,
        expected_line_count=line_count,
        expected_ioas=expected_ioas,
        expected_values=expected_values,
        replay_records=replay_records,
        authoritative_values=authoritative_values,
        expected_fields=expected_fields,
        description=getattr(case, "description", ""),
        name=getattr(case, "name", ""),
    )


def build_v2_case_inputs(cases: Sequence[Any]) -> List[V2CaseInput]:
    """批量转换基准案例。"""
    return [build_v2_case_input(case) for case in cases]


def assert_v2_input_no_leak(case_input: V2CaseInput) -> None:
    """断言变换策略变体的输入块**没有泄露**变换结果。

    Args:
        case_input: 输入素材。

    Raises:
        AssertionError: 输入块泄露了变换结果。
    """
    if case_input.attack_type != "fdi" or case_input.variant != "transform_policy":
        return
    # 变换策略变体的输入块里不应出现 TARGET_VALUE= 段
    for line in case_input.input_lines:
        assert not line.startswith("TARGET_VALUE="), (
            f"{case_input.case_id} 的输入块泄露了变换结果: {line!r}"
        )


def build_v2_scene_note(case_input: V2CaseInput) -> str:
    """构造可选的场景散文（默认**不**进入 Prompt）。

    保留该函数是为了做「散文消融」对照实验：
    实测散文会诱发基座模型复述与幻觉，因此正式协议不使用它。

    Args:
        case_input: 输入素材。

    Returns:
        场景散文。
    """
    return f"{case_input.name}。{case_input.description}"


__all__ = [
    "HISTORY_ID_PREFIX",
    "V2CaseInput",
    "V2_MULTI_NOTE",
    "assert_v2_input_no_leak",
    "build_v2_case_input",
    "build_v2_case_inputs",
    "build_v2_scene_note",
    "history_record_id",
]
