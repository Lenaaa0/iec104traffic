"""IEC104 结构化攻击事件的数据模型与 JSON Schema。

设计目标
--------
把「攻击场景」表达成**与协议字段一一对应**的结构化数据，使得：

1. 上游 LLM（TrafficLLM 适配器）只需要生成符合本 Schema 的 JSON；
2. 下游 IEC104 编码器可以**确定性地**把 JSON 转成真实协议字节；
3. 校验器可以定位到**具体是哪个字段**不合法。

字段命名严格遵循 IEC 60870-5-104 规范用词：

* ``ca``   — Common Address of ASDU（公共地址）
* ``ioa``  — Information Object Address（信息对象地址）
* ``cot``  — Cause of Transmission（传送原因）
* ``type_id`` — Type Identification（类型标识）

本模块不依赖 TrafficLLM 原有的任何代码，可独立使用。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from .constants import (
    CotCause,
)


class Direction(str, Enum):
    """消息方向。

    以「控制站 (Controlling Station) → 被控站 (Controlled Station)」为基准：

    * ``control_to_monitor`` — 控制站 → 被控站，通常承载命令 / 总召唤。
    * ``monitor_to_control`` — 被控站 → 控制站，通常承载遥测 / 确认。
    """

    CONTROL_TO_MONITOR = "control_to_monitor"
    MONITOR_TO_CONTROL = "monitor_to_control"


class EventKind(str, Enum):
    """事件种类。

    ``CONTROL`` 为携带 ASDU 的 I 帧；``SUPERVISORY`` 为 S 帧；
    ``CONTROL_FUNCTION`` 为 U 帧（STARTDT / STOPDT / TESTFR）。
    """

    #: I 帧，携带 ASDU。
    CONTROL = "control"
    #: S 帧，单纯的监视（确认）帧。
    SUPERVISORY = "supervisory"
    #: U 帧，STARTDT / STOPDT / TESTFR 控制过程。
    CONTROL_FUNCTION = "control_function"


class AttackCategory(str, Enum):
    """攻击场景分类。

    用于区分「协议合法型攻击」与「协议异常型攻击」——两者的评估口径不同：

    * ``PROTOCOL_VALID``  — 协议字段全部合法，语义上仍具攻击性
                              （例如重放大量合法遥测造成拒绝服务）。
    * ``PROTOCOL_INVALID`` — 故意包含越界 / 非法字段，用于测试检测器。
    """

    PROTOCOL_VALID = "protocol_valid"
    PROTOCOL_INVALID = "protocol_invalid"


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class AsduEvent:
    """单条 I 帧事件（携带一个 ASDU）。

    字段与 IEC 60870-5-104 ASDU 头的对应关系：

    ==================  ================================================
    本模型字段          协议位置
    ==================  ================================================
    ``type_id``         ASDU 第 1 字节 — Type Identification
    ``sq``              ASDU 第 2 字节 bit7 — Variable Structure Qualifier
    ``num_objects``     ASDU 第 2 字节 bit0-6 — Number of Objects
    ``cot``             ASDU 第 3 字节 bit0-5 — Cause of Transmission
    ``negated``         ASDU 第 3 字节 bit6 — Negative confirmation
    ``test``            ASDU 第 3 字节 bit7 — Test
    ``originator``      ASDU 第 4 字节 — Originator Address (I 帧必带)
    ``ca``              ASDU 第 5-6 字节 — Common Address
    ``ioa``             ASDU 第 7-9 字节 — Information Object Address
    ``value``           元素数据区（类型相关）
    ==================  ================================================
    """

    #: ASDU 类型标识。
    type_id: int
    #: 传送原因码 (0..63)。
    cot: int = CotCause.SPONT
    #: 公共地址 (0..65535)。
    ca: int = 1
    #: 信息对象地址 (0..16777215)。
    ioa: int = 0
    #: 业务数据值。含义随 ``type_id`` 变化：
    #: 单点为 0/1；双点为 0..3；归一化为 -1..1；标度化为整数；
    #: 短浮点为 float；累计量为整数。
    value: Any = None
    #: 品质描述符位 (QDS)，仅对带 QDS 的类型有意义。
    quality: int = 0
    #: 变量结构限定符的 SQ 位。``False`` 表示 ASDU 内含 1 个对象。
    sq: bool = False
    #: ASDU 内对象个数。
    num_objects: int = 1
    #: 传送原因字节 bit6（否定确认）。
    negated: bool = False
    #: 传送原因字节 bit7（试验）。
    test: bool = False
    #: 发起者地址 (Originator Address)，IEC104 的 I 帧必须携带。
    originator: int = 0
    #: 可选的 N(S) 覆盖值。
    #:
    #: 正常情况下 N(S) 由协议状态机自动维护。设为非 None 时会**强制**使用
    #: 该值，用于构造「N(S) 跳变」这类协议异常型攻击。
    #: 非 None 时会跳过编码期的 N(S) 连续性检查。
    ns_override: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """转为可 JSON 序列化的字典。"""
        data = {
            "type_id": self.type_id,
            "cot": self.cot,
            "ca": self.ca,
            "ioa": self.ioa,
            "value": self.value,
            "quality": self.quality,
            "sq": self.sq,
            "num_objects": self.num_objects,
            "negated": self.negated,
            "test": self.test,
            "originator": self.originator,
        }
        if self.ns_override is not None:
            data["ns_override"] = self.ns_override
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AsduEvent":
        """从字典构造，未知键忽略，缺省字段用默认值。"""
        ns_override = data.get("ns_override")
        return cls(
            type_id=int(data["type_id"]),
            cot=int(data.get("cot", CotCause.SPONT)),
            ca=int(data.get("ca", 1)),
            ioa=int(data.get("ioa", 0)),
            value=data.get("value"),
            quality=int(data.get("quality", 0)),
            sq=bool(data.get("sq", False)),
            num_objects=int(data.get("num_objects", 1)),
            negated=bool(data.get("negated", False)),
            test=bool(data.get("test", False)),
            originator=int(data.get("originator", 0)),
            ns_override=None if ns_override is None else int(ns_override),
        )


@dataclass
class SupervisoryEvent:
    """S 帧事件（监视帧，仅含 N(R)，无 ASDU）。"""

    #: 期望的对端 N(R)。
    n_r: int = 0


@dataclass
class ControlFunctionEvent:
    """U 帧事件（未编号控制帧）。"""

    #: U 帧功能码，取值见 :class:`~iec104_generation.constants.UFrameFunction`。
    function: int
    #: 是否为测试帧 (TEST bit)。
    test: bool = False


@dataclass
class AttackEvent:
    """攻击流中的一条事件。

    每条事件描述「谁在什么时候往哪个方向发了什么」。
    """

    #: 事件种类。
    kind: EventKind
    #: 消息方向。
    direction: Direction
    #: 相对流起始时间，单位秒。
    offset_seconds: float = 0.0
    #: ASDU 事件（``kind == CONTROL`` 时有效）。
    asdu: Optional[AsduEvent] = None
    #: S 帧事件（``kind == SUPERVISORY`` 时有效）。
    supervisory: Optional[SupervisoryEvent] = None
    #: U 帧事件（``kind == CONTROL_FUNCTION`` 时有效）。
    control_function: Optional[ControlFunctionEvent] = None
    #: 事件说明（供人工审阅，不参与编码）。
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为可 JSON 序列化的字典。"""
        out: Dict[str, Any] = {
            "kind": self.kind.value,
            "direction": self.direction.value,
            "offset_seconds": self.offset_seconds,
        }
        if self.note:
            out["note"] = self.note
        if self.asdu is not None:
            out["asdu"] = self.asdu.to_dict()
        if self.supervisory is not None:
            out["supervisory"] = {"n_r": self.supervisory.n_r}
        if self.control_function is not None:
            out["control_function"] = {
                "function": self.control_function.function,
                "test": self.control_function.test,
            }
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttackEvent":
        """从字典构造事件。"""
        kind = EventKind(data["kind"])
        direction = Direction(data["direction"])
        asdu = AsduEvent.from_dict(data["asdu"]) if "asdu" in data else None
        supervisory = (
            SupervisoryEvent(n_r=int(data["supervisory"]["n_r"]))
            if "supervisory" in data
            else None
        )
        control_function = None
        if "control_function" in data:
            control_function = ControlFunctionEvent(
                function=int(data["control_function"]["function"]),
                test=bool(data["control_function"].get("test", False)),
            )
        return cls(
            kind=kind,
            direction=direction,
            offset_seconds=float(data.get("offset_seconds", 0.0)),
            asdu=asdu,
            supervisory=supervisory,
            control_function=control_function,
            note=str(data.get("note", "")),
        )


@dataclass
class AttackScenario:
    """完整的攻击场景定义。

    这是「结构化攻击事件」的顶层容器，也是模型适配器的输出目标。
    """

    #: 攻击场景名称。
    name: str
    #: 攻击场景分类。
    category: AttackCategory
    #: 源设备名称。
    source_device: str
    #: 目标设备名称。
    target_device: str
    #: 源 IP。
    source_ip: str
    #: 目标 IP。
    target_ip: str
    #: TCP 源端口。
    source_port: int
    #: TCP 目标端口。
    target_port: int = 2404
    #: 攻击持续时间（秒）。
    duration_seconds: float = 0.0
    #: 事件序列。
    events: List[AttackEvent] = field(default_factory=list)
    #: 场景描述。
    description: str = ""
    #: 数据来源标记。``"fixture"`` 表示来自测试 fixture 而非模型真实生成，
    #: ``"model"`` 表示来自模型生成并通过校验，
    #: ``"rule"`` 表示由确定性规则生成，
    #: ``"manual"`` 表示人工手写结构化事件。
    provenance: str = "fixture"

    def to_dict(self) -> Dict[str, Any]:
        """转为可 JSON 序列化的字典。"""
        return {
            "name": self.name,
            "category": self.category.value,
            "source_device": self.source_device,
            "target_device": self.target_device,
            "source_ip": self.source_ip,
            "target_ip": self.target_ip,
            "source_port": self.source_port,
            "target_port": self.target_port,
            "duration_seconds": self.duration_seconds,
            "description": self.description,
            "provenance": self.provenance,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttackScenario":
        """从字典构造场景。"""
        return cls(
            name=str(data["name"]),
            category=AttackCategory(data.get("category", "protocol_valid")),
            source_device=str(data.get("source_device", "")),
            target_device=str(data.get("target_device", "")),
            source_ip=str(data["source_ip"]),
            target_ip=str(data["target_ip"]),
            source_port=int(data["source_port"]),
            target_port=int(data.get("target_port", 2404)),
            duration_seconds=float(data.get("duration_seconds", 0.0)),
            description=str(data.get("description", "")),
            provenance=str(data.get("provenance", "fixture")),
            events=[AttackEvent.from_dict(e) for e in data.get("events", [])],
        )

    def save(self, path: Path) -> Path:
        """把场景保存为 JSON 文件（UTF-8，保持可读缩进）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fin:
            json.dump(self.to_dict(), fin, ensure_ascii=False, indent=2)
            fin.write("\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "AttackScenario":
        """从 JSON 文件读取场景。"""
        with Path(path).open("r", encoding="utf-8") as fin:
            return cls.from_dict(json.load(fin))


# ---------------------------------------------------------------------------
# JSON Schema
# ---------------------------------------------------------------------------

#: 攻击场景的 JSON Schema。使用 jsonschema 校验。
#: 结构参考 IEC 60870-5-104 字段语义，未引入规范之外的字段。
ATTACK_SCENARIO_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "IEC 60870-5-104 Attack Scenario",
    "type": "object",
    "required": [
        "name",
        "category",
        "source_device",
        "target_device",
        "source_ip",
        "target_ip",
        "source_port",
        "target_port",
        "events",
    ],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "category": {"enum": [c.value for c in AttackCategory]},
        "source_device": {"type": "string", "minLength": 1},
        "target_device": {"type": "string", "minLength": 1},
        "source_ip": {"type": "string", "pattern": r"^\d{1,3}(\.\d{1,3}){3}$"},
        "target_ip": {"type": "string", "pattern": r"^\d{1,3}(\.\d{1,3}){3}$"},
        "source_port": {"type": "integer", "minimum": 1, "maximum": 65535},
        "target_port": {"type": "integer", "minimum": 1, "maximum": 65535},
        "duration_seconds": {"type": "number", "minimum": 0},
        "description": {"type": "string"},
        "provenance": {
            "enum": ["fixture", "model", "rule", "manual", "degraded_control"]
        },
        "events": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["kind", "direction", "offset_seconds"],
                "additionalProperties": False,
                "properties": {
                    "kind": {
                        "enum": [k.value for k in EventKind]
                    },
                    "direction": {"enum": [d.value for d in Direction]},
                    "offset_seconds": {"type": "number", "minimum": 0},
                    "note": {"type": "string"},
                    "asdu": {
                        "type": "object",
                        "required": ["type_id", "cot", "ca", "ioa"],
                        "additionalProperties": False,
                        "properties": {
                            "type_id": {"type": "integer", "minimum": 1, "maximum": 255},
                            "cot": {"type": "integer", "minimum": 0, "maximum": 63},
                            "ca": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "ioa": {"type": "integer", "minimum": 0, "maximum": 16777215},
                            "value": {
                                "type": ["number", "integer", "boolean", "null"]
                            },
                            "quality": {"type": "integer", "minimum": 0, "maximum": 255},
                            "sq": {"type": "boolean"},
                            "num_objects": {"type": "integer", "minimum": 0, "maximum": 255},
                            "negated": {"type": "boolean"},
                            "test": {"type": "boolean"},
                            "originator": {"type": "integer", "minimum": 0, "maximum": 255},
                            "ns_override": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 32767,
                            },
                        },
                    },
                    "supervisory": {
                        "type": "object",
                        "required": ["n_r"],
                        "additionalProperties": False,
                        "properties": {
                            "n_r": {"type": "integer", "minimum": 0, "maximum": 32767}
                        },
                    },
                    "control_function": {
                        "type": "object",
                        "required": ["function"],
                        "additionalProperties": False,
                        "properties": {
                            "function": {"type": "integer", "minimum": 0, "maximum": 63},
                            "test": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
}


def validate_against_schema(data: Dict[str, Any]) -> List[str]:
    """用 JSON Schema 校验场景字典，返回错误列表（空表示通过）。

    只依赖已安装的 ``jsonschema``。若该库不可用，则退化为内置的基础检查，
    并在错误列表中明确说明退化原因——绝不静默跳过校验。
    """
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - 环境缺失时的退化路径
        return _fallback_validate(data)

    validator = jsonschema.Draft7Validator(ATTACK_SCENARIO_SCHEMA)
    errors = []
    for error in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        location = "/".join(str(p) for p in error.path) or "<root>"
        errors.append(f"{location}: {error.message}")
    return errors


def _fallback_validate(data: Dict[str, Any]) -> List[str]:
    """jsonschema 缺失时的最小退化校验。

    仅检查必填字段是否存在与基本类型，**不等价于完整 Schema 校验**，
    调用方可通过返回内容中的说明判断发生了退化。
    """
    errors = ["jsonschema 不可用，已退化为最小基础校验，结果不等价于完整 Schema 校验"]
    required = ATTACK_SCENARIO_SCHEMA["required"]
    for key in required:
        if key not in data:
            errors.append(f"<root>: 缺少必填字段 '{key}'")
    if not isinstance(data.get("events"), list) or not data.get("events"):
        errors.append("events: 必须是非空数组")
    return errors
