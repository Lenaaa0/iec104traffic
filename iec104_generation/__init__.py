"""IEC 60870-5-104 有状态流量生成模块。

本包在 TrafficLLM 之外**独立**实现 IEC104 流级流量生成与合规评估，
不修改 TrafficLLM 原有的任何核心文件。

架构::

    LLM (TrafficLLM 适配器)      →  结构化攻击事件 JSON
        ↓  schema.py / event_validator.py
    场景校验                      →  校验通过 / 拒绝（定位到具体字段）
        ↓  event_generator.py
    确定性 APDU/ASDU 编码          →  真实 IEC104 字节
        ↓  tcp_flow_builder.py / pcap_writer.py
    双向 TCP/IEC104 PCAP
        ↓  flow_validator.py / evaluator.py
    合规率报告（定位到具体报文位置）

.. note::
   生成的 PCAP 是**离线构造的合成通信记录**，用于协议语义评估与检测器测试，
   **不等同于**真实操作系统 TCP Socket 会话。
"""

from .schema import (
    AsduEvent,
    AttackCategory,
    AttackEvent,
    AttackScenario,
    ControlFunctionEvent,
    Direction,
    EventKind,
    SupervisoryEvent,
    validate_against_schema,
)

__all__ = [
    "AsduEvent",
    "AttackCategory",
    "AttackEvent",
    "AttackScenario",
    "ControlFunctionEvent",
    "Direction",
    "EventKind",
    "SupervisoryEvent",
    "validate_against_schema",
]

__version__ = "0.1.0"