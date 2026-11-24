"""IEC-104 原生流量生成实验（TrafficLLM 原生迁移路径）。

本包与既有的 ``iec104_generation/`` **完全隔离**：

* ``iec104_generation/``  —— 结构化 JSON → 确定性编码器 → 协议字节
  （既有方案，不受本实验影响）
* ``iec104_native/``     —— TrafficLLM 直接微调生成 IEC-104 线路字节
  （本实验，对应论文 §III-C Task-Specific Traffic Tuning）

两条路径共享 ``iec104_generation`` 的**只读**编码器/解析器，
因此原生生成物可以用完全相同的校验口径评估。
"""

from __future__ import annotations

__all__ = ["corpus_builder", "metrics"]
