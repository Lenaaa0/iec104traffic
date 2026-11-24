"""轻量 JSONL 数据集加载器。

本项目根目录存在一个名为 ``datasets/`` 的**数据目录**，它会遮蔽
HuggingFace 的 ``datasets`` 包（该包在本环境中也未安装）。
因此本实验不依赖 HF ``datasets``，改用一个最小的本地实现：

* :func:`load_jsonl_dataset` —— 读取 JSONL 为 ``List[Dict]``
* :class:`JsonlDataset` —— 提供 HF ``Dataset`` 需要的
  ``__len__`` / ``__getitem__`` / ``column_names`` / ``select`` / ``map``
  子集接口，足够 ``transformers.Trainer`` 使用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


def load_jsonl_dataset(path: str) -> List[Dict[str, Any]]:
    """读取 JSONL 文件为字典列表。"""
    records: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"数据集文件不存在: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{p} 第 {line_no} 行不是合法 JSON: {exc}"
                ) from exc
    return records


class JsonlDataset:
    """最小化的列式数据集，支持 ``Trainer`` 所需的操作。"""

    def __init__(self, records: Sequence[Dict[str, Any]]):
        self._records: List[Dict[str, Any]] = list(records)
        self._columns: List[str] = []
        for rec in self._records:
            for key in rec:
                if key not in self._columns:
                    self._columns.append(key)

    # -- HF Dataset 兼容接口 ------------------------------------------------

    @property
    def column_names(self) -> List[str]:
        return list(self._columns)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._records[idx]

    def select(self, indices: Sequence[int]) -> "JsonlDataset":
        return JsonlDataset([self._records[i] for i in indices])

    def map(
        self,
        function: Optional[Callable] = None,
        with_indices: bool = False,
        remove_columns: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> "JsonlDataset":
        """对每条记录应用 ``function``。

        本实现中 ``function`` 接收**单条记录**（而非 batch），
        与 ``Trainer`` 内部对 ``train_dataset.map`` 的调用保持一致。
        """
        if function is None:
            return self
        out: List[Dict[str, Any]] = []
        for i, rec in enumerate(self._records):
            if with_indices:
                new_rec = function(rec, i)
            else:
                new_rec = function(rec)
            if new_rec is not None:
                out.append(dict(new_rec))
        return JsonlDataset(out)

    def shuffle(self, seed: Optional[int] = None) -> "JsonlDataset":
        import random

        recs = list(self._records)
        random.Random(seed).shuffle(recs)
        return JsonlDataset(recs)

    # -- 便利方法 -----------------------------------------------------------

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self._records)
