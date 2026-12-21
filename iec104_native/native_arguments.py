"""IEC-104 原生实验专用的参数定义。

为什么不直接用 ``dual-stage-tuning/arguments.py``
---------------------------------------------------
原文件的 :meth:`DataTrainingArguments.__post_init__` 只接受
``csv`` / ``json`` 两种扩展名：

.. code-block:: python

    assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."

本实验的数据是 **JSONL**（每行一个 JSON 对象），会被该断言拒绝。

为了**不修改**原项目共享文件（避免影响既有实验），这里在子类中
放宽扩展名校验：接受 ``csv`` / ``json`` / ``jsonl``。

其余字段与原文件完全一致，因此与原训练脚本的行为保持兼容。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from arguments import DataTrainingArguments as _BaseDataTrainingArguments
from arguments import ModelArguments as _BaseModelArguments

#: 本实验允许的数据文件扩展名。
ALLOWED_EXTENSIONS = ("csv", "json", "jsonl")


@dataclass
class NativeModelArguments(_BaseModelArguments):
    """继承原 ``ModelArguments``，并增加 field 专用 LoRA 选项。"""

    lora: bool = field(default=False)
    lora_rank: int = field(default=8)
    lora_alpha: int = field(default=16)


@dataclass
class NativeDataTrainingArguments(_BaseDataTrainingArguments):
    """继承原 ``DataTrainingArguments``，仅放宽扩展名校验。"""

    def __post_init__(self) -> None:
        if (
            self.dataset_name is None
            and self.train_file is None
            and self.validation_file is None
            and self.test_file is None
        ):
            raise ValueError(
                "Need either a dataset name or a training/validation/test file."
            )

        for attr in ("train_file", "validation_file", "test_file"):
            path = getattr(self, attr)
            if path is None:
                continue
            extension = path.split(".")[-1].lower()
            if extension not in ALLOWED_EXTENSIONS:
                raise ValueError(
                    f"`{attr}` should be one of {ALLOWED_EXTENSIONS}, got {path!r}"
                )

        if self.val_max_target_length is None:
            self.val_max_target_length = self.max_target_length
