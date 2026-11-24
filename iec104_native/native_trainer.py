"""IEC-104 原生实验专用的 p-tuning v2 训练器。

为什么不复用 ``dual-stage-tuning/trainer_seq2seq.py``
----------------------------------------------------
该文件在本环境的 transformers 4.57 下**无法导入**：

.. code-block:: text

    ModuleNotFoundError: No module named 'transformers.deepspeed'

（``transformers.deepspeed`` 在新版本中已被移除。）

为了**不影响既有实验**，本模块提供一份自包含实现，只依赖
``transformers.Trainer`` 的稳定接口，并保留原项目两个关键行为：

1. 只保存 **prefix encoder** 的可训练参数（p-tuning v2 语义），
   不落整个 6B 基座权重；
2. ``predict_with_generate`` 时按生成结果计算指标。

原训练器文件保持原样，未做任何修改。
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel, unwrap_model
from transformers.utils import logging

logger = logging.get_logger(__name__)

WEIGHTS_NAME = "pytorch_model.bin"
TRAINING_ARGS_NAME = "training_args.bin"


class NativePrefixTrainer(Trainer):
    """只保存 prefix encoder 的 Trainer（对应原 ``PrefixTrainer``）。"""

    def __init__(self, *args: Any, save_changed: bool = True, **kwargs: Any):
        self.save_changed = save_changed
        super().__init__(*args, **kwargs)

    def _save(
        self,
        output_dir: Optional[str] = None,
        state_dict=None,
    ) -> None:
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving checkpoint to %s", output_dir)

        if not isinstance(self.model, PreTrainedModel):
            if isinstance(unwrap_model(self.model), PreTrainedModel):
                if state_dict is None:
                    state_dict = self.model.state_dict()
                unwrap_model(self.model).save_pretrained(
                    output_dir, state_dict=state_dict
                )
            else:
                if state_dict is None:
                    state_dict = self.model.state_dict()
                torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        else:
            if self.save_changed:
                print("Saving PrefixEncoder (仅可训练参数)")
                state_dict = (
                    state_dict
                    if state_dict is not None
                    else self.model.state_dict()
                )
                filtered = {
                    name: state_dict[name]
                    for name, param in self.model.named_parameters()
                    if param.requires_grad
                }
                self.model.save_pretrained(output_dir, state_dict=filtered)
            else:
                print("Saving the whole model")
                self.model.save_pretrained(
                    output_dir,
                    state_dict=(
                        state_dict
                        if state_dict is not None
                        else self.model.state_dict()
                    ),
                )

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))


class NativeSeq2SeqTrainer(NativePrefixTrainer):
    """支持 ``predict_with_generate`` 的 Seq2Seq 训练器。

    与原 ``Seq2SeqTrainer`` 的关键差异：

    * 原实现覆写 ``evaluate`` / ``predict`` 来设置生成参数；
    * 本实现只覆写 ``prediction_step``，**返回 token id 序列**
      （而不是解码后的字符串），以保持 transformers 4.57 的
      ``Trainer.evaluation_loop`` 期望的返回契约
      （``(loss, logits, labels)``，其中 logits 是 tensor/嵌套列表）。

      解码工作交给训练脚本里的 ``compute_metrics`` 完成——
      那里需要区分「生成预测」与「参考标签」两类文本，
      放在一处处理比分散在 trainer 与脚本里更清晰。
    """

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only: bool,
        ignore_keys: Optional[list] = None,
    ):
        """生成时返回 token id 序列（保持 Trainer 的返回契约）。"""
        if not self.args.predict_with_generate:
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys
            )

        model.eval()
        inputs = self._prepare_inputs(inputs)

        # transformers 4.57 中 ``_get_gen_kwargs`` 已被移除，
        # 改为直接构造生成参数。
        # 注意：``max_length`` 与 ``max_new_tokens`` 不能同时传给
        # ``generate()``，因此这里只用 ``max_new_tokens``。
        # ``do_sample`` / ``num_beams`` 在不同版本/子类中的存在性不同，
        # 一律用 getattr 兜底。
        gen_kwargs: Dict[str, Any] = {
            "num_beams": getattr(self.args, "generation_num_beams", None) or 1,
            "do_sample": bool(getattr(self.args, "do_sample", False)),
        }
        max_new_tokens = getattr(
            self.args, "generation_max_new_tokens", None
        ) or 256

        with torch.no_grad():
            generated = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                **gen_kwargs,
            )

        # 评估阶段只关心**生成结果**，不计算 loss。
        #
        # 原因：本实验的评估样本 ``input_ids``（prompt，长度可变）与
        # ``labels``（目标串，长度可变）是**分别截断**的，二者长度关系
        # 与训练阶段（labels 紧跟 input_ids 拼接）不同。直接送进
        # ``model(..., labels=...)`` 会因 logits/labels 长度不匹配而报错。
        #
        # 训练 loss 已经在 training_step 中正确计算（固定长度拼接），
        # 因此这里返回 ``loss=None`` 不影响任何指标。
        return (None, generated, None)
