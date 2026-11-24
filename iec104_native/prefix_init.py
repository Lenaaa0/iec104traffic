"""p-tuning v2 prefix encoder 的安全初始化工具。

背景
----
ChatGLM2-6B 的基座 checkpoint **不包含** ``prefix_encoder.*`` 的任何权重。
在较新的 ``transformers``（>=4.5x）下，``from_pretrained`` 遇到 checkpoint
中缺失的键时，**不会**执行 ``nn.Module`` 的默认初始化，而是留下一段
未初始化的内存。实测（``pre_seq_len=128``、``prefix_projection=False``）：

===========================  ==============
参数                          初始 std
===========================  ==============
``prefix_encoder.embedding.weight``   ``inf``
``prefix_encoder.trans.0.weight``     ``0.0``
``prefix_encoder.trans.0.bias``       ``inf``
``prefix_encoder.trans.2.bias``       ``1.9e+35``
===========================  ==============

这些值再经 ``model.half()`` 会被 fp16 溢出成 ``inf`` / ``NaN``，
训练表现为 ``train_loss = 0.0`` + ``grad_norm = nan``。

原始 TrafficLLM 仓库（较早的 ``transformers``）不会出现该问题，
因为那时 ``nn.Embedding.__init__`` 会正常执行，给出 ``N(0, 1)``。

本模块显式复现那一行为，使新旧环境行为一致。
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

__all__ = [
    "prefix_param_needs_init",
    "init_prefix_encoder",
]


def prefix_param_needs_init(param: torch.Tensor) -> bool:
    """判断某个 prefix encoder 参数是否为「未初始化脏值」。

    判定条件覆盖了全部实测到的坏状态：非有限值（``NaN`` / ``inf``）、
    全零、极端量级。
    """
    with torch.no_grad():
        value = param.detach().float()
    if not torch.isfinite(value).all():
        return True
    std = float(value.std())
    if std != std:  # NaN
        return True
    if std == 0.0:
        # 全零：不会出 NaN，但 prefix 完全失效，且 embedding 梯度恒为 0。
        return True
    if std > 10.0:
        return True
    if float(value.abs().max()) > 1e4:
        return True
    return False


def init_prefix_encoder(
    model,
    pre_seq_len: Optional[int],
    logger: Optional[logging.Logger] = None,
) -> List[str]:
    """安全初始化 p-tuning v2 的 prefix encoder（全部参数）。

    初始化策略
    ----------
    * ``embedding.weight``  -> ``N(0, 1)``，与 ``nn.Embedding`` 的 PyTorch
      默认初始化一致（论文复现的参考 checkpoint 实测 std 为 1.91 / 3.85，
      属训练后的分布；初始化阶段用 1.0 是合理的）。
    * ``trans.*``（仅 ``prefix_projection=True`` 时存在）-> ``nn.Linear``
      默认初始化（``kaiming_uniform_(a=sqrt(5))`` + ``uniform`` bias）。

    若通过 ``--ptuning_checkpoint`` 热启动，checkpoint 中的参数**不会**被重置。

    :returns: 被重置的参数名列表（空列表表示无需重置）。
    """
    log = logger or logging.getLogger(__name__)

    prefix_encoder = getattr(model.transformer, "prefix_encoder", None)
    if prefix_encoder is None:
        log.warning("模型没有 prefix_encoder，跳过初始化")
        return []

    embedding = getattr(prefix_encoder, "embedding", None)
    if embedding is None:
        log.warning("prefix_encoder 没有 embedding，跳过初始化")
        return []

    weight = embedding.weight
    if pre_seq_len is not None and weight.shape[0] != pre_seq_len:
        log.warning(
            "prefix 长度不匹配: 权重 %d vs 配置 %d", weight.shape[0], pre_seq_len
        )
        return []

    reset_names: List[str] = []
    with torch.no_grad():
        if prefix_param_needs_init(weight):
            reset_names.append("embedding.weight")
            weight.copy_(torch.randn_like(weight.float()))
        else:
            log.info(
                "prefix embedding 已是合理分布 (std=%.4f)，保持不变",
                float(weight.float().std()),
            )

        # prefix_projection=True 时的两层 MLP
        trans = getattr(prefix_encoder, "trans", None)
        if trans is not None:
            for module_name, module in trans.named_modules():
                if not isinstance(module, torch.nn.Linear):
                    continue
                fan_in = module.weight.shape[1]
                if prefix_param_needs_init(module.weight):
                    reset_names.append(f"trans.{module_name}.weight")
                    bound = (1.0 / (fan_in * 3)) ** 0.5
                    module.weight.uniform_(-bound, bound)
                if module.bias is not None and prefix_param_needs_init(module.bias):
                    reset_names.append(f"trans.{module_name}.bias")
                    bound = (1.0 / fan_in) ** 0.5
                    module.bias.uniform_(-bound, bound)

    if reset_names:
        log.warning("prefix encoder 参数状态异常，已重置: %s", ", ".join(reset_names))
        for name, param in prefix_encoder.named_parameters():
            log.info("  %s -> std=%.4f", name, float(param.detach().float().std()))

    return reset_names
