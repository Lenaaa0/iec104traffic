# 正常站点 6 的多时间尺度生成（v5）

本文对应 `multiscale_v5`，当前默认策略见[正常测点重访和下游离线评分](REVISIT_CALIBRATION.md)。

适用于本项目离线正常会话、站点 6、delta 表示和完整事务约束。沿用共享字段模型、检查点绑定的点表、原来的包数预算和报文校验。其他站点和单向场景不改变采样。

## 入口与复现

训练机上从仓库根目录运行。生成同一条件的 1,000 包正常双向样本，并逐版保存到新的临时目录。

```bash
export PYTHONPATH=. PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$(mktemp -d)
for mode in multiscale_v5 regimes_v4; do
  python -m iec104_native.scripts.make_scene_pcap --scenario normal \
    --station 6 --sessions 1 --packets 1000 --seed 26121 \
    --normal-policy "$mode" --out "$D/$mode.pcap"
done
```

`auto` 在符合条件时使用多尺度策略，`regimes_v4` 使用原有的固定分段策略。`trajectory_v3` 和 `legacy` 仍然可用。训练支持不足时依次回退到可用的上一版策略。Python 入口的参数名为 `normal_policy`。实际使用版本记录在每条连接的 `stats[].field_sampling.normal_process.model` 内，新版为 `normal-multiscale-v5`。

## 模型如何保留历史

- 从正常训练分区中按连续性划分记录。遇到连接边界、缺失行和不可用记录时断开，不拟合跨断点的转移。先沿用[五档变化速度和背景报文结构](NORMAL_REGIMES.md)，再用 32 条内部载荷记录为统计单位，计算各档的持续长度和档间切换次数。32 是统计粒度，与评价器使用的 APDU 窗口单位不同。
- 根据会话长度和训练频次平方根分配各档的采样机会。每段长度和下一档参考训练统计，段间边界允许在 12 条记录内随机移动。最后一段服从总预算。分配机会时会提高稀有工况权重，因此不应用样本里的工况比例估计电站实际运行比例。
- 工况切换时，主变量沿用上次速度，随后在每次物理更新时向目标速度移动。之前的联合上报等待在切换时解除。实际数值仍受量化间距、经验范围、字段语法和神经模型共同约束。每条连接有独立的状态。
- 时间间隔的条件包括当前工况、上一次报文类别、上一次间隔所属四分位和当前类别。每个条件至少需要 64 条训练记录。不足则先按同一工况和方向回退，再使用原来的间隔分布。上一间隔取模型实际生成的值，显式时间上限优先。
- 对训练里有足够重访证据的 Type 34 遥测，按距上次出现的记录数对同结构报文重新加权。过早重访降低权重，保留非零概率。每点需要至少 24 个有效重访样本，尺度取该点间距的下四分位。不同目标点没有统一的禁止间隔。
- 总召回复中的模拟量优先沿用最近一次有效上报值。只对训练中至少有 32 个可比样本、至少 95% 保持原值的通道启用，按方向、公共地址、兼容类型族和 IOA 区分。初次观测仍需要生成。总召读取本身不推进主变量。该规则是当前站点的经验约定，不能推及所有设备。

## 如何检查

同名生成报告中，`stats[].field_sampling.normal_process` 记录实际模型版本、工况段及其长度、可用的重访和总召通道数。阶段计数以内部记录为单位。每次生成的新文件仍需独立回读。检查命令见[评价器说明](EVALUATION_V4.md)。

复测比较相邻增量之间的 Pearson 相关，滞后单位为同一通道的有效观测次数。每段先算相邻读数之差，再将这个变化量序列和其滞后序列配对。第 4、8、16 阶绝对误差分别在五点上取均值，再对三阶等权平均。某点某阶少于 30 个变化对或方差为零时不报告该系数，不满足五点支持的阶数不计算五点均值。真实和合成各自单独计算，无跨连接拼接。这个指标不同于 64 条 APDU 的真假判别，后者同时关注时间、结构和数值特征。

[本轮实验](../reports/normal_multiscale_2026-12-12/README.md) · [上轮实验](../reports/normal_regimes_2026-12-12/README.md)

## 在训练机复现

在训练机的项目根目录使用现有模型和数据。指定 `multiscale_v5` 对符合条件的站点 6 正常样本使用多尺度策略。同名生成报告内的 `stats[].field_sampling.normal_process.model` 为 `normal-multiscale-v5`。训练支持不足时沿已有策略回退。显式选择 `regimes_v4` 复现固定分段版，`trajectory_v3` 和 `legacy` 仍可使用。

```bash
export PYTHONPATH=. PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$(mktemp -d)
for mode in multiscale_v5 regimes_v4; do
  python -m iec104_native.scripts.make_scene_pcap --scenario normal \
    --station 6 --sessions 1 --packets 1000 --seed 26121 \
    --normal-policy "$mode" --out "$D/$mode.pcap"
done
```

Python 入口同样支持 `generate_full("normal", station=6, packets=1000, out=path, normal_policy="multiscale_v5")`。本轮保留了原先按连续片段抽取初始值和同一条连接共用随机流的做法，缺口较多的来源可能贡献较多起点。
