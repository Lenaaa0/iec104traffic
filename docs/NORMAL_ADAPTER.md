# 站点 6 正常适配器与离线筛查

[实验报告](../reports/transfer_generation_2026-12-12/README.md) · [训练代码](../iec104_native/scripts/refine_normal_fields.py) · [离线筛查](../iec104_native/normal_support.py)

## 使用本轮正常权重

在训练机的项目根目录运行。模型使用已有 ChatGLM2、指令适配器和已验证的训练点表。normal_candidate.pt 只包含适配器和字段层等增量信息，不能单独运行。原来的 scene.pt 仍然是默认值。正常专用权重带有 normal_only 标记，共享生成入口会拒绝用于其他场景。仅对站点 6 做过训练和验证。

```bash
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=.
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Z=reports/transfer_generation_2026-12-12
D=$(mktemp -d)
python -m iec104_native.scripts.run_instruction \
  --instruction '生成一条正常 IEC-104 连接，共1000包' \
  --traffic-peft "$Z/normal_candidate.pt" --seed 48211 --verbose \
  --out "$D/normal.pcap"
python -m iec104_native.scripts.screen_capture "$D/normal.pcap" \
  --profile "$Z/station_support.json" --out "$D/normal.screen.json"
```

为新运行分配单独的临时目录，避免覆盖交付文件。相同种子不保证不同 GPU 和库版本间逐字节复现。归档文件以 SHA256SUMS 为准。项目已有的校验规则负责核对指令和构造合法会话，生成字段由场景适配器负责，测点调度沿用 v6。

## 训练与验证

如需在相同目录结构中重新训练正常适配器，先运行上面的环境配置。脚本从已有共享场景检查点读取训练划分与表示方式，检查训练目录的哈希。只抽取正常站点 6。每 60 步评估选步集，用最优权重做一次复核。若未优于原始选步损失，训练脚本不会导出候选权重。另查训练摘要的 audit_improved 字段判断复核结果。

```bash
python -m iec104_native.scripts.refine_normal_fields \
  --steps 360 --seed 48210 --out "$D/normal-refit.pt"
python -m pytest -q tests/test_normal_support.py
sha256sum -c "$Z/SHA256SUMS"
```

## 如何解读筛查输出

- connection 按同连接的 32 条服务端 I 帧计算归一化时间特征。排除不可用片段，记录零跨度窗口数。每条连接最多保留 64 窗。connection_with_point_evidence 还要求点位集中度超出校准上界。
- station 按站点的 32 个不同实际观测时刻计算，不跨文件。一个时刻内的同一连接只投一票。station_corroborated 对连接分散和点位集中分别要求额外证据。station_support.json 为本轮完整配置，旧 normal_support.json 只提供初筛及连接复核。
- 固定的 normal-support-v3 配置只用上一轮合成正常记录估计参考分布与阈值。筛查规则在观察过失败案例后设计。输出是异常标志与计数，无法解释为攻击概率。窗口不足时 flagged 为空，状态为 insufficient_evidence。
- 在有完整历史数据的训练机上，实验脚本 support_experiment.py、external_connection.py、station_evidence.py、check_normal_flags.py 分别记录训练与消融、外部连接核验、站级复核和正常样本回查。它们依赖既有参考文件，写入各自所在的实验目录。归档结论与配置、原始指标原样保留在[本轮目录](../reports/transfer_generation_2026-12-12/)。
