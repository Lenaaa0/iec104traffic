# 多工况正常流量实验和离线复核

[完整对照与适用范围](../reports/normal_balance_2026-12-12/README.md) · [上一版默认调度](REVISIT_CALIBRATION.md) · [可选正常字段适配器](NORMAL_ADAPTER.md)

## 正常样本的两条路径

已有调用继续使用默认的 auto 模式。站点 6 的默认调度为 v6。可选 activity_v7 用来覆盖更多快速变化工况，目前只在站点 6 的完整正常会话上验证。该策略按等额预算安排有充分训练支持的工况，短文件不足以覆盖所有工况。每段时长和转移仍按训练数据抽样。估计测量值变化速度、布局转移、停留时长和重访时统一使用 32 条记录的步长。保留含多条 APDU 的联合上报，减少提速时组合报文丢失。等额工况采样不代表现场各工况的时间比例。

在训练机项目根目录执行下面的命令即可生成单独的正常实验样本。沿用前一轮的正常字段适配器，基础模型、训练点表和环境均和上轮一致。示例写入新的临时目录。

```bash
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=.
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Z=reports/transfer_generation_2026-12-12
W=reports/normal_balance_2026-12-12
D=$(mktemp -d)
python -m iec104_native.scripts.make_scene_pcap \
  --scenario normal --station 6 --normal-policy activity_v7 \
  --adapter "$Z/normal_candidate.pt" --sessions 1 --packets 1000 \
  --seed 62801 --out "$D/normal.pcap"
```

若要复现上轮相同权重的对照组，将 normal-policy 设为 auto。若要沿用项目的默认权重和调度策略，同时省略 adapter 与 normal-policy 两项。切换策略不会更新模型权重。

## 保留原始标记的复核

新的入口重读 PCAP，校验本轮参考参数和上轮配置的哈希绑定，在同一份输出中保留原筛查结果和复核优先级。输入已有文件即可独立复核，无需启动生成模型。

```bash
python -m iec104_native.scripts.review_capture "$Z/deliver/normal.pcap" \
  --profile "$Z/station_support.json" \
  --station-model "$W/review.json" \
  --connection-model "$W/time_reference.json" \
  --out "$D/normal.review.json"
```

- 连接层按同一连接 32 条服务端 I 帧计算。flag 是时间初筛，corroborated 另加测点证据。time_priority 在时间初筛基础上要求 5 个正常参考模型中至少 3 个也标记异常。它不会覆盖 corroborated。模型用 138 条真实正常训练连接分组，未使用真实正类调整此项阈值。
- 站点层按 32 个不同的实际观测时刻聚合。priority 保留分散且大量短暂出现的连接证据，对点位集中型标记再检查四站正常训练样本的上界。原有 flag 和 corroborated 仍可见。正常覆盖范围内的低优先级标记仍需结合业务核实。
- 时间跨度为零和证据不足的情况保留单独的计数。没有可评窗口时 flagged 为 null。站级与连接级统计的分母和任务不同，不合并成单个总分。
- 如果已有 v3 的 screen.json，可使用 iec104_native.scripts.review_station 单独复核其站级标记。脚本保留原标记，并检查原标记是否能复现。

## 交付数量核对

```bash
python -m iec104_native.scripts.check_receipt \
  --log "$Z/normal.log" --pcap "$Z/deliver/normal.pcap" \
  --quality "$Z/deliver/normal.quality.json" --out "$D/receipt.json"
```

核对命令要求保存了 verbose 模式的完整日志，且质量报告哈希与文件一致。model_state 记录解析模型与明确数量的差异，count_status 记录可核验数量的履约情况。两者与协议合规分开判断。没有可核验的数量时不记通过。工具只读原始文件，已有输出路径会拒绝覆盖。
