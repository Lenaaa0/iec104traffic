# 正常测点重访和下游离线评分

站点 6 正常双向流量的默认策略为 `normal-revisit-v6`。在训练机项目根目录执行以下命令，旧版可用 `--normal-policy multiscale_v5` 复现。未指定站点时仍按原来的端点抽样，其他站点保留回退策略。

```bash
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local PYTHONPATH=.
export PATH=/root/miniconda3/bin:$PATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
OUT=$(mktemp -d)
R=reports/normal_revisit_2026-12-12
python -m iec104_native.scripts.make_scene_pcap --scenario normal \
  --sessions 1 --station 6 --packets 1000 --seed 26121 \
  --normal-policy auto --out "$OUT/normal.pcap"
python -m iec104_native.scripts.score_offline "$OUT/normal.pcap" \
  --model "$R/sender_shape.json" --mode calibrated --out "$OUT/scores.json"
```

## 重访

在上一轮多尺度策略上增加条件抽样。只在同一报文结构和已有测点域内修改 Type 34 背景测量的选择概率。权重包括变化档位、上一通道、距最近访问的 APDU 数、距最近访问的 Type 34 测量次数。按连续片段估计可选机会与实测次数的比值，少量观测向总体分布收缩。每条连接有独立历史，多个信息对象可能属于同一 APDU。

短片段结束时，未再次观测到的点存在右截断。按当前能看到的历史长度划分候选，长时间未见和初次出现共用一个回退组，无法消除全部截断偏差。开发集比较后对中间已有 4–12 次其他测量的重访类别赋三倍相对权重，其他候选仍可出现。该系数由开发集选出，不是现场规定。经验支持不足时回退到上一轮策略。生成报告的 `stats[].field_sampling.normal_process` 记录实际策略、选择次数和实际访问通道数。

## 离线分类与校准

两个 JSON 模型均使用预先固定的五个种子批次，对应 `paired_calibration.json`。只使用服务端 I 帧时间特征。每 32 条同一连续连接内的 I 帧组成一窗，每连接最多取 64 窗。少于 32 条或零时间跨度均可能产生空结果。单窗分数不代表设备是否受影响。禁止依靠这些历史实验结果自动判断真实网络事件。

- `sender_timing.json` 保留平均速率。`sender_shape.json` 除以每窗平均间隔后只看时间形状。
- `synthetic` 取三个合成训练模型的平均分，阈值 0.5。报告中的原始基线按历史口径分别计分再平均，和先平均概率的集成口径不同。
- `calibrated` 在平均分上拟合单调 sigmoid。按连接分组、类别等权，折外选择宏 F1 阈值，再用全部校准连接拟合最终映射。训练来源与测试流号分离。这里使用额外真实标签。概率按平衡类别口径解释，不能视作现场事件概率。
- `mixed` 将真实与合成样本等量混合训练，对三个森林的分数取平均。报告中的混合训练对照是三个模型分别评分取均值。
- 输出只用于离线验证。外部验证显示高误报及短连接漏报。不能跨来源直接沿用阈值。

## 复查

1. `freeze_refs.py` 核验原始参考及训练、测试分组，保存额外流的特征缓存。真实外部数据位于训练机 `/root/autodl-tmp/users/zln/data/iec104_validation_20261212`。历史缓存需要保持原路径。
2. `evaluate_revisit.py final` 计算十对样本的总体和分工况结果，`calibrate.py v5 paired new_v5 fresh` 复算分类器与六折校准。含 joblib 的训练中间产物仅用于当前受信项目，评分入口读取导出的数字决策树 JSON。
3. `external.py`、`time_support.py`、`short_external.py` 分别核对独立来源的窗口支持、有效时间和补充短窗任务。CSV 来源为 Sofyan Asyzauri 等人发布的 [IEC104-IDS-2025 v1](https://doi.org/10.5281/zenodo.19704483)，许可 CC BY 4.0。原文件没有写入生成器训练。
4. 项目回归使用 `python -m pytest -q`。[本轮结果与限制](../reports/normal_revisit_2026-12-12/README.md)提供分组、分母和误差对照。
