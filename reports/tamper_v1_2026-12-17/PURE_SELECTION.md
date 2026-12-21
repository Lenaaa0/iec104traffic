# 纯 ChatGLM2 选点实验（时序头已撤出）

## 约束

用户明确禁止任何时序头/指针/分类头承担选点。选点和值都必须由 ChatGLM2 自身生成。
之前的 set-only PCAP 依赖学习式时序头，已从最终分支删除（commit 2838ed2），不算交付。

## 逐样本 0/1 选点

把选点改写为 ChatGLM2 的生成任务：输入 condition + 正常轨迹 + 相对窗口偏移 + QUERY idx，
让模型输出 "1" 或 "0"。模型就是 ChatGLM2，没有外接 head/pointer/规则。

训练：从 instruction v4 prefix 初始化，ChatGLM2 6B，正例 2x 重采样，1000 steps。
数据：train 110228 / val 4594 / test 7247 prompt（按 chunk 分组后 100 个测试 chunk）。

结果（100 chunks）：

- chunk 选点 exact：**0.30**
- sample accuracy：0.759
- precision：0.427
- recall：**0.164**

对比：
- 之前基座 tokenizer 参数 field 的选点 P/R：0.37/0.365，正例整条 exact 0；
- 被禁止的时序头：test chunk exact 0.965；
- 纯 ChatGLM2 逐样本二分类反而更差，模型强烈偏向输出 0。

## 结论

纯 ChatGLM2 的选点仍未可用。值生成还有另一个独立问题：ChatGLM2 值模型对 add 输出 delta
而不是 base+delta，add 正例完整值 exact 仍为 0（set 场景若给定正确选点可到 96.55%，但当前
选点不是 ChatGLM2 完成，不能用）。

因此现在没有合规的可用结果：时序头方案已删除，纯 ChatGLM2 选点 0.30。不能把之前 set 的
PCAP 当交付。

## 2026-12-21 突破：最小化逐样本格式后纯 ChatGLM2 可用

把选点改为只给 condition + 单个样本（不塞整条轨迹）后，ChatGLM2 自己逐样本生成 0/1：

- 100 chunk 选点 exact：**0.9900**
- sample accuracy：0.9989
- precision / recall：0.9953 / 1.0000

把值生成也拆成逐样本：`OP + BASE + TARGET_VALUE + TYPE -> 数值`，仍由 ChatGLM2 生成：

- value_minimal test 300：overall **0.9033**，set **1.0000**，add **0.7929**

两条纯 ChatGLM2 链路组合（无时序头、无指针、无规则）：

- 100 chunk 完整轨迹 exact：**0.8700**
- set：0.9773
- add：0.7857

PCAP 端到端（normal-26121）：
- set 1234：选点 40–45 全对，6 个值全为 1234，checksums 0；
- add 200：选点 40–45 全对，6 个值为 210.5/209.5/210.5/209.5/211.5/212.5，checksums 0。

架构现在是：
1. ChatGLM2 指令模型 -> condition
2. ChatGLM2 选点模型 -> 每个样本 0/1
3. ChatGLM2 值模型 -> 每个被选样本的新值
4. PCAP 重建

**没有任何时序头/指针/确定性规则。** 这是纯 ChatGLM2 的可用结果。

## 2026-12-21 最优版

最终推荐（均为 ChatGLM2，无时序头/指针/规则）：

- 选点：`selection_boundary_v1`（边界样本重点训练）
  - 100 chunk exact **1.0000**
- set 值：`value_minimal_v1`
  - set 测试 **1.0000**
- add 值：`value_add_scale_v2`
  - add 逐样本 exact **0.9081**
- 组合完整轨迹（100 chunk）：
  - overall **0.9300**
  - set **1.0000**
  - add **0.8750**
  - selection **1.0000**

端到端：
- set PCAP：6 个目标全为 1234，checksum 0；
- add PCAP：6 个目标为 210.5/209.5/210.5/209.5/211.5/212.5，checksum 0。
