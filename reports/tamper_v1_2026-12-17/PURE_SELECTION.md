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
