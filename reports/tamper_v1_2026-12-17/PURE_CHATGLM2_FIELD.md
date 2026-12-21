# 纯 ChatGLM2 field 轨迹生成后续报告（2026-12-20）

## 定位

按用户澄清，最终方案必须保持：

```text
用户中文 → ChatGLM2 指令模型 → 结构化条件参数
结构化条件参数 + 正常轨迹 → ChatGLM2 条件轨迹模型 → 篡改后的轨迹 → PCAP
```

不能只用 ChatGLM2 解析条件、把轨迹生成交给小型 MLP 指针或手写数值规则。前期尝试过的
学习式指针/数值头路线已停止，不进入最终方案、不作为成功依据。

## 本轮改动（全部是 ChatGLM2 自身）

1. 修复 field 训练没有传 attention mask 的问题；padding token 不再参与 attention。
2. 新增“整条目标通道轨迹”输出：对每个采样点输出 `SAMPLE,idx,value`，不再自由生成
   区间/索引列表，减少 stop/index 结构错误。
3. 新增显式 `SAMPLE/EDIT` header 版本：先由 ChatGLM2 决定每个点是否被改，再输出值。
4. changed 样本 token 加权训练，缓解“全复制”偏置。
5. 数据从 6000 扩到 22000（含 16000 组额外条件样本）。
6. 新 field 训练支持 ChatGLM2 prefix tuning（prefix 来自指令模型 v4，独立新权重）、
   全层 LoRA 和 MLP 线性层 LoRA。

## 测试结果（100 条测试条件；语义严格指标）

所有带 `format` 的结果都使用了只约束结构的解码：输出样本数量固定、索引序列固定；
每个 `SAMPLE/EDIT`、value sign 和 magnitude 由 ChatGLM2 自己生成。这里不使用条件窗口
过滤、标签、规则回填，也不使用 MLP 选点。

| field 版本 | seq exact | sample exact | 改动样本值 exact | 未改样本值 exact | 选点 P / R | 正例 seq exact |
|---|---:|---:|---:|---:|---:|---:|
| 全轨迹 v1（复制偏置） | 0.17 | 0.738 | 0.212 | 0.941 | 0.210 / 0.213 | 0.00 |
| 全轨迹 v2（changed 权重 10，6k） | 0.14 | 0.478 | 0.546 | 0.453 | 0.327 / 0.657 | 0.00 |
| 全轨迹 v3（22k 数据） | 0.13 | 0.605 | 0.446 | 0.671 | 0.280 / 0.463 | 0.00 |
| 带 header v1（权重 5） | 0.05 | 0.616 | 0.311 | 0.738 | 0.214 / 0.289 | **0.01** |
| prefix v1（22k 数据） | 0.13 | 0.594 | 0.506 | 0.641 | 0.303 / 0.519 | **0.01** |
| prefix + MLP-LoRA v1 | 0.14 | 0.601 | 0.515 | 0.622 | 0.316 / 0.565 | 0.00 |

- “seq exact”要求每个样本 header 和每个新值全部正确。
- “changed 权重 10”有用，但出现明显过改：选点 recall 到 0.66，precision 只有 0.33，
  未改样本值正确率从 0.94 掉到 0.45。22000 条数据改善了平衡，但正例整条轨迹 exact
  仍是 0。
- prefix/MLP-LoRA 增加了约 6.05M/18.93M 可训练参数，但 100 条效果与无 prefix 接近；
  validation 加权损失从 0.7406 变为 0.7306，幅度很小。
- 整条轨迹格式中只有 1/100 正例能全部正确；当前不可用于真实篡改演示。

## 指令模型（未改动，仍可用）

- 已见测试条件 100 条：98/100 exact。
- 未见整句改写 100 条：97/100 exact。
- normal/flood holdout 17 条：13/17 exact。

## PCAP 结论

目前没有纯 ChatGLM2 field 的可用篡改结果；不把之前的空编辑/错误选点 PCAP 当成功演示。
端到端链路、目标发生次数校验、checksum 重建代码可用，等待 field 结果达标。

## 下一步（保持纯 ChatGLM2 的前提下）

1. 换用 ChatGLM2 基座 tokenizer/embedding 作为 field 的数值表示（不是再次做自然语言
   理解；条件仍是结构化参数，只把数字 token 换成基座预训练的数字表示），尝试恢复
   数值比较能力。
2. 在当前 field 表示上做超参/损失曲线与正例重采样检查，重点看整条轨迹 exact，而不是
   token accuracy。
3. 继续扩大正常正常轨迹条件数据；若仍不能学到精确时间定位与加法，则需要用户决定
   是否放宽“field 必须全由 ChatGLM2 完成”的约束。不能自行退回指针/手写规则。

## 2026-12-21 追加：基座 tokenizer 的参数 field

尝试把 field 改用 ChatGLM2 基座 tokenizer/embedding：输入是已经解析好的结构化条件参数
（CONDITION JSON）和 12 个正常采样（TRAJECTORY），输出整条 12 点新值 JSON 列表
（RESPONSE）。没有自然语言用户指令，没有指针头、数值头或规则；条件仍来自指令模型，
轨迹仍由 ChatGLM2 生成。

- 数据：`parameter_field_12`，train/val/test 9260/541/831；source max 263，target max 111。
- 从指令模型 v4 prefix 初始化，继续训练 800 步。
- v1 100 条：格式 0.82，序列 exact 0.31，sample exact 0.638，改动值 exact 0.33，
  未改值 exact 0.797，选点 P/R 0.325/0.320，正例整条 exact 0。
- v2 checkpoint-800（再训练 800 步，总约 1600 步）：格式 0.93，序列 exact 0.33，
  sample exact 0.708，改动值 0.34，未改值 0.919，P/R 0.34/0.335，正例 0。
- v3 checkpoint-800（再训练，总约 2400 步）：格式 **0.99**，序列 exact **0.36**，
  sample exact **0.763**，改动值 0.36，**未改值 0.99**，P/R 0.37/0.365，正例 0。
- 结论：基座 tokenizer 明显改善了格式和“保持正常值”的能力，但没有解决时间选点与改动值。
  模型仍基本复制正常轨迹。

端到端用 v3 checkpoint 在 `normal-26121.pcap` 上尝试时，field 在某一片段输出的 JSON
不是 12 个值，pipeline 直接报错，没有生成可用 PCAP。没有用规则补齐/截断，因为那会
修复模型输出。

当前纯 ChatGLM2 field 的最好结果仍不能满足“正例整条轨迹正确”。没有把此前学习式指针
的 93.7% 选点结果拿来交付，也没有用它替代本路线。
