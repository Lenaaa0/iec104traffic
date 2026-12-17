# IEC-104 篡改轨迹条件生成 v1 阶段报告

日期：2026-12-18（跨 12-17/12-18）  
工作分支：`tamper-generation`  
结论：**指令模型已可用；条件轨迹模型（本轮核心）尚未达到可用的精确编辑能力，不能把当前结果当作成功的篡改生成器。**  
本轮所有失败尝试、最佳权重、数据与复跑方式均已保留，可直接接班。

## 1. 基线与隔离

- 现有代码已推送到 `origin/main`：
  - `8ecbd12` `洪泛+端口扫描`
  - `40dd7cc` `洪泛+端口扫描：补齐线缆配置参数`
- 新工作分支：`tamper-generation`，代码已推送到 GitHub。
- 旧全量测试：`967 passed`；本轮加入新模块后的全量测试：`989 passed, 1 warning`。
- 旧权重未被覆盖；`scene.pt` 哈希仍为
  `00e0e43402e5bb7be5fca23db63bb37ce385434a2f5e8fbe0baf654b23c8057c`。
- 新权重只写入 `iec104_native/output/tamper_v1/`。

## 2. 数据（已构建）

路径：`datasets/tamper_iec104_v1/`

- 官方条件轨迹：
  - 正常数据 group0/1/2 分别为 train/validation/test，无 flow 交叉。
  - train/validation/test = 6000/400/600 条，四类 TypeID 各 1500/100/150 条，正例约 75%。
  - 目标通道为 server→master、quality=0 的 TypeID 9/13/34/36 测点；固定 24 点片段。
  - 时间基准：flow 中第一个 IEC-104 I 帧；区间 `[start_ms,end_ms)`。
  - token 最大 409，未超过 512 上下文。
- 指令语料：
  - train：6000 条篡改 + 2658 条 normal/flood。
  - validation：400 篡改 + 88 normal/flood。
  - test：600 篡改 + 17 条旧 normal/flood holdout。
  - `test_phrases.jsonl`：同样的 600 个测试条件，但整句使用训练中未出现的两种改写。
- 额外实验数据：
  - `trajectory_range/`：把编辑列表改为“一个连续区间+区间内新值”的 6000/400/600 版本。
  - `trajectory_range_scale/`：额外 16000 条 group0 样本（50% 正例），合并为 22000 条训练数据。
  - `text_field_12/`：文本级条件模型，每条 24 点轨迹拆成两个 12 点片段，训练 9260 条。
- 数据集说明：`datasets/tamper_iec104_v1/README.md`。

监督标签是离线构造器生成的合成标签，**推理时没有把条件窗口、真实编辑或标签交给程序做修正**。语法解码约束与内容规则严格区分，见 §5。

## 3. 指令模型（新权重，成功）

模型：`iec104_native/output/tamper_v1/instruction_unified_v4/`
（从 ChatGLM2-6B 基座新训练，2 epoch，41 分 33 秒，训练损失 0.043）。

| 评估集 | JSON 合法 | 完全匹配 |
|---|---:|---:|
| 篡改测试条件 100 条（已见改写） | 100% | **98/100** |
| 篡改测试条件 100 条（未见整句改写） | 100% | **97/100** |
| 旧 normal/flood holdout 17 条 | 100% | **13/17** |
| normal/flood 快速 10 条 | 100% | 9/10 |

未见改写下，`op/ca/type_id/ioa/value` 的逐字段正确率均为 100%，错误主要落在 `start_ms/end_ms` 边界（分别为 98%/99%）。该模型已证明能作为篡改条件模型。

## 4. 条件轨迹模型（未达可用）

所有模型输入都是指令模型的条件 JSON + 正常目标通道轨迹。模型必须自己选时间、选样本和生成新值。

| 版本 | 结构/训练 | 测试（100 条） | 结论 |
|---|---|---|---|
| v1 | 自定义字段 token，编辑列表，2000 步 | 原始格式合法 61%，正例 exact **0%**，负例 exact 31.6% | 数值可生成，但定位和停止很差 |
| v2 | 继续训练到 8000 步 | 原始格式合法 28%，总 exact 0% | 生成了正确值但持续生成到片段末尾，不停止 |
| v3 | 区间+值格式，格式约束解码，3000 步 | 格式 100%，总 exact 4%，正例 1.2%，负例 15.8% | 格式问题消除，定位仍差 |
| **v4** | **全 28 层 LoRA，区间+值，格式约束** | **格式 100%，总 exact 6%，正例 1.2%，负例 26.3%** | **当前最有信息量的 field checkpoint，但仍不可用** |
| v5 | v4 继续在 22000 条 scale 数据上训练 | 验证损失未改善（最低观察 1.409 vs v4 1.255），中止 | 数据量不是唯一瓶颈 |
| text v2 | 文本条件模型，12 点片段，600/2315 步 | 格式 99%，总 exact 27%，正例 0%，负例 75% | 严重偏向输出空编辑，训练未完成 |

当前可用权重路径：
- 指令：`iec104_native/output/tamper_v1/instruction_unified_v4/model.safetensors`
  SHA-256 `c16c5d48791a85e36bf01b04eb2498678d905f1202aed315b70e4ec6e81693f1`
- 最优 field：`iec104_native/output/tamper_v1/trajectory_model/tamper_field_v4_all_lora.pt`
  SHA-256 `8591716e01b9d4fd26ab72dde0b6969e500542f6bdc84ff56f32954ee242af73`
- 原始（未语法约束）v4：格式合法 40%，总 exact 5%，正例 **0%**。
- 文本 field：`iec104_native/output/tamper_v1/text_field_v2/`，只训练了 600/2315 步。

已尝试但未解决的问题：
- 编辑列表会继续生成、无法停止；
- 区间格式学会了格式，但起止样本位置常常错误；
- 增大 LoRA 容量、扩大数据、继续训练都没有达到可用精确率；
- 文本级模型在 600 步时基本学会了“输出空列表”，但未学会正例。

## 5. 约束与边界

- 采用过的确定性操作：PCAP 解析、字段/时间 token 格式化、协议编码、校验和重建、JSON 解析、语法级解码约束（只限制合法字段/区间形式，不读取条件窗口决定答案）。
- 没有采用：按条件窗口过滤模型编辑、按标签修正值、规则补齐、失败后回退。
- 最优数字使用**语法约束解码**。若只看原始生成，field 模型更差。语法约束不替代语义学习，但必须在论文中单列。
- `run_tamper`/`run_tamper_text` 会把模型输出直接施加到正常 PCAP，并做校验和、时间戳、目标出现次数检查；未改动的基线不会被静默修复。

## 6. 端到端 PCAP

正常 PCAP 使用当前正常生成路径产物：
`reports/quality_audit_2026-12-12/captures/normal-26121.pcap`

两次端到端尝试（指令模型正确解析出 `add 200`、目标 `CA=302/TypeID=36/IOA=50301`、窗口分别为 1000–1400 ms 和 0–5000 ms）中，**field 模型在全部片段上输出了空编辑**，因此生成的“tampered”PCAP 与正常文件内容一致，不能作为成功演示。报告保留在：

- `iec104_native/output/tamper_v1/demo/normal_tampered_add.report.json`
- `iec104_native/output/tamper_v1/demo/normal_tampered_all_window.report.json`

这直接暴露了当前 field 模型的可用性不足，不建议拿这两份 PCAP 宣称篡改成功。

## 7. 下一步（按优先级）

1. 先解决 field 模型的时间定位：把“选择起止样本”和“生成新值”分解为两个可评估任务，或把起止位置做成指针/分类头，再保留 ChatGLM2 语义表示；不用规则窗口映射。
2. 文本级字段模型尚未训练完：从 `text_field_v2` 的第 600 步继续到完整 epoch，并专门重采样正例/负例；但这需要进一步验证。
3. 在正常生成器产出样本的分布上补充训练（当前实际 demo 是 normal 生成器 PCAP，field 训练来自真实事件轨迹，存在分布差异）。
4. 解决后再做完整 600 条 field 测试、独立 TShark 校验与正常/篡改重放对照；当前不要把 100 条抽样或语法约束结果当成最终论文指标。
5. 现阶段不修改 `scene.pt` 或旧 adapter；继续使用新目录。

## 8. 复跑与交接

详见 `docs/TAMPER_V1_HANDOFF.md`。
