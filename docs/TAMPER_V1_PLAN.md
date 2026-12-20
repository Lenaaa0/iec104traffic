# IEC-104 篡改轨迹条件生成实验计划（v1）

日期：2026-12-17  
项目：`/root/autodl-tmp/users/zln/workspace/trafficLLM`  
工作分支：`tamper-generation`  
本轮目标：让**新的统一指令模型**理解中文篡改需求并输出条件，再让**新的 ChatGLM2-6B 条件轨迹模型**根据“条件 + 正常轨迹”生成篡改轨迹，最终形成正常/篡改两份 PCAP 用于对比。

> **执行状态（2026-12-18，阶段交接）**：指令模型已达成（篡改测试 98/100，未见改写 97/100）；条件轨迹 field 模型尚未达成（最优语法约束版本正例 exact 1.2%，端到端 field 输出为空）。已尝试编辑列表、区间+值、全 28 层 LoRA、22000 条 scale 数据和文本级 12 点模型；失败分析与复跑命令见 `docs/TAMPER_V1_HANDOFF.md` 和 `reports/tamper_v1_2026-12-17/README.md`。本轮是阶段交接，不是完成验收。

> **2026-12-20 追加约束**：用户明确 field 篡改轨迹生成必须由 ChatGLM2 完成；已停止“只让 ChatGLM2 解析条件、由学习式指针/数值头生成”的路线。纯 ChatGLM2 field 改用整条目标通道轨迹输出，fix attention mask，并尝试 changed-weight、22000 条数据、prefix、MLP-LoRA；结果仍不可用，详见 `reports/tamper_v1_2026-12-17/PURE_CHATGLM2_FIELD.md`。

## 0. 基线与隔离约定

- 现有代码已推送到 `origin/main`：
  - `8ecbd12`：`洪泛+端口扫描`
  - `40dd7cc`：`洪泛+端口扫描：补齐线缆配置参数`
- 基线全量测试：`967 passed, 1 warning`（2026-12-17，训练机）。
- 本轮所有新代码放入 `iec104_native/tamper/`，不修改现有 normal/flood/portscan 生成入口及旧评测逻辑。
- 新权重只写入新目录 `iec104_native/output/tamper_v1/`；旧权重（`scene.pt`、instruction adapters 等）不覆盖。
- 新指令适配器建议从 ChatGLM2-6B 基座新建，不覆盖 `instruction_unified/adapter*`。
- 数据写入 `datasets/tamper_iec104_v1/`，不修改原始 SANDI/SHERLOCK 文件。
- Git 提交只包含新代码、文档、测试和小型摘要；数据、权重和大型报告不入库。

## 1. 模型分工

### 1.1 统一指令模型（新权重）

输入：一行中文需求（普通/洪泛/篡改）。  
输出：一行 JSON。篡改任务的字段：

```json
{"type":"tamper","op":"set","ca":1,"type_id":36,"ioa":50101,
 "start_ms":200,"end_ms":800,"value":95.0}
```

- `op`：`set`（改为绝对目标值）或 `add`（在窗口内增加/减少一个数值）。
- `type_id`：第一版支持 9/13/34/36 四类模拟量测点。
- 时间单位为毫秒（`start_ms`/`end_ms`）；时间基准统一为正常抓包中第一个 IEC-104 I 帧的相对时间，区间为 `[start_ms, end_ms)`。
- 目标测点在 v1 中以显式 `ca`、`type_id`、`ioa` 指定；自然语言点名的点表映射作为后续扩展，不在 v1 用规则兜底。
- 指令模型必须自己输出现场条件和 JSON；不使用正则/规则修正模型结果。

### 1.2 条件轨迹模型（新权重）

输入：指令模型给出的篡改条件 + 正常目标测点轨迹。  
输出：该测点轨迹的编辑序列（事件索引 + 新值）。

- 正常目标测点轨迹来自正常 capture；v1 固定为单条会话、单个目标测点。
- 上下文按目标测点采样位置切成固定 24 点片段；推理时对全部片段运行，模型自己根据全局时间戳决定某片段内哪些点应被修改。
- 模型输出可包含零个或多个编辑；程序只做协议编码、索引应用和校验，不替模型选时间、不改写/补全模型值。
- 另存一份“按模型输出回填后”的篡改 PCAP；非目标报文字节保持不变。

## 2. 数据构造

### 2.1 指令数据集

目录：`datasets/tamper_iec104_v1/instruction/`

- `train.jsonl`、`validation.jsonl`、`test.jsonl`、`holdout.json`、`manifest.json`。
- 训练语料包含三类：
  - 复用的 normal/flood 需求（使用新提示词重新写入，保留原语义）；
  - 由正常轨迹条件生成的篡改需求，覆盖 `set`/`add`、四类 TypeID、不同 CA/IOA、毫秒和秒表达、中英文数字、口语化改写；
  - 少量应当拒答/输出 `null` 的不可判定或越界条件。
- 切分：normal/flood 沿用已有训练与验证来源；篡改训练/验证/测试条件来自正常数据 group 0/1/2，测试目标轨迹与训练轨迹不重叠。
- 模板/措辞：训练与验证使用已见改写；测试分为 `test`（已见改写、测试条件）和 `test_phrases`（训练中未出现的两种整句改写，同一测试条件），分别报告。

### 2.2 条件轨迹数据集

目录：`datasets/tamper_iec104_v1/trajectory/`

每条样本保留可读字段和训练所需 token：

- `id`、`split`、`source_group`、`flow_id`、`station`；
- `condition`：`op`、`ca`、`type_id`、`ioa`、`start_ms`、`end_ms`、`value`；
- `target`：`ca`、`type_id`、`ioa`；
- `baseline`：该片段的目标测点采样点列表，每点含 `idx`、`t_ms`、`value`、`quality`；
- `edits`：参考编辑列表，每项含 `idx`、`old_value`、`new_value`；
- `tokens`：送入条件模型的条件+基线 token 序列，以及只覆盖输出编辑段的标签序列。

生成规则：

- 仅使用方向为 server→master、quality 为 0 的 TypeID 9/13/34/36 测点；
- 每个测点按出现顺序切 24 点片段；
- 条件窗口长度与位置同时覆盖正例和负例；正例包含窗口内不同数量的点，负例包含窗外窗口和落在采样空隙中的窗口；
- 篡改标签由数据构造器离线生成：`set` 替换为条件值，`add` 加上有符号偏移；超出协议字段表示范围的候选直接丢弃；
- 训练/验证/测试按正常数据 group 0/1/2 分隔，不按窗口随机打散。
- 当前已构建规模：train/val/test = 6000/400/600 条轨迹样本，四类 TypeID 各 1500/100/150 条，正例率 75%；指令训练集为 6000 条篡改 + 2658 条 normal/flood。

### 2.3 数据校验门

构建完成后必须检查：

1. 训练/验证/测试的来源 flow 不重叠；
2. 每条输入的 `target` 与 `condition` 一致；
3. `edits` 时间均由条件窗口和基线时间推导，人工抽查；
4. token 序列可逆、标签只在输出段出现；
5. 所有正/负例比例、类型/操作分布写入摘要；
6. 小规模手工样例能通过编码器/解码器回读。

## 2.4 当前实现位置

- 数据结构与 token 定义：`iec104_native/tamper/schema.py`
- 正常事件读取与片段切分：`iec104_native/tamper/normal_source.py`
- 条件轨迹数据：`iec104_native/tamper/build_trajectory_dataset.py`
- 统一指令语料：`iec104_native/tamper/instruction_corpus.py`
- 条件模型与训练：`iec104_native/tamper/field_model.py`、`train_field.py`
- 条件模型评测：`iec104_native/tamper/evaluate_field.py`
- 指令模型评测：`iec104_native/tamper/score_instruction.py`
- PCAP 解析/回填/端到端：`iec104_native/tamper/pcap_channel.py`、`run_tamper.py`
- 数据说明：`datasets/tamper_iec104_v1/README.md`

## 3. 条件模型 token 约定（v1 草案）

- 沿用已有 0..255 字节 token 和 FIELD 特殊 token 编号，新增 `TAMPER_START`、条件/基线/输出分隔符、`OP_SET`、`OP_ADD`、`SAMPLE`、`EDIT` 等特殊 token。
- 目标值/基线值的数字部分用与现有字段模型一致的符号+绝对幅度编码；时间用 4 字节毫秒整数。
- 输出段只有 `EDIT idx value ... OUTPUT_END`，不预测基线结构，不读取基线标签。
- 训练损失只计算输出段；推理用贪心解码，不按真实标签限制索引或数值。
- 第一版不使用规则将条件窗口映射为样本索引；采样索引的选取完全由模型完成。

## 4. 训练和验收顺序

1. 构建并校验指令数据集；
2. 训练统一指令模型 v4（新目录），先评价 JSON 合法率、核心条件字段准确率、篡改条件精确匹配率；
3. 构建并校验条件轨迹数据集；
4. 训练条件轨迹模型（从 `scene.pt` 初始化尝试，失败则从基座新建），对比新初始化/数据规模；
5. 用 gold 条件评测条件轨迹模型，再用指令模型预测条件做端到端评测；
6. 用真实模型输出的编辑结果回填正常 PCAP，做协议/语义检查，输出正常/篡改对照与报告；
7. 若效果不足，优先增加数据、训练步数、模型容量（LoRA/全参数范围）、copy/索引机制或改换输入粒度，不引入规则修复。

## 5. 评价指标

### 5.1 指令模型

- JSON 合法率；
- 任务类型正确率；
- 篡改核心字段准确率：`op`、`ca`、`type_id`、`ioa`、`start_ms`、`end_ms`、`value`；
- 条件完全匹配率（数值按 JSON 语义比较）；
- 正常/洪泛旧任务回归；
- 测试措辞与训练措辞分开报告。

### 5.2 条件轨迹模型

- 输出格式合法率；
- 编辑集合精确率/召回率/F1；
- 编辑索引完全一致率；
- 新值完全一致率（按字段量化后）；
- 无编辑条件的最佳空输出率；
- 按 `set`/`add`、TypeID、片段内命中数量分层；
- 原始模型输出与模型+格式约束分别报告，禁止结果修补。

### 5.3 PCAP 端到端

- 正常/篡改 PCAP 均能被独立解码器解析；
- 篡改前后差异只出现在模型选中的目标测点字段；
- 报文数量、方向、TCP 时序不被改变；
- 对比正常/篡改序列的目标测点轨迹，核对修改点与模型输出一致；
- 记录 replay/检测/决策对比接口；物理状态变化需闭环环境，离线阶段只声明观测轨迹变化。

## 6. 风险与替代方案

| 风险 | 首选应对 | 备选 |
|---|---|---|
| 指令模型抄错目标值/时间 | 增加同结构数据、增加 epoch、提高序列覆盖 | 换 LoRA 指令模型；公开说明失败率 |
| 条件模型不会定位时间 | 增加负例、时间边界抖动、完善时间 token | 增加上下文通道信息/片段大小对比；换用 LoRA 规模 |
| 条件模型输出值不精确 | 增加 copy/索引输出格式的监督、更多样本 | 改用直接条件值 copy 的模型头、增加训练步数 |
| 归一化/非归一化数值范围冲突 | 严格按 TypeID 字段格式监督，限制标签构造范围 | 仅训练 34/36 再扩展 |
| 权重/旧代码回归 | 新目录、新分支、旧入口测试 | 回退当前分支提交，保留旧权重 |
| 本窗口未完成 | 所有脚本、数据、日志可复跑，写 HANDOFF | 下一窗口从 manifest 继续 |

## 7. 交付物

- 数据：`datasets/tamper_iec104_v1/`（manifest、train/val/test、tokenized 缓存、示例）；
- 代码：`iec104_native/tamper/` 下数据、训练、评测、推理、回填模块；
- 权重：`iec104_native/output/tamper_v1/` 下新指令适配器、新条件模型及训练状态；
- 评价：`reports/tamper_v1_2026-12-17/`；
- 交接：`docs/TAMPER_V1_HANDOFF.md`（记录实际完成度、失败尝试、下一步）。
