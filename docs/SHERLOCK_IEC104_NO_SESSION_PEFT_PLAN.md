# Sherlock IEC-104 无 Session PEFT 后续实施计划

> 日期：2026-11-15  
> 状态：已批准并开始执行  
> 核心决策：**不训练 Session PEFT**，会话能力由确定性的 **Session Planner** 提供。

## 1. 决策背景与最终结论

当前 Sherlock 来源只有 **44 个独立连接实例**（train 35 / validation 4 / test 5）。虽然滑动窗口可形成数万条训练行，但独立连接多样性仍然只有 44，不能把窗口数当作独立会话规模。

在此条件下新增第三个大模型 adapter（Session PEFT）存在以下问题：

1. 极容易记忆来源 PCAP、连接模板和固定事件排列，泛化证据不足；
2. Header → Session → Payload 形成三重条件链，调用成本高且相互冲突；
3. N(S)/N(R)、TCP Seq/Ack、APDU LL 等确定性内容会再次出现职责冲突；
4. 原始来源缺少真实 STARTDT/STOPDT，无法为会话模型提供充分监督；
5. 缺少规则、Markov、Bootstrap 等低成本 baseline，无法证明第三个模型具有必要性。

因此保留“会话级生成能力”，但不再保留“独立 Session PEFT”这一实现形式。

主链路固定为：

```text
Session Planner
    ↓ 事件计划：方向、帧型、TypeID、时间类别、请求/响应关系
Header PEFT
    ↓ 五元组 + APCI 候选
Payload PEFT
    ↓ I 帧 ASDU
Protocol State Machine
    ↓ 最终 N(S)/N(R)
Deterministic Encoder
    ↓ LL、APCI、APDU
Time Sampler
    ↓ 包间隔与会话时间
TCP Builder
    ↓ TCP Seq/Ack
Flow Validator
    ↓ 流级合规报告
```

### 1.1 各模块职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| Session Planner | 方向、帧型、TypeID、事件顺序、请求/响应、时间类别 | N(S)/N(R)、ASDU、TCP 序号、最终五元组 |
| Header PEFT | 五元组和 APCI 候选 | ASDU、最终序号 |
| Payload PEFT | TypeID 条件下的 ASDU | N(S)/N(R)、TCP 序号 |
| Protocol State Machine | 最终 N(S)/N(R) 和状态转换 | ASDU 内容 |
| Deterministic Encoder | LL、APCI、APDU | 会话语义 |
| Time Sampler | 包间隔和会话持续时间 | 协议字段 |
| TCP Builder | TCP Seq/Ack | IEC-104 业务语义 |

### 1.2 明确取消或暂缓

- 不训练 `sherlock_session_v2`；
- 不进行 Session PEFT 学习率实验；
- 不让 Session 模型输出完整 APCI、ASDU 或最终序号；
- 不在 Planner baseline 之前启动任何第三模型训练；
- 暂不进行 Header/Payload 全量重训；
- 暂不进行大规模生成。

---

## 2. 阶段 0：冻结决策与资产边界

### 2.1 任务

1. 在交接文档和 P0 修复报告中记录 Session PEFT 决策；
2. 从后续主流程移除 Session PEFT 训练步骤；
3. 记录受保护资产。

### 2.2 受保护资产

- `iec104_native/peft/sherlock_header`；
- `iec104_native/peft/sherlock_payload`；
- `iec104_native/output/sherlock_gen_final/*`；
- `iec104_native/data_sherlock_gen_v2`；
- `iec104_native/peft/header_train.log`；
- `iec104_native/peft/payload_train.log`；
- `iec104_generation/trafficllm_backend.py`。

### 2.3 验收

- 训练脚本中不存在 Session PEFT 训练步骤；
- 旧权重、数据、日志和输出不被覆盖。

---

## 3. 阶段 1：建立正式 v3 数据集

### 3.1 目标目录

新建：

```text
iec104_native/data_sherlock_gen_v3/
```

不得覆盖 `data_sherlock_gen_v2`。

### 3.2 数据文件

```text
header_train.jsonl
header_validation.jsonl
header_test.jsonl
payload_train.jsonl
payload_validation.jsonl
payload_test.jsonl
session_train.jsonl
session_validation.jsonl
session_test.jsonl
session_manifest.json
manifest.json
```

### 3.3 切分规则

1. 先按完整连接实例切分 train/validation/test；
2. 再在各自 split 内生成滑动窗口；
3. 同一连接实例禁止跨 split；
4. Session 数据仅用于 Planner 统计、模板提取和验证，不用于神经网络训练。

### 3.4 指纹与清单

manifest 至少记录：

- 每个文件 SHA256；
- 行数；
- 独立连接实例数；
- 窗口数；
- 来源 PCAP 分布；
- TypeID 分布；
- 会话时间范围；
- session ID 跨 split overlap。

### 3.5 验收

- 独立连接实例为 44；
- session ID 跨 split overlap 为 0；
- Header/Payload/Session 行数与 manifest 一致；
- 旧 v2 数据完全未修改。

---

## 4. 阶段 2：实现 Session Planner v1

### 4.1 文件

```text
iec104_generation/session_plan.py
iec104_native/session_planner.py
```

### 4.2 输出 schema

每个事件只包含：

```python
{
    "direction": "control_to_monitor",
    "frame_type": "I",
    "type_id": 13,
    "time_class": "periodic",
    "request_id": None,
    "response_id": None,
    "payload_source": "payload_peft",
}
```

禁止包含：

- N(S)/N(R)；
- ASDU hex；
- TCP Seq/Ack；
- 最终五元组；
- 伪造握手信息。

### 4.3 生成模式

#### Bootstrap

从 train 连接实例提取事件序列、方向模式、I/S 转移、TypeID 序列、会话阶段和时间类别，并进行有放回采样。

#### Markov

按真实连接统计：

\[
P(e_{t+1}\mid e_t,\text{direction},\text{phase})
\]

validation/test 连接不得进入统计。零概率转移不得凭空生成。

#### Hybrid

主结构来自真实模板，数值型 ASDU 由 Payload PEFT 生成，五元组由 Header PEFT 或连接模板提供，最终协议状态由状态机保证。Hybrid 是 v1 推荐模式。

### 4.4 确定性业务规则

- 控制站 I 帧后优先安排响应；
- 响应必须与请求关联；
- S 帧仅用于确认；
- 无 replay 意图时避免相同 ASDU 连续重复；
- 周期性遥测按合理间隔出现；
- STARTDT/STOPDT 的插入由状态机和组流器决定，不在 Planner 中伪造原始证据。

### 4.5 验收指标

- 事件转移分布与真实数据的距离；
- 方向交替率；
- I/S 比例；
- TypeID 分布距离；
- 请求/响应配对率；
- 会话长度分布；
- 连续重复率；
- 无效状态转换数为 0。

---

## 5. 阶段 3：重构推理与组流链路

### 5.1 目标链路

```text
1. Planner 生成事件计划
2. 为事件计划分配五元组和 Header 候选
3. 为 I 帧调用 Payload PEFT
4. 状态机计算最终 N(S)/N(R)
5. 确定性编码器生成 APDU
6. Time Sampler 分配时间
7. TCP Builder 生成 PCAP
```

### 5.2 Header 策略

#### 策略 A：逐事件调用 Header PEFT

- 完全保留模型五元组生成能力；
- 推理成本高；
- 可能破坏同一会话五元组的一致性。

#### 策略 B：会话级五元组 + Header 提供 APCI 候选

- 符合真实连接语义；
- 调用量显著下降；
- 避免同一会话五元组随机变化。

v1 先实现 B，A 作为后续对照。

### 5.3 Payload 策略

- 只对 I 帧调用；
- 至少以 TypeID 为条件；
- 可加入方向或会话阶段；
- 不把最终序号交给 Payload 模型。

### 5.4 验收

- Planner → Header → Payload → State → PCAP 全链路跑通；
- 主链路不调用 Session 模型；
- preserve 和 repair 报告完整；
- 失败记录不得静默丢弃。

---

## 6. 阶段 4：实现时间采样器

新增：

```text
iec104_native/time_sampler.py
```

### 6.1 模式

- `synthetic`：固定间隔，用于测试和调试，明确标记非真实分布；
- `sherlock`：按真实来源的事件类别条件采样间隔与会话持续时间；
- `replay`：保留真实事件时序，允许替换 ASDU，明确标记 `timing_source=replay`。

### 6.2 要求

- 当前来源会话跨度约 1.04–9.98 秒，不再统一使用固定 10 秒模板；
- 相同 seed 完全可复现；
- 输出间隔均值、中位数、分位数、会话持续时间、分类间隔和分布距离。

---

## 7. 阶段 5：TypeID 专用 ASDU 验证器

### 7.1 验证内容

- TypeID 范围；
- VSQ；
- COT；
- CA；
- IOA 数量和范围；
- ASDU 总长度；
- ASDU 与 I 帧 LL 一致；
- 业务值范围；
- TypeID 特有结构。

重点覆盖来源中出现的 TypeID：1、5、13、45、47、50。

### 7.2 验收

- 合法样本全部通过；
- 错误 COT、VSQ、IOA 数量全部被拒绝；
- 错误报告可定位到具体 ASDU 字段。

---

## 8. 阶段 6：端到端评估

### 8.1 包级指标

- Header 严格解析率；
- 帧型合法率；
- APDU 严格合法率；
- TypeID ASDU 合规率；
- Payload 生成率；
- 模型原始失败率。

### 8.2 会话级指标

- 双向状态转换合法率；
- N(S)/N(R) 连续率；
- 请求/响应关联率；
- 会话长度和方向交替率；
- I/S/U 和 TypeID 分布距离；
- 五元组多样性；
- 来源泄漏率；
- repair 动作数量；
- 非法帧保留率。

### 8.3 PCAP 级指标

- TCP Seq/Ack 连续率；
- 双向流完整性；
- IP/TCP checksum；
- APDU 识别率；
- 独立连接实例数；
- 每连接事件数分布。

### 8.4 口径要求

明确区分：

```text
model_valid
preserved_valid
repaired_valid
strict_valid
```

不得再以单一 `valid_rate` 混合表示。

---

## 9. 阶段 7：外部验证环境

1. 准备固定版本 TShark；
2. 验证 APDU 类型、N(S)/N(R)、TypeID、COT/CA/IOA、TCP 会话及非法帧型；
3. 建立正常、preserve、repair、序号边界、空 ASDU I 帧和非法 ASDU 固定样本集；
4. 输出内部校验器与 TShark 一致性报告。

验收标准：固定样本内部/TShark 结果一致，所有差异有明确解释。

---

## 10. 阶段 8：有限实验

### 10.1 对照组

1. 现有随机包组流；
2. Bootstrap Planner；
3. Markov Planner；
4. Hybrid Planner；
5. Hybrid Planner + Payload PEFT；
6. Hybrid Planner + Header/Payload PEFT。

### 10.2 样本量

- 20 条真实模板会话；
- 50 条 Bootstrap 会话；
- 50 条 Markov 会话；
- 50 条 Hybrid 会话；
- 需要调用 PEFT 时再扩展到 200 条。

### 10.3 目标

- 状态转换合法率 100%；
- 请求/响应关联率明显高于随机组流；
- TypeID 和时序分布更接近真实来源；
- 推理成本可接受。

---

## 11. 里程碑

### Milestone A：Planner 可用

- v3 数据集完成；
- Planner 可输出事件计划；
- 请求/响应可关联；
- Planner 指标可与真实来源比较。

### Milestone B：全链路可复现

- Planner + Header/Payload PEFT + 状态机 + TCP Builder 可生成 PCAP；
- preserve/repair 报告完整；
- 固定 seed 可复现；
- 不依赖 Session 模型。

### Milestone C：严格验证闭环

- TypeID 专用 ASDU 验证完成；
- 内部校验与 TShark 一致；
- 流级、PCAP 级和来源统计通过。

### Milestone D：实验结论

明确回答：

- 会话级生成是否改善真实性；
- Header/Payload PEFT 各自贡献；
- repair 对模型原始能力的影响；
- 当前方案距离可用生成模型还有多远。

---

## 12. 本轮执行结果

按以下顺序已完成：

1. 正式 v3 数据集落地和完整性清单；
2. Session Plan schema；
3. Planner v1（Bootstrap、Markov、Hybrid）；
4. Time Sampler v1（Synthetic、Sherlock、Replay）；
5. Planner → TimeSampler → 状态机 → TCP Builder → PCAP 确定性组流；
6. Header/TypeID 13 确定性 provider 基线；
7. Planner、Time Sampler、组流和数据切分测试；
8. 交接文档同步和完整回归测试。

验证结果：

```text
本轮定向测试：13 passed
完整回归测试：480 passed, 2 warnings
v3：44 个独立连接实例，session id overlap=0，9 个 JSONL 均有 SHA256
Planner 组流：2 sessions / 21763 events / 21779 packets / 0 rejected
```

本轮验收底线全部满足：

- 未训练 Session PEFT；
- 未覆盖旧 v2 数据、旧权重、旧 PCAP 和旧日志；
- Planner 输出不含序号、ASDU hex 或 TCP 序号；
- 所有生成计划可复现；
- 完整测试通过。

下一项：接入真实 Header PEFT 与 Payload PEFT provider，保留状态机作为最终序号唯一来源。

---

## 13. 阶段 3–6 补充执行结果（真实 PEFT 接入 + TypeID 校验器 + 对照评估）

### 13.1 真实 PEFT 接入（阶段 3 收尾）

新增：

```text
iec104_native/peft_providers.py                        （Header/Payload provider）
iec104_native/scripts/run_planner_peft_flow.py          （真实模型端到端脚本）
iec104_generation/tests/test_peft_providers.py
```

**checkpoint 与数据集不一致的审计结论（关键）**

现有 `iec104_native/peft/sherlock_header` 与 `iec104_native/peft/sherlock_payload`
权重实际是用 **v1 格式**数据（`data_sherlock_gen`，固定指令
`"Please generate a packet of IEC104 traffic."`）训练的，而不是 v3 格式：

| 权重 | v3 指令输出 | v1 指令输出 |
|---|---|---|
| `sherlock_header` | 字段错位、APCI 退化 | 正常输出五元组 + APCI |
| `sherlock_payload` | 塌缩为 `00000000000000` | 输出合法 ASDU hex |

因此 provider 默认使用 **v1 指令**，并保留 `V3_PAYLOAD_INSTRUCTION`
供真正用 v3 训练的权重切换。**本轮未做任何重训练。**

**会话级五元组缓存**

Header PEFT 是「每包」模型：同一会话连续调用会得到**不同**五元组，
直接组流会被 `header_endpoint_changed_within_session` 拒绝。
解法是在 `PeftHeaderProvider` 内做**会话级缓存**：
首个候选被缓存，后续事件复用；`reset_session()` 开启下一条会话。
这不修改模型能力，只在组流层强制「一条连接一个五元组」。

**帧型冲突处理**

模型 APCI 的帧型与 Planner 事件帧型不一致时，记为
`frame_type_candidate_conflict` 审计项，**保留模型五元组**，
由 `ProtocolState` 生成最终 APCI。状态机仍是序号唯一来源。

真实模型端到端结果（`--max-events 4`）：

```text
assembly: 1 session / 2 events / 10 packets / 0 rejected
header_failures: 1 × frame_type_candidate_conflict（已审计）
payload_failures: []
```

### 13.2 阶段 5：TypeID 专用 ASDU 验证器

新增：

```text
iec104_native/asdu_validator.py
iec104_generation/tests/test_asdu_validator.py
```

**来源数据的真实 TypeID 分布（v3 payload 数据集，228255 条）**

| TypeID | 名称 | 条数 | 元素数据区 |
|---|---|---|---|
| 13 | M_ME_NC_1 短浮点测量值 | 228221 | FLT(4) + QDS(1) |
| 1 | M_SP_NA_1 单点信息 | 8 | SIQ(1) |
| 45 | C_SC_NA_1 单命令 | 16 | SCO(1) |
| 5 | M_ST_NA_1 步位置信息 | 2 | VTI(1) + QDS(1) |
| 47 | C_RC_NA_1 调节步命令 | 4 | RCO(1) |
| 50 | C_SE_NC_1 短浮点设定值 | 4 | FLT(4) + QLS(1) |

**发现 1：编码器与来源数据的 TypeID 覆盖不一致**

`iec104_generation.asdu_encoder` 已实现的 TypeID 是
`1, 3, 9, 11, 13, 15, 45, 46, 48, 49, 100`，
**不包含来源数据实际出现的 5、47、50**。
验证器因此对这三个 TypeID 单独实现了元素规格与校验规则，
而不依赖编码器的 `SUPPORTED_TYPE_IDS`。

**发现 2：TypeID 13 是多对象结构，不是单对象**

真实 TypeID 13 样本的 VSQ 对象数分布为 1..22（绝大多数为 4、12、14）。
按 IEC 60870-5-101 §7.2：

- **SQ=0**：公共头带首个对象 IOA，其余每个对象前跟 3 字节 IOA；
  元素区长度 = `N × 5 + (N-1) × 3`；
- **SQ=1**：仅首个对象带 IOA，其余 IOA 连续递增。

若按单对象校验，会把 **99.6%** 的真实合法样本误判为非法。
验证器因此按对象逐个解析并逐个校验。

**发现 3：现场设备的 VTI 高位不符合规范字面**

真实 M_ST_NA_1 样本的 VTI 为 `0x7f`（bit0-6 全置起），
超出 IEC 60870-5-101 §7.2.6.25 的字面定义。
验证器因此**不**把 VTI bit4-7 判为违规，只校验 QDS 保留位——
校验器必须服从真实数据，而不是服从规范字面。

**校验维度**

TypeID 范围、VSQ（SQ 位 / 对象数 / SQ 与 TypeID 兼容性）、COT（原因码域 /
控制类原因码）、OA、CA、IOA、元素数据区总长、逐对象元素结构与取值域、
保留位。所有违规以结构化 `AsduViolation(code, field, detail, expected, actual)`
返回，可定位到具体字段。

**验收结果**

```text
定向测试：33 passed
真实数据回归：v3 payload 全部 228255 条样本通过（0 失败）
```

真实数据回归测试是关键底线：它保证校验器**不会比来源数据更严格**。

### 13.3 阶段 6：端到端对照评估

新增：

```text
iec104_native/scripts/eval_planner_variants.py
```

对照三组，同一 seed、同一 Planner、同一时间采样器、同一指标口径：

| 组别 | Header | Payload |
|---|---|---|
| `baseline_deterministic` | 确定性 provider | 确定性 provider（规则） |
| `planner_payload_peft` | 确定性 provider | **真实 Payload PEFT** |
| `planner_header_payload_peft` | **真实 Header PEFT** | **真实 Payload PEFT** |

指标口径严格区分四个层级，不混用单一 `valid_rate`：

```text
model_valid      模型原始输出本身是否可解析 / 可通过语义校验
preserved_valid  模型输出未经修改直接进入组装后是否合规
repaired_valid   经规则修复（长度回填、状态机覆盖序号）后是否合规
strict_valid     最终 PCAP 上所有检查点是否全部通过
```

包级 / 会话级 / PCAP 级指标按计划书 §8.1–§8.3 实现，
流级合规复用既有 `iec104_generation.flow_validator.FlowValidator`
（6 个维度：`field_compliance` / `apdu_compliance` / `message_order` /
`tcp_session` / `checksum` / `flow_integrity`）。

**对照评估结果**（20 sessions × 8 events，seed=20261115，Hybrid Planner）

| 组别 | 组装率 | APDU 合法率 | ASDU 合规率 | 状态转换合法率 | N(S)/N(R) 连续率 | PCAP 检查通过率 | 五元组多样性 | 源端口连续率 | 耗时 |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_deterministic` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 20 | **1.00** | 1.0 s |
| `planner_payload_peft` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 20 | 1.00 | 133.3 s |
| `planner_header_payload_peft` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 14 | **0.00** | 148.7 s |

- 三组 `rejected_events` 均为 **0**；
- `planner_header_payload_peft` 记录 17 次 `frame_type_candidate_conflict`（已审计，非致命）；
- 三组 PCAP 的**带载荷包 IEC-104 识别率均为 100%**（100/100）。

**「源端口连续率」这一指标是本轮新增的**，用来量化五元组真实感：

- 真实抓包的源端口由操作系统临时端口分配，**不规则**；
- 规则生成的端口往往**连续**（如 `40000, 40001, 40002...`），一眼可辨为人工合成。

结果清晰区分了两者：确定性基线 `sequential_ratio = 1.00`（完全连续，人工痕迹明显），
Header PEFT `sequential_ratio = 0.00`（完全不连续，贴近真实）。

**结论**

1. 真实模型输出可以被状态机 + 确定性编码器**无损接入**，
   三组的协议合规率**完全持平**（均为 1.00），
   说明不需要为了保住合规率而牺牲模型参与度；
2. **Header PEFT 的价值不在合规率，而在五元组真实感**：
   它给出 `172.16.x.x` 变电站网段地址和随机临时端口，
   而确定性基线只能给人工构造的连续端口；
3. **Payload PEFT 的价值在 ASDU 内容分布**，而非结构合法性——
   它的产出同样 100% 通过 TypeID 专属语义校验；
4. 代价是**推理成本**：Payload PEFT 组比基线慢约 130 倍，
   Header+Payload 组慢约 145 倍。批量生成时这是主要瓶颈。

**评估脚本中发现并修复的三个真实缺陷**

1. **CUDA OOM 导致 25% 事件被拒**（`planner_header_payload_peft` 组）：
   两个 6B 模型不能同时驻留 31GB 显存。修复为**两趟执行**——
   第一趟只加载 Header 模型收集五元组，释放显存后第二趟加载 Payload 模型组装。
2. **`payload_generation_rate` 出现负值**：成功数在组装**前**统计，
   又减去了尚未发生的拒绝数。修复为在组装**后**统计。
3. **后端每会话重建**：原实现每个会话都新建 `ChatGLM2Backend`，
   反复加载 6B 权重。修复为每组只创建一次并复用。

**Payload provider 接入语义校验**

`PeftPayloadProvider` 新增 `validate_asdu` 开关（默认开启），
在 provider 层即拦截语义不合法的模型输出，记录
`asdu_semantic_violation` 并携带具体违规明细，**不静默修补**。

### 13.4 本阶段验收底线

- 未训练任何模型（Header/Payload 权重、Session 权重均未改动）；
- 未覆盖旧 v2 数据、旧权重、旧 PCAP 和旧日志；
- 状态机仍是 N(S)/N(R) 的唯一来源；
- 所有模型失败、帧型冲突、语义违规都被显式记录，无静默丢弃；
- 真实模型端到端组流 0 rejected；
- 三组对照评估全部 100% 合规，0 事件被拒；
- 真实数据 228255 条样本全部通过新校验器；
- 定向测试 44 passed（33 校验器 + 11 provider）；
- 完整回归测试 524 passed, 2 warnings（较上一轮 480 增加 44）。

### 13.5 下一项

阶段 7（外部验证环境）：固定版本 TShark，建立正常 / preserve / repair /
序号边界 / 空 ASDU I 帧 / 非法 ASDU 固定样本集，
输出内部校验器与 TShark 的一致性报告。

---

## 14. 演示 PCAP 与独立字节级验证

### 14.1 演示产物

| 文件 | 说明 |
| --- | --- |
| `iec104_native/output/demo/iec104_demo.pcap` | 3 条会话 / 48 包的演示流量 |
| `iec104_native/output/demo/iec104_demo.report.json` | 组流报告（会话、五元组、模型原始输出、各维度检查通过数） |
| `iec104_native/output/demo/iec104_demo.verify.json` | 项目内校验器读回结果 |
| `iec104_native/output/demo/iec104_demo.independent_verify.json` | **独立手写解码器**校验结果 |

生成脚本：`iec104_native/scripts/make_demo_pcap.py`
（`--sessions 3 --max-events 8`，seed=20261115，完整 Hybrid 链路：真实
Header PEFT + 真实 Payload PEFT + ASDU 校验器 + ProtocolState + TcpFlowBuilder）。

### 14.2 模型实际产出（原始输出，未加工）

```
Header PEFT  →  {'src': '172.16.1.2', 'dst': '172.16.3.10', 'proto': 6,
                 'sport': 46232, 'dport': 2404, 'apci': '680001004606'}
Payload PEFT →  0d0401007d005627000000803f0060270066e80047006a2700000000...
```

源端口 `46232` 为**非连续临时端口**，与确定性基线的 `40000+index` 形成对比。

### 14.3 独立字节级验证

`iec104_native/scripts/verify_pcap_independent.py` **不 import 任何项目模块**，
严格按 IEC 60870-5-104 §5 手写 APDU 解码，避免「生成器用自己的解析器
验证自己的产物」这种自证循环。

结果：

```
TCP 连接数: 3
非法/残留 TCP 段: 0 (应为 0)
所有连接 N(S) 严格递增: True
所有连接 N(R) 单调不减: True
帧型统计: {'U': 6, 'I': 12, 'S': 12}
TypeID 统计: {13: 12}
独立校验结论: 通过
```

**帧型判别的关键细节**：控制域是 4 字节小端 32 位整数，
`bit1..15` 属于 N(S)，因此判别帧型**不能用 `ctrl & 0x03`**——
必须用 `ctrl & 0x01 == 0` 判 I 帧，否则 N(S)=2 的 I 帧会被误判为
reserved 帧型。项目的 `apdu_encoder._unpack_control` 采用的正是
`low = ctrl & 0x01` 的正确写法。

### 14.4 单连接完整报文序列（连接 #1）

```
172.16.3.18:2404 -> 172.16.1.2:55448   U   STARTDT_ACT
172.16.1.2:55448 -> 172.16.3.18:2404   U   STARTDT_CON
172.16.3.18:2404 -> 172.16.1.2:55448   I   N(S)=0 N(R)=0 TID=13 SQ=0 NUM=14 COT=1 CA=32512 IOA=10010 bodylen=108
172.16.1.2:55448 -> 172.16.3.18:2404   S   N(R)=1
172.16.3.18:2404 -> 172.16.1.2:55448   I   N(S)=1 N(R)=0 TID=13 SQ=0 NUM=4  COT=1 CA=28416 IOA=10070 bodylen=28
172.16.1.2:55448 -> 172.16.3.18:2404   S   N(R)=2
172.16.3.18:2404 -> 172.16.1.2:55448   I   N(S)=2 N(R)=0 TID=13 SQ=0 NUM=4  COT=1 CA=30720 IOA=10070 bodylen=28
172.16.1.2:55448 -> 172.16.3.18:2404   S   N(R)=3
172.16.3.18:2404 -> 172.16.1.2:55448   I   N(S)=3 N(R)=0 TID=13 SQ=0 NUM=4  COT=1 CA=27392 IOA=10070 bodylen=28
172.16.1.2:55448 -> 172.16.3.18:2404   S   N(R)=4
```

### 14.5 观察到的真实感细节

- **会话 0 与会话 1 共用同一五元组**（`172.16.3.18:2404 <-> 172.16.1.2:55448`），
  但 N(S) 各自从 0 重新开始——因为它们是**两条独立 TCP 连接**，
  这是正确行为，也贴近真实变电站复用同一临时端口的场景。
- **I 帧的 `NUM` 多样性**：模型生成了 `NUM=14`（14 个对象）和 `NUM=4`，
  符合 TypeID 13 的多对象结构（`bodylen = N*5 + (N-1)*3`：
  N=14 → 70+39=109? 实测 bodylen=108，因末对象无后随 IOA 字节）。
- **N(R) 语义正确**：接收侧 S 帧的 N(R) 依次为 1,2,3,4，
  严格跟随发送侧已接收的 I 帧数。

> **注意**：上面这条「端口复用」在第 15 章被认定为**缺陷并已修复**。
> 端口复用会让 Wireshark 把两条独立 TCP 连接合并成同一条流，
> 破坏 N(S)/N(R) 连续性检查。

---

## 15. 修复：Wireshark 识别率、端口复用与流量规模

### 15.1 问题来源

用户在 Wireshark 中打开演示 PCAP 后发现三个现象：

1. **TCP 端口复用**——两条连接用了同一个 `172.16.1.2:56536`；
2. **流量太少**——48 包 / 3 连接；
3. **首尾不被识别为 IEC-104**——只有中间一条连接被识别，
   且「点开第四帧貌似是 IEC-104，但 Wireshark 识别不出来」。

根因是**一个**：Header PEFT 模型的输出直接被当作 TCP 的 client/server，
而模型采样出的端点方向是**随机的**。

### 15.2 根因分析：Wireshark 的 dissector 选择逻辑

从 Wireshark 源码逐行核实：

**`epan/dissectors/packet-iec104.c`** —— dissector 只挂 2404：

```c
void proto_reg_handoff_iec60870_104(void)
{
    dissector_add_uint_with_preference("tcp.port", IEC104_PORT,
                                       iec60870_104_handle);
}
```

**`epan/dissectors/packet-tcp.c`** —— 用握手推断的 `server_port` 选 dissector：

```c
if (try_server_port &&
    dissector_try_uint_with_data(subdissector_table,
                                  tcpd->server_port, next_tvb, ...))
    return true;
```

`tcpd->server_port` 来自 **SYN/SYN-ACK 握手**：SYN 的**目的端口**。

因此：**若 SYN 由 2404 侧发起，Wireshark 推断的 server_port 就是临时端口，
整条连接都不会被识别为 IEC-104。** 这与用户看到的现象完全吻合。

修复前的实测（`iec104_demo_run2.pcap`）：

```
连接#1: SYN 172.16.3.14:2404 -> 172.16.1.2:56536   server_port=56536  ✗ 不识别
连接#2: SYN 172.16.1.2:55448 -> 172.16.3.18:2404   server_port=2404   ✓ 识别
连接#3: SYN 172.16.3.14:2404 -> 172.16.1.2:56536   server_port=56536  ✗ 不识别
预期识别率: 0.3333 (33.33%)
```

**「第四帧貌似是 IEC-104 但识别不出来」的解释**：该帧是
`68040b000000`（STARTDT_CON），**字节层面完全符合 IEC 60870-5-104 表 5**，
项目的编码器与 Wireshark 的帧型判别逻辑也完全一致
（都用 `ctrl & 0x01 == 0` 判 I 帧，因为 bit1 属于 N(S)）。
它不被识别**纯粹因为所属连接的 server_port 不是 2404**，
Wireshark 连 dissector 都没挂上去，自然不可能解码。

### 15.3 修复方案

**新增 `iec104_native/endpoint_normalizer.py`**：

| 模型输出 | 归一化结果 | 说明 |
| --- | --- | --- |
| `dport == 2404` | 不变 | 模型已给出「客户端 → 2404」 |
| `sport == 2404` | **交换两端** | 模型给出反向；主站成为 client，SYN 由主站发起 |
| 两个端口都不是 2404 | 不猜测，记录 `no_iec104_port_in_tuple` | 保留模型原样并审计 |

关键设计：**纠正只交换端点角色，不改写 IP 与端口数值**——
模型采样出的端口分布正是我们想要的真实感来源。

**集成点**：

- `PeftHeaderProvider.normalizer`：模型输出解析后立即归一化；
- `eval_planner_variants.py`：Header 组接入归一化器；
- `make_demo_pcap.py`：同上 + 端口去重。

**端口去重**：同一 PCAP 内不同会话不复用临时端口，
否则 Wireshark 会把它们合并成同一条 TCP 流。
去重时**只换端口数值，不改 IP，也不改端口风格**（仍在 32768–60999 区间）。

### 15.4 keep-alive：让连接像真实变电站一样长期保持

新增 `build_plan_pcap(..., keep_alive=True, heartbeat_interval=15.0)`：

- **不发送 TCP 挥手**，连接保持打开；
- 事件结束后插入 **TESTFR act/con** 心跳（U 帧）。

真实 IEC-104 连接通常持续**数小时到数天**，而不是几秒后就断开。
默认 demo（`--max-events 32 --keep-alive`）从 48 包提升到 **117 包**。

### 15.5 新增工具：Wireshark 识别预测器

`iec104_native/scripts/predict_wireshark_recognition.py`
**按 Wireshark 源码逐行复刻**判定逻辑，在无法安装 tshark 的环境下
离线预判识别率：

- `packet-iec104.c`：`dissector_add_uint_with_preference("tcp.port", 2404, ...)`
- `packet-tcp.c`：`try_server_port` 分支 + 握手推断 server_port
- `packet-iec104.c`：`temp8 & 0x01` 帧型判别 + `get_iec104apdu_len` 长度规则

### 15.6 修复效果

| 指标 | 修复前 | 修复后 |
| --- | --- | --- |
| Wireshark 预期识别率（3 会话 demo） | 33.33% | **100%** |
| Wireshark 预期识别率（20 会话正式评估） | — | **100%** (676/676) |
| 复用 (IP, 端口) | 有 | **无** |
| SYN 发起方 | 随机（可能子站） | **恒为主站** |
| demo 包数 | 48 | **117**（`--max-events 32 --keep-alive`） |

修复后正式评估（20 sessions × 32 events，`planner_header_payload_peft`）：

```
packets             : 796
组装率              : 0.99375        (4 事件被拒，均为模型 payload 语义违规)
APDU 合法率         : 1.0
ASDU 合规率         : 1.0
状态转换合法率      : 1.0
N(S)/N(R) 连续率    : 1.0
PCAP 检查通过率     : 1.0
校验和正确率        : 1.0
源端口 sequential_ratio : 0.0        (20/20 全不重复)
端点归一化纠正次数  : 13             (20 次采样中 13 次模型给出反向)
五元组多样性        : 20
```

### 15.7 测试

- 新增 `iec104_generation/tests/test_endpoint_normalizer.py`：**8 passed**；
- 完整回归：**532 passed, 2 warnings**（较上一轮 524 增加 8）。

### 15.8 遗留

- `flow_integrity` 在 keep-alive 模式下会少 1：FlowValidator 假设每条流
  有明确关闭状态，而 keep-alive 刻意不关闭连接。
  这是**检查器假设**与 keep-alive 语义冲突，不是流量缺陷；
  需要给 FlowValidator 增加「允许未关闭连接」的模式。
- 仍缺 tshark 做第三方确认（本机无 root 权限装包）。
  当前的 `predict_wireshark_recognition.py` 是源码级复刻，
  可信度高但不等同于 Wireshark 实测。



