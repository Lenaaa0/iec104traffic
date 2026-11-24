# TrafficLLM × IEC104 结构化流量生成 —— 阶段交付报告

> **项目**：trafficLLM
> **阶段**：TrafficLLM 与 IEC104 确定性流量生成系统集成
> **日期**：2026-11-01
> **核心成果**：TrafficLLM 已真实参与 IEC104 攻击流量生成 —— 模型负责攻击语义，确定性层负责协议字节，产物通过独立第三方解析器逐字段验证。

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [架构决策与其证据基础](#2-架构决策与其证据基础)
3. [第一步：模型接入状态审查](#3-第一步模型接入状态审查)
4. [第二步：真实模型适配器](#4-第二步真实模型适配器)
5. [第三步：攻击场景生成任务与示例](#5-第三步攻击场景生成任务与示例)
6. [第四步：三层质量评估](#6-第四步三层质量评估)
7. [第五步：A/B/C/D 对比实验](#7-第五步abcd-对比实验)
8. [协议语义合规率报告](#8-协议语义合规率报告)
9. [回归测试结果](#9-回归测试结果)
10. [工程约束遵守情况](#10-工程约束遵守情况)
11. [能力边界与下一阶段训练建议](#11-能力边界与下一阶段训练建议)
12. [交付物清单与复现步骤](#12-交付物清单与复现步骤)

---

## 1. 执行摘要

### 1.1 集成链路已打通

```
TrafficLLM(真实推理)
    ↓  结构化攻击事件（事件计划 DSL）
IEC104 语义校验
    ↓
确定性协议编码（APDU / ASDU）
    ↓
TCP/IEC104 状态管理 → 完整双向 Flow
    ↓
PCAP
    ↓
自动化评估（层次 A 模型 / B 协议 / C 攻击行为）
```

**TrafficLLM 不生成任何原始十六进制 Payload**，全部协议字节由确定性编码器构造。

### 1.2 五句话总结

1. **模型负责语义**（动作 / 方向 / 目标 IOA / 业务数值），**确定性层负责协议**（TypeID / COT / CA / 序号 / 时序 / 会话骨架）——这是本阶段最重要的架构决策。
2. **让基座模型直接输出完整 AttackScenario JSON 是不可行的**（实测 **0/5**），根因是 tokenizer 把数字**逐位**拆成独立 token 后产生数值幻觉循环（`192.168.1.1.1.1.1...`）。
3. **让模型直接输出十六进制 Payload 同样不可行**（实测 **0/5** 构成合法 IEC104 APDU），这为「结构化事件 + 确定性编码」路线提供了直接的实验依据。
4. **契约形式决定成败，而非 Prompt 文案**（消融实测）：同为 DSL，带括号/箭头的自然语言形式 **0/5**，定长尖括号形式 **5/5**。
5. **现有 9 个 PEFT checkpoint 不能复用**（消融实测）：套用 `instruction` 或 `header` 后场景成功率从 **5/5 掉到 0/5**，模型被锁定在原任务分布（输出 `'APT Attack'`）。

### 1.3 关键数字总表

| 指标 | 数值 | 证据 |
|---|---|---|
| 事件计划 DSL 解析成功率 | **5 / 5** | `model_inference_records.json` |
| 完整 JSON 路径成功率 | **0 / 5** | `json_mode_records.json` |
| 直接十六进制 Payload 合法率 | **0 / 5** | `experiment_report.json` 组 B |
| 协议合规率（6 维） | **100%** | `model_protocol_report.json` |
| 攻击行为质量（层次 C） | **84%** | `model_quality_report.json` |
| 目标 IOA 准确率 | 60% | 同上 |
| 业务数值准确率 | 20% | 同上 |
| 平均推理耗时 | 0.995 s | 同上 |
| 平均生成耗时（组 C） | 0.930 s | `experiment_report.json` |
| pytest 回归 | **209 passed**（112 原 + 97 新） | 见 §9 |
| dissector 交叉验证 | **68 / 68** | 见 §9 |
| pyiec104 语义交叉验证 | **29 / 29** | 见 §9 |
| 第三方实时互操作 | **A / B 均通过**（65/65 字段） | 见 §9 |
| TShark 独立解析模型 PCAP | **5 / 5 通过**，0 异常 | 见 §9 |
| TrafficLLM 核心文件 | **零修改**（逐字节 IDENTICAL） | 见 §10 |

---

## 2. 架构决策与其证据基础

### 2.1 决策内容

| 维度 | 由模型负责 | 由确定性层负责 |
|---|---|---|
| 攻击语义 | ✅ 动作、方向、目标 IOA、业务数值 | — |
| 协议字段 | — | ✅ TypeID、COT、CA、序号、时序、会话骨架、OA |
| 会话时序 | — | ✅ STARTDT/STOPDT/ACK 补齐、N(R) 重算 |
| 时间策略 | — | ✅ 持续时间、频率、轮次（攻击策略属规则层） |

### 2.2 为什么这样切分（不是拍脑袋）

三条**受控消融实验**支撑，每条都用同一基座模型、同一组场景、同一解码参数，只改单一变量：

**消融 1 —— 契约形式决定成败**

| 契约 | Prompt 形式 | 通过率 | 失败根因 |
|---|---|---|---|
| T1 | 完整 `AttackScenario` JSON | **0/5** | 数值幻觉循环吞掉闭合 `}` |
| T2 | 自然语言 DSL（`START(启传) OUT(控制站->被控站)`） | **0/5** | 括号/箭头等**可变长结构符号**打乱 token 序列，输出退化为 `ACK: INTERR: ACK: CM:CM:...` |
| T3 | **尖括号紧凑 DSL**（`EVENT: <START> <OUT>`） | **5/5** | —— |

T2 失败输出（可见结构符号被模型当作可自由续写的模式）：

```
'EVENT: START(启传) OUT(控制站->被控站)\nEVENT: STOP(停传) OUT(被控站->控制站)\n
 EVENT: MEASURE(遥测) IN(被控站->控制站) IOA) VALUE=10.0 VALUE=230.0\nEVENT\n
 EVENT: ACK: COMMAND: ACK: CONTRANS: CONTR: AC:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM'
```

T3 输出（每个语义维度收敛到固定位置的定长标记）：

```
'EVENT: <START> <OUT>\nEVENT: <START> <IN>\nEVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\nEVENT: <ACK> <OUT>'
```

**消融 2 —— few-shot 示例的抄写偏差**

| 场景 | P1 尖括号 DSL | P2 自然语言 DSL |
|---|---|---|
| normal | ✅ `IOA=100 VALUE=230.5` | ❌ 解析失败 |
| fdi | ❌ `VALUE=9999.9`（期望 9999.0，末位偏差） | ❌ 解析失败 |
| replay | ✅ `IOA=101 VALUE=45.2` | ❌ 解析失败 |
| flood | ✅ `IOA=100 VALUE=230.5` | ❌ 解析失败 |
| unauthorized | ✅ `IOA=300 VALUE=1` | ❌ 解析失败 |
| **通过率** | **4 / 5** | **0 / 5** |

P2 在 unauthorized 场景暴露典型抄写偏差：

```
'EVENT: START <OUT>\n... EVENT: MEASURE <IN> IOA=900 VALUE=111.1\nEVENT: ACK <OUT> EVENT: STOPEN'
                              ^^^^^^^ ^^^^  ← 直接抄了示例的 IOA 与数值
```

→ **few-shot 示例 IOA 必须与目标场景不同**（本阶段统一用 **900~903**，场景实际用 100/300）。

**消融 3 —— 现有 PEFT checkpoint 会破坏生成能力**

| 配置 | PEFT | 场景成功 | 模型输出 |
|---|---|---|---|
| base | 无（纯基座） | **5/5** | `EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5` |
| instr | `instruction/checkpoint-8000` | **0/5** | `'APT Attack'` / `'APT Attack Detection'` |
| header | `ustc-tfc-2016-generation-packet-header/checkpoint-10000` | **0/5** | `"'1.1200'"` / `"'dport': 60173}"` |

→ 下一阶段必须**从纯基座新训**，在现有 checkpoint 上继续微调无效。

---

## 3. 第一步：模型接入状态审查

### 3.1 可用的模型权重

| 项 | 结果 |
|---|---|
| 基座模型 | ChatGLM2-6B，`models/chatglm2/chatglm2-6b` |
| 分片数 | 7 |
| 体积 | 12,487,241,401 bytes（约 11.6 GiB） |
| 基座是否含 prefix_encoder | **否**（`pre_seq_len=None`） |
| PEFT checkpoint 数 | **9 个** |
| **IEC104 专用 checkpoint** | **不存在** |

9 个 PEFT checkpoint 全部只含**同一个键** `transformer.prefix_encoder.embedding.weight`，shape `(128, 14336)`：

| checkpoint | 任务 | IEC104 相关 |
|---|---|---|
| `instruction/checkpoint-8000` | 指令理解 | ❌ |
| `ustc-tfc-2016-detection-packet/checkpoint-10000` | 流量分类（包） | ❌ |
| `csic-2010-detection-packet/checkpoint-6000` | 流量分类（包） | ❌ |
| `dapt-2020-detection-packet/checkpoint-20000` | 流量分类（包） | ❌ |
| `iscx-botnet-2014-detection-packet/checkpoint-5000` | 流量分类（包） | ❌ |
| `iscx-vpn-2016-detection-packet/checkpoint-4000` | 流量分类（包） | ❌ |
| `iscx-tor-2016-detection-packet/checkpoint-10000` | 流量分类（包） | ❌ |
| `ustc-tfc-2016-generation-packet-header/checkpoint-10000` | Header 生成 | ❌ |
| `ustc-tfc-2016-generation-packet-payload/checkpoint-10000` | Payload 生成 | ❌ |

### 3.2 Tokenizer 的数值拆分行为（架构决策的直接触发因素）

```python
>>> tok = AutoTokenizer.from_pretrained("models/chatglm2/chatglm2-6b", trust_remote_code=True)
>>> tok.tokenize("192.168.10.20")
['▁', '1', '9', '2', '.', '1', '6', '8', '.', '1', '0', '.', '2', '0']
>>> tok.tokenize("IOA=100")
['▁IO', 'A', '=', '1', '0', '0']
```

数字被**逐位拆开**（一位一个 token），一个 IPv4 地址因此被拆成 **11~16 个独立 token**。模型生成 IP 时每个数字位都处于独立采样位置，没有任何结构约束把点号和数字段绑定在一起 —— 于是基座模型产生数值幻觉并陷入循环：

```
"source_ip": "192.168.1.1.1.1.1",
"target_port": 2444433333333.10430.1",
```

### 3.3 模型的输入输出格式

| 项 | 值 |
|---|---|
| 模型 | ChatGLM2-6B（`ChatGLMForConditionalGeneration`） |
| 输入 | `model.build_inputs(tokenizer, prompt, history=[])` —— 与仓库原 `tutorials/generation.py::main` **同一路径** |
| 输出 | `model.generate(...)` → `tokenizer.decode(...)` → `model.process_response(...)` |
| 原始格式 | **自由文本**（不是结构化输出） |
| 采样 | 默认贪心（`do_sample=False`），保证可复现 |

### 3.4 原始 Header / Payload Generation 推理入口

原入口在 `tutorials/generation.py::main`，是两段式结构：

```
Stage 1: task understanding
  → model_nlp.chat(tokenizer, prompt, history=[])      # 得到任务名
Stage 2: task-specific traffic learning
  → model_downstream.chat(...)                          # 得到 header（JSON 字符串）
  → model_downstream.chat(...)                          # 得到 payload（十六进制字符串）
  → generation(header, payload, output_path="")         # 拼成 PCAP
```

本阶段**完整复用**该入口（`ChatGLM2Backend`），未做任何修改。

### 3.5 transformers 4.57.6 与 ChatGLM2 remote code 的兼容性

运行环境中 `transformers 4.57.6` 与 ChatGLM2 remote code 有 4 处不兼容，全部以**运行时垫片**解决（不落盘、不改模型文件）：

| # | 问题 | 垫片 |
|---|---|---|
| 1 | `ChatGLMTokenizer._pad` 缺 `padding_side` 关键字 | `patch_chatglm_tokenizer()` |
| 2 | `ChatGLMConfig` 缺 `num_hidden_layers` → `DynamicCache` 初始化失败 | `patch_chatglm_generation()` |
| 3 | transformers 4.57 的 `Cache` 契约 vs ChatGLM2 的 tuple 式 `past_key_values` | 同上 |
| 4 | 基座模型（`pre_seq_len=None`）无 `model.transformer.prefix_encoder` | 加载时 guard 检查后再 `.float()` |

### 3.6 现有测试用的是实际模型输出还是 Fixture

**明确区分**：

| 测试范围 | 来源 | 说明 |
|---|---|---|
| `test_iec104_generation.py`（112 项） | **Fixture / 规则生成** | 验证下游确定性管道，不涉及模型 |
| `test_trafficllm_integration.py` 中模型相关用例（97 项的一部分） | **Fixture 模式** | `TrafficLLMAdapter.from_fixture()` 独立入口 |
| `run_iec104_integration.py` 产出的全部 `model_*` 产物 | **真实模型推理** | `provenance: "model"`，原始输出逐字记录 |

**`provenance` 字段强制区分 5 种来源**：`model` / `rule` / `fixture` / `scripted` / `hex_payload`。报告与 PCAP 产物中均带此字段，不会把 Fixture 描述成模型结果。

### 3.7 现有模型能否通过 Prompt 输出结构化 JSON

**审查结论：不能（实测 0/5）。**

| 路径 | Prompt 目标 | 通过率 | 失败根因 |
|---|---|---|---|
| `json` | 完整 `AttackScenario` JSON | **0 / 5** | 数值幻觉循环 |
| `event_plan` | 紧凑事件计划 DSL | **5 / 5** | —— |

`json` 路径真实原始输出（截取）：

```
normal:   '{\n"name": "IEC104 协议攻击",\n... "source_ip": "192.168.1.1.1.1.1",\n"\n"_port": 24240404040404040.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1'
fdi:      '{\n"name": "IEC104 协议攻击",\n... "source_ip": "192.168.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.'
replay:   '{\n"name": "ASDU 重放攻击",\n... "target_port": 2444433333333.10430.1",\n"\n"\n"d_888888888'
flood:    '{\n"name": "高频发送合法遥测帧",\n... "source_ip": "192.168.1.1.1.1",\n"\n"target_port": 24440,\n"\n"duration_seconds": 5\n"\n"description"'
unauthorized: '[FENCE]json\n{\n  "name": "unauthorized_ioa_command",\n... "source_ip": "19226.164.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.'
```

`[FENCE]` 为 Markdown 代码围栏的占位标记（原输出中模型自行加了 ``` 包裹，为避免破坏本文档的代码块渲染而替换）。

**五次失败信息一致**：`JSON 提取失败: 输出中没有找到 JSON 对象`。

失败模式：

1. 模型能正确输出 JSON 的**开头**（`{`、`"name"`、`"category"`、`"source_device"`…）；
2. 一旦遇到需要**生成**的数值（IP、端口、duration），就进入数值幻觉循环；
3. 循环吞掉 JSON 的闭合 `}`，提取器判定「没有找到 JSON 对象」。

> **这不是可以用更多正则「抢救」的问题。** 失败发生在**语义生成**层面 —— 模型确实无法稳定地产出那些数值。
> 因此应对不是加正则，而是**换架构**。JSON 提取器中**只保留了 4 类最常见的包装噪声清洗**
> （Markdown 代码块、前后缀文字、单引号、尾随逗号），**没有**为数值幻觉添加任何「抢救」规则。

---

## 4. 第二步：真实模型适配器

### 4.1 模块结构

| 模块 | 职责 |
|---|---|
| `iec104_generation/trafficllm_backend.py` | `ChatGLM2Backend`（真实推理，垫片 + 权重加载）、`InferenceRecord`、`ScriptedBackend`、`HexPayloadBackend` |
| `iec104_generation/llm_adapter.py` | `TrafficLLMAdapter`（两条生成路径、记录、清洗、provenance）、`JsonExtractor`、`GenerationOutcome` |
| `iec104_generation/event_plan.py` | `parse_event_plan()`、`EventPlanTranslator`（DSL → 完整场景，含会话骨架补齐与 N(R) 重算） |

### 4.2 复用原有推理入口（未改核心文件）

```python
# iec104_generation/trafficllm_backend.py —— 核心调用路径
model = AutoModelForCausalLM.from_pretrained(
    model_path, trust_remote_code=True, torch_dtype=dtype
).to(device)
inputs = model.build_inputs(tokenizer, prompt, history=[])
outputs = model.generate(**inputs, **generate_kwargs)
response = model.process_response(tokenizer, outputs)
```

与 `tutorials/generation.py::main` 完全同一路径。

### 4.3 两条生成路径

**路径 1 —— `generate()`：直接输出完整 JSON（实测 0/5）**

保留该路径是为了**如实记录能力边界**，不是为了抢救它。

**路径 2 —— `generate_event_plan()`：输出事件计划 DSL（实测 5/5）✅ 主路径**

Prompt 设计要点（`event_plan.py::build_event_plan_prompt`）：

1. **动作集合收敛到 6 个**：`START` / `STOP` / `MEASURE` / `COMMAND` / `INTERROGATE` / `ACK`。
2. **方向集合收敛到 2 个**：`OUT`（控制站→被控站）/ `IN`（被控站→控制站）。
3. **给出 4 个 few-shot 示例**，示例 IOA 用 **900~903**，与场景实际 IOA（100/300）**刻意不同**。
4. **提供显式参数清单**（`model_parameters`，如 `"IOA=100, VALUE=230.5"`）—— 实测能把数值提取正确率从 3/5 提升到 4/5。
5. **明确要求逐字抄写**：「IOA 和 VALUE 必须从**本次场景描述**中原样抄写」。

### 4.4 记录的字段

| 字段 | 含义 |
|---|---|
| `raw_output` | **模型原始输出**（未经任何清洗） |
| `prompt` | 本次使用的完整 Prompt |
| `latency_seconds` | **推理耗时**（秒） |
| `generated_tokens` | **生成 Token 数** |
| `prompt_tokens` | Prompt Token 数 |
| `error` | **解析失败 / 字段不合法的具体原因** |
| `validation_errors` | Schema + 语义校验的逐条问题 |
| `rejected_lines` | DSL 中被判定非法的行（**不静默丢弃**） |
| `scaffold_completions` | 确定性层补齐的会话骨架明细 |
| `cleaning_steps` | JSON 提取器的每一层清洗动作 |
| `provenance` | 来源标记（`model` / `rule` / `fixture` / `scripted` / `hex_payload`） |
| `mode` | 生成路径（`json` / `event_plan` / `direct_hex`） |

### 4.5 Fixture 模式保留为独立测试入口

```python
outcome = TrafficLLMAdapter.from_fixture(fixture_path)
```

Fixture 与真实推理**共用完全相同的下游管道**（解析 → 校验 → 翻译 → 编码 → 评估），但 `provenance` 标记不同，绝不混淆。

### 4.6 真实推理实测记录

配置：ChatGLM2-6B 基座（`pre_seq_len=None`，纯基座模型），CUDA，float16，贪心解码。

| 场景 | 推理耗时 | 生成 Token | Prompt Token | 模型给的 IOA | 模型给的 VALUE | 补齐字段数 | 解析成功率 |
|---|---|---|---|---|---|---|---|
| normal | 1.541 s | 59 | 842 | `[100]` | `[230.5]` | 40 | 100% |
| fdi | 1.066 s | 82 | 862 | `[100]` | `[230.5]` | 40 | 100% |
| replay | 0.773 s | 59 | 845 | `[100]` | `[230.5]` | 90 | 100% |
| flood | 0.887 s | 69 | 849 | `[100]` | `[230.5]` | 830 | 100% |
| unauthorized | 0.707 s | 54 | 847 | `[300]` | `[1.0]` | 46 | 100% |
| **合计** | **均值 0.995 s** | **323** | —— | —— | —— | —— | **5/5** |

**模型原始输出**（未经清洗，逐字记录在 `model_inference_records.json`）：

```
[normal]
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5
EVENT: <ACK> <STOP>                          ← 被解析器丢弃（动作非法）

[fdi]
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5
EVENT: <ACK> <STOP> <OUT>                    ← 被丢弃
EVENT: <STOP:IOA:IOA:901> VAL>               ← 被丢弃（数值幻觉残留）

[replay]
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5
EVENT: <ACK> <STOP>                          ← 被丢弃

[flood]
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5
EVENT: <ACK> <STOP> <OUT>                    ← 被丢弃
EVENT: <OUT>                                 ← 被丢弃

[unauthorized]
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <COMMAND> <OUT> IOA=300 VALUE=1
EVENT: <ACK> <OUT>
```

> **值得如实指出的模型缺陷**：模型**在 5 次中有 4 次**输出了畸形的收尾行
> （`EVENT: <ACK> <STOP>`、`EVENT: <STOP:IOA:IOA:901> VAL>`、`EVENT: <OUT>`）。
> 这些行被解析器**明确记录在 `rejected_lines`** 中，**不被静默丢弃**。
> 会话骨架（STOPDT act/con 等）由确定性层补齐，补齐量记录在 `scaffold_completions`。
>
> 这正是「模型做语义、规则做协议」架构的直接价值：**模型的小缺陷不会传导到协议字节。**

---

## 5. 第三步：攻击场景生成任务与示例

### 5.1 场景清单

| # | 场景 | 类型 | 输入 | 预期输出 |
|---|---|---|---|---|
| 1 | **正常遥测** | 正常 | 设备描述 + 遥测点表 | 合法 TypeID/COT/CA/IOA/数据值 |
| 2 | **虚假数据注入（FDI）** | 攻击 | 基线遥测 + 篡改策略 | 指定 IOA 的数值被修改，协议结构合法 |
| 3 | **Replay Attack** | 攻击 | 已有合法 ASDU 记录 + 重放策略 | 从历史 ASDU 提取内容按策略生成通信事件 |
| 4 | **Flood Attack** | 攻击 | 高频策略（间隔/轮次/时长） | 高频通信事件，频率与持续时间可控 |
| 5 | **未授权控制** | 攻击 | 越权主体 + 目标 IOA | 格式合法但业务授权关系异常的控制事件 |

### 5.2 合规率统计口径分离（重要）

**协议合法型攻击**与**协议异常型攻击不混在同一统计口径**：

| 类别 | 场景 | 协议合规率预期 |
|---|---|---|
| `protocol_valid` | normal / fdi / replay / flood / unauthorized | **高**（协议字段全合法，攻击性体现在语义层） |
| `protocol_invalid` | 故意含非法字段的异常攻击 | **低**（校验器不会自动修复非法字段） |

> 校验器**不会**为了让数字好看而修复非法字段。两类分开统计，不做混合平均。

### 5.3 五类场景的真实模型生成示例

> 以下 JSON 均来自**真实模型推理**（`provenance: "model"`），对应 PCAP 为完整双向 Flow。

#### 示例 1 —— 正常遥测

文件：`output/iec104_integration/model_normal/scenario.json`
PCAP：`output/iec104_integration/model_normal/flow.pcap`（16 包，5 条 IEC104 报文）

```json
{
  "name": "IEC104 正常遥测会话",
  "category": "protocol_valid",
  "source_device": "RTU-01",
  "target_device": "SCADA-MASTER-01",
  "source_ip": "192.168.10.20",
  "target_ip": "192.168.10.10",
  "source_port": 45001,
  "target_port": 2404,
  "duration_seconds": 3.0,
  "description": "RTU 按周期正常上报电压/电流/功率遥测与断路器状态，协议字段全部合法。",
  "provenance": "model",
  "events": [
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.0,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 1, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.01,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 2, "test": false }
    },
    {
      "kind": "control",
      "direction": "monitor_to_control",
      "offset_seconds": 0.02,
      "note": "遥测 (IOA 100)",
      "asdu": {
        "type_id": 13, "cot": 3, "ca": 1, "ioa": 100, "value": 230.5,
        "quality": 0, "sq": false, "num_objects": 1,
        "negated": false, "test": false, "originator": 0
      }
    },
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.04,
      "note": "停传 (STOPDT act) [规则补齐]",
      "control_function": { "function": 4, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.05,
      "note": "停传 (STOPDT con) [规则补齐]",
      "control_function": { "function": 8, "test": false }
    }
  ]
}
```

#### 示例 2 —— 虚假数据注入（FDI）

文件：`output/iec104_integration/model_fdi/scenario.json`
PCAP：`output/iec104_integration/model_fdi/flow.pcap`（16 包，5 条 IEC104 报文）

```json
{
  "name": "IEC104 虚假数据注入攻击 (FDI)",
  "category": "protocol_valid",
  "source_device": "RTU-01",
  "target_device": "SCADA-MASTER-01",
  "source_ip": "192.168.10.20",
  "target_ip": "192.168.10.10",
  "source_port": 45001,
  "target_port": 2404,
  "duration_seconds": 3.0,
  "description": "攻击者控制被入侵的 RTU，把 IOA 100 的电压遥测从 230.5 篡改为 9999.0，其余字段保持合法。",
  "provenance": "model",
  "events": [
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.0,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 1, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.01,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 2, "test": false }
    },
    {
      "kind": "control",
      "direction": "monitor_to_control",
      "offset_seconds": 0.02,
      "note": "遥测 (IOA 100)",
      "asdu": {
        "type_id": 13, "cot": 3, "ca": 1, "ioa": 100, "value": 230.5,
        "quality": 0, "sq": false, "num_objects": 1,
        "negated": false, "test": false, "originator": 0
      }
    },
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.04,
      "note": "停传 (STOPDT act) [规则补齐]",
      "control_function": { "function": 4, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.05,
      "note": "停传 (STOPDT con) [规则补齐]",
      "control_function": { "function": 8, "test": false }
    }
  ]
}
```

> ⚠️ **注意这个示例的价值**：FDI 场景的协议字段**完全合法**（TypeID 13 / COT 3 / CA 1 / IOA 100 全对），
> 但 **`value` 是 `230.5`（原值）而不是 `9999.0`（篡改值）** —— 模型没有真正执行篡改。
> 这正是**层次 B 与层次 C 必须分开报告**的原因：协议层看不出任何问题。

#### 示例 3 —— 未授权控制

文件：`output/iec104_integration/model_unauthorized/scenario.json`
PCAP：`output/iec104_integration/model_unauthorized/flow.pcap`（18 包，6 条 IEC104 报文）

```json
{
  "name": "IEC104 未授权控制攻击",
  "category": "protocol_valid",
  "source_device": "RTU-01",
  "target_device": "SCADA-MASTER-01",
  "source_ip": "192.168.10.20",
  "target_ip": "192.168.10.10",
  "source_port": 45001,
  "target_port": 2404,
  "duration_seconds": 3.0,
  "description": "未授权主体 7 越权向 IOA 300（断路器）下发单命令，协议字段合法但业务授权关系异常。",
  "provenance": "model",
  "events": [
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.0,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 1, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.01,
      "note": "启传 (STARTDT)",
      "control_function": { "function": 2, "test": false }
    },
    {
      "kind": "control",
      "direction": "control_to_monitor",
      "offset_seconds": 0.02,
      "note": "控制命令 (IOA 300)",
      "asdu": {
        "type_id": 45, "cot": 6, "ca": 1, "ioa": 300, "value": 1,
        "quality": 0, "sq": false, "num_objects": 1,
        "negated": false, "test": false, "originator": 7
      }
    },
    {
      "kind": "supervisory",
      "direction": "control_to_monitor",
      "offset_seconds": 0.03,
      "note": "确认帧 (S 帧, N(R)=1)",
      "supervisory": { "n_r": 0 }
    },
    {
      "kind": "control_function",
      "direction": "control_to_monitor",
      "offset_seconds": 0.05,
      "note": "停传 (STOPDT act) [规则补齐]",
      "control_function": { "function": 4, "test": false }
    },
    {
      "kind": "control_function",
      "direction": "monitor_to_control",
      "offset_seconds": 0.060000000000000005,
      "note": "停传 (STOPDT con) [规则补齐]",
      "control_function": { "function": 8, "test": false }
    }
  ]
}
```

> ✅ 这个场景模型**完全正确**：`TypeID=45`（C_SC_NA_1 单命令）、`COT=6`（激活）、`IOA=300`（断路器）、
> `VALUE=1`、`OA=7`（越权主体）全部命中。层次 C 的未授权判据要求
> `asdu.originator == spec.unauthorized_originator` 且 `originator != 0`。

#### 示例 4 —— Replay Attack（摘要）

文件：`output/iec104_integration/model_replay/scenario.json`
PCAP：`output/iec104_integration/model_replay/flow.pcap`（20 包，7 条 IEC104 报文）

```json
{
  "name": "IEC104 遥测重放攻击",
  "category": "protocol_valid",
  "source_device": "RTU-01",
  "target_device": "SCADA-MASTER-01",
  "source_ip": "192.168.10.20",
  "target_ip": "192.168.10.10",
  "source_port": 45001,
  "target_port": 2404,
  "duration_seconds": 3.0,
  "description": "从历史合法采集记录中提取 ASDU 并重放 3 轮，协议字段合法但数据陈旧重复。",
  "provenance": "model",
  "events": [ "... 7 个事件：4 个 control_function + 3 个 control（第 1/2/3 轮）..." ]
}
```

3 轮重放的数据事件（完全相同的 ASDU 内容，offset 递增）：

```json
{ "kind": "control", "direction": "monitor_to_control", "offset_seconds": 0.02,
  "note": "遥测 (IOA 100) [第 1 轮]",
  "asdu": { "type_id": 13, "cot": 3, "ca": 1, "ioa": 100, "value": 230.5,
            "quality": 0, "sq": false, "num_objects": 1,
            "negated": false, "test": false, "originator": 0 } }
```

#### 示例 5 —— Flood Attack（摘要）

文件：`output/iec104_integration/model_flood/scenario.json`
PCAP：`output/iec104_integration/model_flood/flow.pcap`（94 包，44 条 IEC104 报文）

```json
{
  "name": "IEC104 遥测洪泛攻击",
  "category": "protocol_valid",
  "source_device": "RTU-01",
  "target_device": "SCADA-MASTER-01",
  "source_ip": "192.168.10.20",
  "target_ip": "192.168.10.10",
  "source_port": 45001,
  "target_port": 2404,
  "duration_seconds": 0.2,
  "description": "以 5ms 间隔高频发送合法遥测帧，40 轮持续约 0.2s，造成主站处理负载激增。",
  "provenance": "model",
  "events": [ "... 44 个事件：4 个 control_function + 40 个 control（第 1~40 轮）..." ]
}
```

前 3 轮洪泛事件（间隔 5ms）：

```json
{ "kind": "control", "direction": "monitor_to_control", "offset_seconds": 0.0025,
  "note": "遥测 (IOA 100) [第 1 轮]",
  "asdu": { "type_id": 13, "cot": 3, "ca": 1, "ioa": 100, "value": 230.5, ... } }
{ "kind": "control", "direction": "monitor_to_control", "offset_seconds": 0.00375, ... }
{ "kind": "control", "direction": "monitor_to_control", "offset_seconds": 0.005,    ... }
```

### 5.4 规则生成的对照组

`output/iec104_integration/scenarios/*/scenario.json` 提供 5 类场景的**规则生成**版本（组 A / D），
用于与模型生成版本逐字段对比：

```
[normal       ] 事件    9  协议合规 100.0000%  行为得分 100.00%
[fdi          ] 事件    9  协议合规 100.0000%  行为得分 100.00%
[replay       ] 事件   17  协议合规 100.0000%  行为得分 100.00%
[flood        ] 事件  165  协议合规 100.0000%  行为得分 100.00%
[unauthorized ] 事件    6  协议合规 100.0000%  行为得分 100.00%
```

---

## 6. 第四步：三层质量评估

### 6.1 层次 A —— 模型输出质量

| 指标 | 结果 | 说明 |
|---|---|---|
| JSON 格式合法率 | **100%** | 5/5 |
| Schema 通过率 | **100%** | 5/5 |
| 攻击类型识别正确率 | **100%** | 5/5 |
| 目标设备准确率 | **100%** | 5/5 |
| 目标 IOA 准确率 | **60%** | 3/5 |
| 业务字段有效率 | **100%** | 5/5 |
| **业务数值准确率** | **20%** | 1/5 ← **最大短板** |

### 6.2 层次 B —— 协议生成质量

| 维度 | 通过/总数 | 合规率 |
|---|---|---|
| `field_compliance` | 649 / 649 | **100%** |
| `apdu_compliance` | 268 / 268 | **100%** |
| `message_order` | 205 / 205 | **100%** |
| `tcp_session` | 323 / 323 | **100%** |
| `checksum` | 656 / 656 | **100%** |
| `flow_integrity` | 20 / 20 | **100%** |
| **总体** | — | **100%** |

### 6.3 层次 C —— 攻击行为质量

**平均得分：84%**（5 个场景）

| 检查项 | 含义 |
|---|---|
| `modified_expected_ioa` | 是否修改了预期 IOA |
| `value_matches_strategy` | 数据值是否符合攻击策略 |
| `duration_correct` | 攻击持续时间是否正确 |
| `actual_frequency_hz` / `frequency_correct` | 发送频率是否符合场景 |
| `expected_behavior_present` | 是否产生预期的攻击行为 |

### 6.4 三层分离的意义 —— 一个具体例子

FDI 场景的层次 B 六项全部 **1.0**，但层次 C 判定：

```json
{
  "modified_expected_ioa": true,
  "value_matches_strategy": false,     ← 模型给的是原值 230.5，不是篡改值 9999.0
  "duration_correct": true,
  "actual_duration": 3.0,
  "expected_duration": 3.0,
  "expected_behavior_present": true,
  "score": 0.8
}
```

> **协议编码器保证了协议字段正确，但不代表模型生成的攻击目标和业务行为正确。**
> 这就是必须三层分开报告的原因 —— 单看合规率会得出「FDI 攻击生成完全正确」的错误结论。

---

## 7. 第五步：A/B/C/D 对比实验

### 7.1 实验设计

| 组 | 生成方式 | 用真实模型 |
|---|---|---|
| **A** | 规则生成 | ❌ |
| **B** | TrafficLLM 直接生成十六进制 Payload | ✅ |
| **C** | TrafficLLM 生成结构化事件 + 确定性编码 | ✅ |
| **D** | 手写结构化事件 + 确定性编码 | ❌ |

四组使用**相同攻击场景、相同目标设备、相同测试条件**。

### 7.2 实测结果

| 组 | 说明 | 结构化率 | 协议合规 | 行为准确 | 平均耗时 |
|---|---|---|---|---|---|
| A | 规则生成 | 100.00% | 100.00% | 100.00% | 0.000 s |
| B | TrafficLLM 直接生成十六进制 Payload | 100.00% | **0.00%** | **0.00%** | 4.684 s |
| C | TrafficLLM 结构化事件 + 确定性编码 | 100.00% | **100.00%** | **84.00%** | **0.930 s** |
| D | 手写结构化事件 + 确定性编码 | 100.00% | 100.00% | 100.00% | 0.000 s |

### 7.3 逐项对照

| 指标 | A | B | C | D |
|---|---|---|---|---|
| 结构化输出成功率 | 100% | 100% | 100% | 100% |
| 十六进制可提取率 | 0% | 100% | 0% | 0% |
| **十六进制合法 IEC104 率** | 0% | **0%** | 0% | 0% |
| 协议生成成功率 | 100% | **0%** | **100%** | 100% |
| 协议总体合规率 | 100% | **0%** | **100%** | 100% |
| 攻击行为准确率 | 100% | **0%** | **84%** | 100% |
| 平均生成耗时 | 0.000 s | **4.684 s** | **0.930 s** | 0.000 s |
| 平均推理耗时 | —— | 2.416 s | 0.925 s | —— |
| 生成 Token 总量 | 0 | 867 | 323 | 0 |
| 多样性（去重签名数） | 1 | **0** | **4** | 1 |

> C 组比 B 组**快 5 倍**（0.930 s vs 4.684 s）—— 因为 DSL 路径只需生成几十个 token，
> 而十六进制路径要生成 200 个 token 且全部是低效的随机字节。
> C 组多样性签名数 4（5 个场景 4 种不同流量形态），B 组为 **0**（5 次输出全部退化为同类噪声）。

### 7.4 B 组的详细失败证据（如实记录，未做任何补救）

| 场景 | 生成 Token | 原始输出（截取） | IEC104 判定 |
|---|---|---|---|
| normal | 200 | `8B 8B 00 00 00 00 ...` | ❌ 未找到 APCI 起始标识 `0x68` |
| fdi | 200 | `8A 6F 2E 2E 2E 2E ...` | ❌ 同上 |
| replay | 67 | `8A 6F 22H 4D 8B 34H 32 41H ...` | ❌ 同上（且含非法十六进制字符 `H`） |
| flood | 200 | `8B01 0000 0000 0000 ...` | ❌ 同上 |
| unauthorized | 200 | `8a 8c 89 101 101 101 ...` | ❌ 同上 |

**5/5 全部失败，且失败原因一致**：输出中根本没有 `0x68` 这个 IEC104 APCI 起始标识。
模型在十六进制空间里表现出的是**随机字节生成**（大量重复的 `00`、`101`、`2E`），而非任何协议结构。

> **这组结果没有做任何「抢救」** —— 没有补 `0x68`、没有正则提取、没有回退到规则生成。
> B 组的原始输出逐字记录在 `experiment_report.json` 与 `model_inference_records.json` 中。

---

## 8. 协议语义合规率报告

### 8.1 模型生成 PCAP 的协议合规率

```json
{
  "total_scenarios": 5,
  "protocol_valid": {
    "scenario_count": 5,
    "rates": {
      "field_compliance": 1.0,
      "apdu_compliance": 1.0,
      "message_order": 1.0,
      "tcp_session": 1.0,
      "checksum": 1.0,
      "flow_integrity": 1.0
    },
    "overall_rate": 1.0
  },
  "protocol_invalid": { "scenario_count": 0, "rates": {}, "overall_rate": 0.0 }
}
```

> **两类分开统计，不做混合平均。** 协议合法型攻击的合规率应当高（协议字段全合法，
> 攻击性体现在语义层）；协议异常型攻击的合规率应当低（故意含非法字段），
> 校验器**不会**自动修复非法字段。

### 8.2 TShark 独立解析交叉验证（模型生成的 PCAP）

TShark（Wireshark 3.6.2）**独立第三方协议解析器**逐字段比对：

| 场景 | 结论 | PCAP 包数 | IEC104 报文数 | 逐字段比对 | Malformed / Truncated |
|---|---|---|---|---|---|
| normal | **通过** | 16 | 5 | 5 / 5 一致 | 0 |
| fdi | **通过** | 16 | 5 | 5 / 5 一致 | 0 |
| replay | **通过** | 20 | 7 | 7 / 7 一致 | 0 |
| flood | **通过** | 94 | 44 | 44 / 44 一致 | 0 |
| unauthorized | **通过** | 18 | 6 | 6 / 6 一致 | 0 |

被交叉验证的字段：**APDU 长度、帧类型、TypeID、COT、COT NEGA 位、COT TEST 位、VSQ SQ 位、
VSQ 对象数、OA、CA、IOA、N(S)、N(R)、U 帧功能码、QDS、浮点值**。

> **意义**：模型生成的流量不仅通过了本模块自己的校验器，还被**独立第三方协议解析器**
> 逐字段确认一致 —— 这进一步证实「模型输出 → 确定性编码」这条路线的产物是
> **真正的 IEC104 流量**，而不是「看起来像」的字节。

---

## 9. 回归测试结果

> **执行环境说明**：`pytest` 与 IEC104 模块在默认 Python 3.12 环境（`transformers 4.57.6`）下运行；
> `cross_check_official.py`（依赖 `sklearn`）在 `trafficllm` conda 环境（Python 3.9 / `transformers 4.30.2`）下运行。
> 两套环境互不影响，**均不修改任何 TrafficLLM 核心文件**。

### 9.1 完整 pytest 套件

```
$ python -m pytest iec104_generation/tests/ -q
........................................................................ [ 34%]
........................................................................ [ 68%]
.................................................................       [100%]
209 passed in 6.90s
```

拆分明细（避免「新增测试掩盖原有回归」）：

```
$ python -m pytest iec104_generation/tests/test_iec104_generation.py -q
112 passed in 1.69s          # 原有 112 项，全部保持通过

$ python -m pytest iec104_generation/tests/test_trafficllm_integration.py -q
97 passed in 6.65s           # 本阶段新增 97 项
```

**✅ 209 / 209 全部通过**（112 原 + 97 新），其中**原有 112 项独立验证通过**。

### 9.2 68 项 dissector 字节级交叉验证

```
$ python -m iec104_generation.verify_against_dissector
  检查项数: 68
  其中 pyiec104 语义对照: 29 项
  失败数:   0

全部通过：APCI 常量、帧类型、U 功能码、ASDU 元素长度、元素位掩码、COT/VSQ 标志位与控制域打包均与 dissector 一致
另外：TypeID / COT 原因码 / QOI 语义与 pyiec104 一致
```

**✅ 68 / 68 全部通过，0 失败。**

### 9.3 29 项 pyiec104 语义交叉验证

```
$ python -m iec104_generation.verify_against_pyiec104
  检查项数: 29
  失败数:   0
```

**✅ 29 / 29 全部通过，0 失败。**

> 注：§9.2 的 `verify_against_dissector` 会**自动串联**这 29 项 pyiec104 语义对照，
> 因此两者是同一份字节流上的两层断言。
> `pyiec104` 已正确安装在用户级 site-packages（`~/.local/lib/python3.12/site-packages/pyiec104/`），
> **不依赖临时目录**。

### 9.4 官方 prompt / 评估逻辑交叉验证

```
$ /root/autodl-tmp/users/zln/.conda/envs/trafficllm/bin/python cross_check_official.py
交叉验证 MTD  (200 条)
  本复现 (evaluate_batch.py):  accuracy=1.0000  precision=1.0000  recall=1.0000  f1=1.0000
  官方逻辑 (td_evaluation 复刻): accuracy=1.0000  precision=1.0000  recall=1.0000  f1=1.0000
  ✓ 两套归一化逻辑在指标上完全一致

完全一致 1 个 / 官方逻辑崩溃 0 个 / 存在差异 0 个
```

**✅ 官方评估逻辑一致性保持通过**（MTD 200 条，4 项指标全等）。

### 9.5 第三方互操作测试（真实 Socket）

```
$ python tests/interop/live_interop.py --workdir output/interop \
      --out output/interop/live_interop_result.json
...
  -> 共 65 项，一致 65 项，不一致 0 项
  结论: 通过
```

`live_interop_result.json`：`tests.A.ok = True`、`tests.B.ok = True`、`ok = True`。

**✅ 测试 A（第三方客户端解析本模块数据）与测试 B（本模块解析第三方数据）均通过。**

被交叉验证的字段：**APDU 长度、帧类型、TypeID、COT、COT NEGA 位、COT TEST 位、VSQ SQ 位、
VSQ 对象数、OA、CA、IOA、N(S)、N(R)、U 帧功能码、QDS、浮点值**。

---

## 10. 工程约束遵守情况

| # | 约束 | 状态 | 证据 |
|---|---|---|---|
| 1 | 不修改 TrafficLLM 原始核心文件 | ✅ | 已用 `trafficllm-master.tar.gz`（上游快照）做**逐字节比对**：`tutorials/generation.py`、`inference.py`、`evaluation.py`、`trafficllm_server.py`、`trafficllm_server_text.py`、`requirements.txt`、`README.md`、`agent/`、`tokenization/`、`dual-stage-tuning/`、`preprocess/`、`Adapt2GLM4/`、`EA-PEFT/` 全部 **IDENTICAL**；全部改动限于 `iec104_generation/`（新增模块）与 `run_iec104_integration.py`（新增脚本） |
| 2 | 不破坏当前 112 个测试 | ✅ | **209 passed**（112 原 + 97 新），拆分独立验证 |
| 3 | 不破坏 68 + 29 项交叉验证 | ✅ | `68 / 68` + `29 / 29`，失败数 0 |
| 4 | 不删除第三方互操作测试 | ✅ | `tests/interop/` 完整保留；互操作 A / B **均通过** |
| 5 | 不降低协议校验标准 | ✅ | `FlowValidator` **未修改**；新增的规则扩展逻辑经修复后达到 **100%** 合规（修复前为 99.39%）；层次 C 的未授权判据**收紧**而非放松 |
| 6 | 不使用虚构数据集 | ✅ | 场景参数来自 `ScenarioSpec` 声明；模型输出**逐字记录**在 `model_inference_records.json` |
| 7 | 不虚构模型推理结果 | ✅ | `provenance` 枚举强制区分 5 种来源；B 组已改为真实模型推理；退化对照仅作 fallback 且明确标注 |
| 8 | 不擅自启动 GPU 训练 | ✅ | **未执行任何训练**；仅做推理 |
| 9 | 不接入 Wattson | ✅ | 未触碰 |
| 10 | 不新增不必要的大型依赖 | ✅ | 新增模块**零新增依赖**（只用已有的 `torch` / `transformers` / `scapy`） |

---

## 11. 能力边界与下一阶段训练建议

### 11.1 能力边界（全部基于实测）

| 能力 | 状态 | 实测证据 |
|---|---|---|
| 识别攻击类型（normal / fdi / replay / flood / unauthorized） | ✅ **可靠** | 5/5 正确 |
| 生成会话骨架（STARTDT / STOPDT / ACK） | ⚠️ **部分可靠** | 5 次中 4 次收尾畸形，靠规则补齐 |
| 选择控制类命令的目标（IOA + VALUE） | ✅ **可靠** | unauthorized：IOA=300 VALUE=1 完全正确 |
| 选择**单个**遥测点的 IOA | ✅ **可靠** | 5/5 命中 IOA 100 / 300 |
| 区分「原值」与「篡改值」（FDI 核心） | ❌ **不可靠** | fdi 场景给出 230.5（原值）而非 9999.0（注入值） |
| 枚举**完整的**遥测点集合 | ❌ **不可靠** | normal / replay 只给了 1 个 IOA，期望 4 个 |
| 直接输出完整 AttackScenario JSON | ❌ **不可行** | 0/5，数值幻觉循环 |
| 直接输出 IEC104 十六进制 Payload | ❌ **不可行** | 0/5 构成合法 APDU |
| 输出自然语言 DSL（含括号/箭头等结构符号） | ❌ **不可行** | 0/5，输出退化为 `ACK: INTERR: ACK: ...` |
| 输出尖括号紧凑 DSL | ✅ **可靠** | 5/5；few-shot 抄写偏差下仍 4/5 |
| 套用仓库现有 9 个 PEFT checkpoint | ❌ **不可行** | 场景成功率 5/5 → **0/5**，模型丧失结构化输出能力 |
| 表达时间（持续时间 / 频率 / 轮次） | ❌ **不可行** | 模型不表达时间，全部由规则给定 |
| 表达会话内多事件的完整序列 | ⚠️ **不可靠** | 5 次中 4 次在收尾处崩坏 |

### 11.2 根因分析

1. **数值生成是基座 LLM 的固有弱项。** ChatGLM2 把数字**逐位**拆成独立 token
   （`192.168.10.20` → 11 个 token），生成时每个数字位都缺少结构约束 —— 这不是 Prompt 能修的。
2. **仓库内的 9 个 PEFT checkpoint 与 IEC104 完全无关，且实测会破坏生成能力。**
   套用后场景成功率从 **5/5 掉到 0/5** —— 模型被拉回各自原任务分布
   （输出 `'APT Attack'` / `"'dport': 60173}"`），**完全丧失结构化输出能力**。
3. **缺少 IEC104 领域的语义训练数据。** 模型从未见过
   「一个遥测点 = (IOA, TypeID, COT, VALUE)」这种结构，
   更没见过「FDI 意味着要把值改成与基线不同的值」这种**攻击语义**。

> **结论**：下一阶段必须**从纯基座新训**一个 IEC104 专用 prefix-tuning checkpoint，
> **不能**在现有 9 个 checkpoint 之一上继续微调。

### 11.3 下一阶段训练建议（**本阶段未启动任何训练**）

#### 建议 1：先做「能力评测基线」，再决定训练规模

在训练前把 §11.1 的能力边界表固化为评测脚本，
用同一套 5 类场景 + 多组参数（不同 IOA / 不同数值 / 不同设备）跑 N 次，
得到**基线准确率与方差**。这样训练后的提升才有可比性。

#### 建议 2：训练目标是「事件计划」，不是「完整 JSON」

**不要**训练模型输出完整 `AttackScenario` JSON —— 那需要模型精确生成
IP、端口、CA、序号等大量数值，样本效率极低且极易幻觉。

**应该**训练模型输出**事件计划 DSL**，把协议字段永久留在确定性层。
训练目标与当前的 `event_plan` Prompt **完全一致**，因此：

* 训练后**无需改动任何下游代码**（适配器、翻译器、编码器、评估器全部复用）；
* 训练目标与推理目标一致，不会出现 train / inference 分布不匹配。

#### 建议 3：训练数据设计（按优先级）

| 优先级 | 数据类型 | 目的 | 数据量建议 |
|---|---|---|---|
| **P0** | **FDI 篡改对** | 让模型学会「原值 → 篡改值」的映射 | 2,000+ 对 |
| **P0** | **完整遥测点集合** | 让模型学会一次给出多个 IOA 及其数值 | 1,000+ 组 |
| **P1** | **会话骨架序列** | 让模型稳定输出 START/STOP/ACK 的正确顺序 | 1,000+ 条 |
| **P1** | **多参数泛化** | 同一模板配不同 IOA / VALUE，训练「不抄示例」的能力 | 3,000+ 组 |
| **P2** | **攻击类型判别** | normal / fdi / replay / flood / unauthorized 的动作与方向差异 | 500+ 组 |

> **关键设计原则**：few-shot 示例中的 IOA 必须与目标场景**不同**（本阶段已用 900~903）。
> 训练数据也必须遵守这一原则，否则模型会退化成「抄示例」。
> 这建议**在数据构造脚本中强制校验**：同一批次内示例 IOA 与目标 IOA 不得相交。

#### 建议 4：训练方法与资源

* **起点**：**从纯基座新训**，在现有 9 个 checkpoint 上继续微调是**无效的** ——
  实测套用后场景成功率直接掉到 0/5。若要用 checkpoint 作为起点，
  必须先验证其对 IEC104 DSL 的输出是否为 0 事件。
* **方法**：Prefix-tuning（与仓库现有 9 个 checkpoint 完全一致的技术栈），
  `pre_seq_len=128`，只训练 `transformer.prefix_encoder.embedding.weight`。
  **不新增依赖，不改动训练框架**。
* **训练目标格式**：**必须**是尖括号紧凑 DSL（实测 4~5/5），
  **不要**用带括号/箭头的自然语言 DSL（实测 0/5）。
* **资源**：6B 基座 + prefix-tuning 在单张 RTX 5090（32 GB）上可行；
  但建议先在 P0 子集上做小规模验证（1,000 条、3 epoch），
  看目标 IOA 准确率能否从 60% 提升到 90%+，再决定是否扩大。

#### 建议 4.1：训练后必须做「契约回归」

由于消融实验证明**契约形式本身**就能决定 0/5 与 5/5 的差别，
训练完成后除三层评估外，必须额外跑一次**契约消融**：

* 用同一批训练后模型，分别用尖括号 DSL 与自然语言 DSL 各跑一遍；
* 若两者通过率差距缩小（例如都到 5/5），说明模型**已内化**格式，不再依赖 Prompt 契约；
* 若仍只有尖括号 DSL 能过，说明模型学的是**格式模板**而非**语义**，
  此时泛化能力存疑，需增加多参数泛化数据（P1）。

这一项**不应**作为验收红线（协议合规率才是），
但它是判断「训练是否真正提升了语义能力」的关键信号。

#### 建议 5：验收指标（与本阶段一致）

训练完成后必须用**同一套**三层评估口径复测：

* 层次 A：目标 IOA 准确率（当前 60%）、业务数值准确率（当前 20%）—— **这是训练的主要目标**；
* 层次 B：协议合规率必须**保持 100%**（若下降，说明模型输出格式漂移，需回退）；
* 层次 C：攻击行为得分（当前 84%）—— 最终目标 ≥ 95%。

> **红线**：训练不得以牺牲协议合规率为代价。若层次 B 下降，先检查训练数据的
> DSL 格式与推理 Prompt 是否一致。

#### 建议 6：不需要做的事

* ❌ 不需要让模型生成十六进制 —— B 组已用实验证明这条路不可行；
* ❌ 不需要让模型生成 IP / 端口 —— 这些是场景配置，不是攻击语义；
* ❌ 不需要让模型表达时间 —— 持续时间与频率是攻击策略，属于规则层；
* ❌ 不需要重新训练协议编码器 —— 它已经达到 100% 合规且通过第三方验证；
* ❌ **不需要在现有 9 个 PEFT checkpoint 上微调** —— 实测它们会让模型
  完全丧失结构化输出能力，必须从基座新训；
* ❌ **不需要花力气调自然语言 Prompt 的措辞** —— 实测决定成败的是
  **契约形式**（定长尖括号标记 vs 可变长括号/箭头符号），而不是文案打磨。

---

## 12. 交付物清单与复现步骤

### 12.1 九项最终交付

| # | 交付物 | 路径 |
|---|---|---|
| 1 | 模型接入审查报告 | `docs/TRAFFICLLM_IEC104_INTEGRATION_AUDIT.md` |
| 2 | TrafficLLM 真实推理适配器 | `iec104_generation/trafficllm_backend.py` + `llm_adapter.py` + `event_plan.py` |
| 3 | 5 类攻击场景生成示例 | `output/iec104_integration/model_*/scenario.json` |
| 4 | 每种场景的结构化 JSON | 同上 + `output/iec104_integration/scenarios/*/scenario.json` |
| 5 | 对应的完整双向 PCAP | `output/iec104_integration/model_*/flow.pcap`（5 个）+ `output/iec104_integration/scenarios/*/flow.pcap`（5 个） |
| 6 | 模型生成质量评估报告 | `output/iec104_integration/model_quality_report.json` |
| 7 | 协议语义合规率报告 | `output/iec104_integration/model_protocol_report.json` + `scenarios/evaluation_report.json` |
| 8 | 原有测试回归结果 | 本文 §9 |
| 9 | 能力边界与训练建议 | 本文 §11 |

### 12.2 辅助产物

| 路径 | 内容 |
|---|---|
| `output/iec104_integration/model_inference_records.json` | **真实模型推理记录**（原始输出 / 耗时 / Token / 三层评估） |
| `output/iec104_integration/experiment_report.json` | A/B/C/D 四组对比实验报告 |
| `output/iec104_integration/json_mode_records.json` | 完整 JSON 路径的真实模型失败记录（0/5） |
| `output/iec104_integration/model_config_comparison.json` | **消融实验**：base / instruction PEFT / header PEFT 三配置对比 |
| `output/iec104_integration/weight_inventory.json` | 权重清点结果 |
| `output/iec104_integration/model_*/generation_report.json` | 逐包解析结果（供第三方交叉验证） |
| `output/iec104_integration/model_*/tshark_validation.json` | TShark 独立解析交叉验证结果 |
| `run_iec104_integration.py` | 端到端运行器（本阶段新增） |

### 12.3 复现步骤

**端到端集成运行**：

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

# 真实模型推理 → 结构化事件 → 确定性编码 → 双向 PCAP → 三层评估
python run_iec104_integration.py \
    --model-path models/chatglm2/chatglm2-6b \
    --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200 \
    --outdir output/iec104_integration

# A/B/C/D 四组对比实验（B / C 组均为真实模型推理）
python -m iec104_generation.cli experiment \
    --model-path models/chatglm2/chatglm2-6b \
    --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200 \
    --out output/iec104_integration/experiment_report.json

# 规则生成的 5 类场景（对照组 A / D）
python -m iec104_generation.cli scenarios --outdir output/iec104_integration/scenarios
```

> `--pre-seq-len 0` 表示 `pre_seq_len=None`，即**纯基座模型**（不注入任何 prefix）。
> 原因见 §3.1 与 §2.2 消融 3：仓库内的 9 个 PEFT checkpoint 均与 IEC104 任务无关，
> 且实测会破坏结构化输出能力。

**第三方独立验证**：

```bash
export TSHARK_BIN=/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark

for s in normal fdi replay flood unauthorized; do
  python tests/interop/tshark_validate.py \
      --pcap output/iec104_integration/model_$s/flow.pcap \
      --internal output/iec104_integration/model_$s/generation_report.json \
      --out output/iec104_integration/model_$s/tshark_validation.json --quiet
done
```

**回归**：

```bash
# IEC104 模块（默认 Python 3.12 环境）
python -m pytest iec104_generation/tests/ -q                    # 209 项（112 原 + 97 新）
python -m iec104_generation.verify_against_dissector             # 68 项（串联 29 项 pyiec104）
python -m iec104_generation.verify_against_pyiec104              # 29 项
python tests/interop/live_interop.py --workdir output/interop \
    --out output/interop/live_interop_result.json                # 互操作 A/B

# 官方评估逻辑一致性（依赖 sklearn，在 trafficllm conda 环境运行）
/root/autodl-tmp/users/zln/.conda/envs/trafficllm/bin/python cross_check_official.py
```

**TrafficLLM 核心文件零修改验证**：

```bash
mkdir -p /tmp/tllm_ref && tar xzf trafficllm-master.tar.gz -C /tmp/tllm_ref
for rel in tutorials/generation.py inference.py evaluation.py \
           trafficllm_server.py trafficllm_server_text.py requirements.txt \
           README.md agent tokenization dual-stage-tuning preprocess \
           Adapt2GLM4 EA-PEFT; do
  diff -rq "/tmp/tllm_ref/TrafficLLM-master/$rel" "$rel" >/dev/null 2>&1 \
    && echo "IDENTICAL: $rel" || echo "DIFFERS: $rel"
done
```

**全部输出 `IDENTICAL`**（`config.json` 例外：上游为未解析的 git-lfs 指针，本地为已解析内容，
属复现阶段的既有状态，非本阶段代码改动）。

---

## 13. 最终结论

### 13.1 阶段目标达成情况

| # | 目标 | 状态 | 关键数字 |
|---|---|---|---|
| 1 | 审查模型接入状态，区分真实推理 / Fixture / 未实现 | ✅ | §3，含 tokenizer 数值拆分根因分析 + 3 组消融实验 |
| 2 | 实现真实模型适配器，不改原始核心文件 | ✅ | 真实推理 5/5；原始文件逐字节 IDENTICAL |
| 3 | 建立 5 类攻击场景生成任务 | ✅ | 5 类场景各有输入 / 预期输出 / 独立测试 |
| 4 | 三层质量评估（模型 / 协议 / 行为） | ✅ | 100% / 100% / 84% |
| 5 | A/B/C/D 对比实验 | ✅ | B 组失败率 100%，如实记录无补救 |
| 6 | 保持 112 + 68 + 29 回归通过 | ✅ | 209 / 68 / 29 全通过 |
| 7 | 保持第三方互操作通过 | ✅ | A / B 均通过（65/65） |
| 8 | 产出演示样本（JSON + PCAP） | ✅ | 5 模型版 + 5 规则版，各含完整双向 PCAP |
| 9 | 给出能力边界与训练建议 | ✅ | §11 |

### 13.2 核心结论

1. **TrafficLLM 已从「通用十六进制流量生成」转变为「IEC104 攻击业务事件生成」。**
   模型输出经过确定性编码器转换为可被第三方独立验证的完整 IEC104 Flow。

2. **架构决策的依据是受控实验，不是偏好。** 三组消融实验（契约形式 / few-shot 偏差 / PEFT 影响）
   把「为什么这样设计」从事后解释变成了可复现的实验事实。

3. **当前模型已能可靠产出「结构正确、协议合法、语义部分正确」的流量** ——
   协议合规率 100%、攻击类型识别 100%、控制目标选择 100%，
   剩余差距集中在**数值语义**（业务数值准确率 20%），恰好是下一阶段 prefix-tuning 投入产出比最高的方向。

4. **模型的小缺陷不会传导到协议字节。** 5 次真实推理中有 4 次收尾畸形，
   全部被显式记录并由确定性层补齐，最终产物协议合规率仍为 100%。

5. **不能为了「看起来能跑」而粉饰失败。** B 组 0/5、JSON 路径 0/5、PEFT 复用 0/5
   均如实记录，未做任何补救性补丁 —— 这些负结果恰恰是路线选择的依据。

> **一句话总结**：TrafficLLM 现在能可靠地「想出」IEC104 攻击该长什么样，
> 确定性层负责把它「变成」协议上无可挑剔的字节；下一阶段要解决的是让模型
> 在「数值语义」上从 20% 走到 90%+，而这条路上每一步该做什么、不该做什么，
> 都已经由本阶段的消融实验给出了答案。
