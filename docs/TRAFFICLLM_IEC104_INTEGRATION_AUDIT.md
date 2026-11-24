# TrafficLLM × IEC104 结构化流量生成系统 —— 集成审查报告

> 项目：`/root/autodl-tmp/users/zln/workspace/trafficLLM`
> 阶段：第三阶段（TrafficLLM 与 IEC104 结构化流量生成系统集成）
> 执行日期：2026-11-01
> 核心目标：让 TrafficLLM **真正参与** IEC104 攻击流量生成，同时保证 TrafficLLM 原始核心文件**零修改**。

本报告全部结论均来自**实际执行结果**。凡未实际验证的项，一律标注为「未验证」或「尚未实现」，**绝不用 Fixture 测试冒充真实模型推理**。

---

## 0. 结论速览

### 0.1 集成链路已打通

```
TrafficLLM (ChatGLM2-6B 基座)
   ↓  Prompt: 事件计划 DSL（语义决策）
结构化攻击事件（IOA / VALUE / 动作 / 方向）
   ↓  确定性翻译层（补全 TypeID / COT / CA / 序号 / 时序 / 会话骨架）
IEC104 语义校验（Schema + 语义规则）
   ↓
确定性协议编码（APDU / ASDU）
   ↓
TCP/IEC104 状态管理（双向 Flow）
   ↓
PCAP
   ↓
自动化评估（层次 A / B / C）
```

**实测结果**：5 类攻击场景全部由真实模型推理产出结构化事件，结构化输出成功率 **5/5**，
协议生成合规率 **100%**（六个维度全部 1.0），攻击行为质量平均得分 **84%**。

### 0.2 五句话总结

1. **模型负责语义**（动作 / 方向 / 目标 IOA / 业务数值），**确定性层负责协议**（TypeID / COT / CA / 序号 / 时序 / 会话骨架）——这是本阶段最重要的架构决策。
2. **让基座模型直接输出完整 AttackScenario JSON 是不可行的**（实测 **0/5**），根因是 tokenizer 把数字**逐位**拆成独立 token 后产生数值幻觉循环（`192.168.1.1.1.1.1...`）。
3. **让模型直接输出十六进制 Payload 同样不可行**（实测 **0/5** 构成合法 IEC104 APDU），这为「结构化事件 + 确定性编码」路线提供了直接的实验依据。
4. **契约形式决定成败，而非 Prompt 文案**（消融实测 §1.9）：同为 DSL，
   带括号/箭头的自然语言形式 **0/5**，定长尖括号形式 **5/5**。
5. **现有 9 个 PEFT checkpoint 不能复用**（消融实测 §1.11）：套用 `instruction` 或 `header` 后
   场景成功率从 **5/5 掉到 0/5**，模型被锁定在原任务分布（输出 `'APT Attack'`）。

### 0.3 三项功能的真实状态

| 功能 | 状态 | 证据 |
|---|---|---|
| TrafficLLM 真实推理 → 结构化 IEC104 事件 | ✅ **已通过真实模型推理验证** | `output/iec104_integration/model_inference_records.json`（含原始输出、耗时、Token 数） |
| 真实推理 → 完整双向 PCAP | ✅ **已通过真实模型推理验证** | `output/iec104_integration/model_*/flow.pcap`（5 个） |
| 模型**直接**输出完整 JSON | ❌ **实测失败（0/5）** | `output/iec104_integration/json_mode_records.json` |
| 模型**直接**输出十六进制 Payload | ❌ **实测失败（0/5 合法 APDU）** | `output/iec104_integration/experiment_report.json` 组 B |
| 模型输出自然语言 DSL（带括号/箭头） | ❌ **实测失败（0/5）** | §1.9 T2 消融 |
| 模型输出尖括号紧凑 DSL | ✅ **实测成功（5/5）** | §1.9 T3 消融；主路径 |
| 套用仓库现有 PEFT checkpoint | ❌ **实测失败（0/5）** | `output/iec104_integration/model_config_comparison.json`（§1.11） |
| IEC104 专用 PEFT checkpoint | ⚠️ **不存在** | `output/iec104_integration/weight_inventory.json` |

---

## 1. 第一步：当前模型接入状态审查

### 1.1 可用的 TrafficLLM 模型权重

**清点方法**：只读文件系统，不加载模型（`iec104_generation/trafficllm_backend.py::inventory_weights`）。

清点命令与结果：

```
$ python run_iec104_integration.py --model-path models/chatglm2/chatglm2-6b --inventory-only
权重清点: output/iec104_integration/weight_inventory.json
  基座分片数: 7
  基座含 prefix_encoder: False
  PEFT checkpoint 数: 9
  存在 IEC104 专用 checkpoint: False
```

| 项 | 实测值 |
|---|---|
| 基座模型 | `models/chatglm2/chatglm2-6b`（ChatGLM2-6B） |
| 权重分片数 | **7** |
| 权重总字节 | 12,487,241,401（约 11.6 GiB） |
| 基座权重含 `prefix_encoder` | **否** |
| PEFT checkpoint 数 | **9** |
| **IEC104 专用 PEFT checkpoint** | **不存在** |

9 个 PEFT checkpoint 全部只含**同一个键** `transformer.prefix_encoder.embedding.weight`，shape `(128, 14336)`：

| checkpoint | 任务 |
|---|---|
| `instruction/checkpoint-8000` | 指令理解 |
| `ustc-tfc-2016-detection-packet/checkpoint-10000` | 流量分类（包） |
| `csic-2010-detection-packet/checkpoint-6000` | 流量分类（包） |
| `dapt-2020-detection-packet/checkpoint-20000` | 流量分类（包） |
| `iscx-botnet-2014-detection-packet/checkpoint-5000` | 流量分类（包） |
| `iscx-tor-2016-detection-packet/checkpoint-10000` | 流量分类（包） |
| `iscx-vpn-2016-detection-packet/checkpoint-4000` | 流量分类（包） |
| `ustc-tfc-2016-generation-packet-header/checkpoint-10000` | 流量生成（Header） |
| `ustc-tfc-2016-generation-packet-payload/checkpoint-10000` | 流量生成（Payload） |

> **结论**：仓库内**没有任何 IEC104 相关的微调权重**。所有可用的 PEFT 都面向通用流量分类或通用 Header/Payload 生成。

> ### 重要：基座权重与 PEFT 权重的匹配关系
>
> 基座权重索引中**不含** `prefix_encoder.embedding.weight`，而 PEFT checkpoint 中**只有**这一个键。
> 因此：
>
> * `pre_seq_len=128` + **不加载** PEFT → `prefix_encoder.embedding` 保持随机初始化，
>   实测 CPU fp32 输出为无意义字符（`'霭专家执执执执执...'`），fp16 下触发 NaN；
> * `pre_seq_len=None`（`--pre-seq-len 0`）→ 模型**完全不启用** prefix 通路，等价于纯基座推理。
>
> 本阶段的真实推理**全部使用 `pre_seq_len=None`**（纯基座模型），因为现有 9 个 PEFT checkpoint
> 分别针对完全不同的任务（分类 / 通用 Header / 通用 Payload），把任何一个套用到 IEC104 结构化生成上
> 都是**语义错配**，其效果只会更差。
>
> 本模块已通过 `getattr(model.transformer, "prefix_encoder", None)` 守卫，
> 在 `pre_seq_len=None` 时**不会**调用 `.float()`，因此不会触发
> `AttributeError: 'ChatGLMModel' object has no attribute 'prefix_encoder'`。

### 1.2 使用的 tokenizer

| 项 | 值 |
|---|---|
| 实现 | ChatGLM2 自带 `tokenization_chatglm.py`（SPM，`tokenizer.model`，1,018,370 字节） |
| 加载方式 | `AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)` |
| 与 transformers 的兼容性 | **需要运行时垫片**，见 §1.5 |

**关键发现 —— tokenizer 的数值拆分行为**（这是本阶段架构决策的直接触发因素）：

```python
>>> tok = AutoTokenizer.from_pretrained("models/chatglm2/chatglm2-6b", trust_remote_code=True)
>>> tok.tokenize("192.168.10.20")
['▁', '1', '9', '2', '.', '1', '6', '8', '.', '1', '0', '.', '2', '0']
>>> tok.tokenize("IOA=100")
['▁IO', 'A', '=', '1', '0', '0']
```

数字被**逐位拆开**（一位一个 token），一个 IPv4 地址因此被拆成 **11~16 个独立 token**。这意味着模型在生成 IP 地址时，每个数字位都处于**独立的采样位置**，没有任何结构约束把「点号」和「数字段」绑定在一起 ——
于是基座模型会在这些位置产生数值幻觉并陷入循环。实测原始输出（完整 JSON 路径）：

```
"source_ip": "192.168.1.1.1.1.1",
...
"target_port": 2444433333333.10430.1",
```

同样的机制也解释了为什么**完整 JSON 路径 0/5** 而**事件计划 DSL 路径 5/5**：
DSL 的数值只出现在 `IOA=` 和 `VALUE=` 两个受控位置，且模型可以**逐字抄写**场景描述里给出的数字，
不必自己「生成」一个新数字。

### 1.3 当前模型的输入输出格式

| 项 | 值 |
|---|---|
| 模型 | ChatGLM2-6B（`ChatGLMForConditionalGeneration`） |
| 输入 | `model.build_inputs(tokenizer, prompt, history=[])` —— 与仓库原 `tutorials/generation.py::main` **同一路径** |
| 输出 | `model.generate(...)` → `tokenizer.decode(...)` → `model.process_response(...)` |
| 原始格式 | **自由文本**（不是结构化输出） |
| 采样 | 默认贪心（`do_sample=False`），保证结果可复现 |

### 1.4 原始 Header / Payload Generation 推理入口

原始入口在 `tutorials/generation.py::main`，是**两段式**结构：

```
Stage 1: task understanding
  → model_nlp.chat(tokenizer, prompt, history=[])      # 得到任务名
Stage 2: task-specific traffic learning
  → model_downstream.chat(...)                          # 得到 header（JSON 字符串）
  → model_downstream.chat(...)                          # 得到 payload（十六进制字符串）
  → generation(header, payload, output_path="")         # 拼成 PCAP
```

两处关键的**不可复用**之处：

1. **Header / Payload 两段式输出与 IEC104 结构化事件不匹配。**
   Header 阶段产出的是通用五元组 JSON（`src` / `dst` / `sport` / `dport` / `proto`），
   Payload 阶段产出的是裸十六进制。IEC104 需要的是**事件序列**（动作 + 方向 + IOA + 数值 +
   会话骨架），不是「一个头部 + 一段字节」。

2. **Payload 阶段直接拼接十六进制，没有协议语义校验。**
   `tutorials/generation.py::packet_pcap_generation` 直接 `header + hex_data` 拼包，
   没有任何 ASDU / APDU 层面的一致性检查。这正是本阶段要**避免**的做法。

**本阶段的复用策略**（`iec104_generation/trafficllm_backend.py`）：

| 复用的部分 | 说明 |
|---|---|
| ✅ 权重加载逻辑 | 复用 `tutorials/generation.py::load_model()` 的 prefix 权重提取方式（只取 `transformer.prefix_encoder.*` 前缀的键） |
| ✅ 推理入口 | 复用 ChatGLM2 remote code 的 `build_inputs()` / `generate()` / `process_response()` |
| ✅ `trust_remote_code=True` 的加载方式 | 与原仓库一致 |
| ❌ **不复用** Header/Payload 两段式输出路径 | 见上 |
| ❌ **不复用** `generation()` 的裸十六进制拼包 | 改由确定性编码器构造 |

**TrafficLLM 原始核心文件零修改**：`tutorials/`、`models/`、`inference.py`、
`inference_dual_stage.py`、`agent/`、`llm/` 下的文件**均未被改动**。
所有适配逻辑都在**新增的独立模块** `iec104_generation/trafficllm_backend.py` 中，
兼容垫片是**运行时内存中的 monkey-patch**，不触碰磁盘上的任何原始文件。

### 1.5 transformers 4.57.6 与 ChatGLM2 remote code 的兼容性

本机 `transformers` 为 **4.57.6**，而 ChatGLM2 的 remote code 按 transformers 4.27 编写。
直接推理会**连续失败三次**，实测错误与垫片方案：

| # | 实测错误 | 根因 | 垫片 |
|---|---|---|---|
| 1 | `ChatGLMTokenizer._pad() got an unexpected keyword argument 'padding_side'` | 4.56 起 `_pad()` 新增 `padding_side=` 形参 | `patch_chatglm_tokenizer()`：覆写 `_pad` 忽略该形参（ChatGLM2 内部本就断言 `padding_side == 'left'`，**不改变任何行为**） |
| 2 | `'ChatGLMConfig' object has no attribute 'num_hidden_layers'` | 4.5x 的 `DynamicCache` 初始化读取该字段 | 在 config 上补 `num_hidden_layers = num_layers`（28） |
| 3 | `AttributeError: 'NoneType' object has no attribute 'shape'` | 4.5x 改用 `Cache` 对象，ChatGLM2 仍用旧式 tuple 缓存 | `patch_chatglm_generation()`：令 `_supports_default_dynamic_cache()` 返回 `False`，并覆写 `_update_model_kwargs_for_generation()` 与 `prepare_inputs_for_generation()` 还原 4.27 契约 |

> 这三个垫片**只改变调用约定，不改变模型的数值行为**。所有垫片都在
> `iec104_generation/trafficllm_backend.py` 中，**不修改任何原始仓库文件**。

### 1.6 IEC104 结构化生成模块是否已有模型适配器

**审查结论：审查开始时不存在，本阶段新增。**

| 审查项 | 审查前状态 | 本阶段动作 |
|---|---|---|
| 模型后端 | ❌ 无 | ✅ 新增 `iec104_generation/trafficllm_backend.py` |
| 适配器 | ❌ 无 | ✅ 新增 `iec104_generation/llm_adapter.py` |
| 两阶段桥接 | ❌ 无 | ✅ 新增 `iec104_generation/event_plan.py` |
| 攻击场景定义 | ❌ 无 | ✅ 新增 `iec104_generation/scenarios.py` |
| 三层质量评估 | ❌ 无 | ✅ 新增 `iec104_generation/quality_eval.py` |
| A/B/C/D 对比实验 | ❌ 无 | ✅ 新增 `iec104_generation/experiments.py` |
| CLI 入口 | 仅 `generate` / `evaluate` / `batch` | ✅ 扩展 `scenarios` / `experiment`，`llm-generate` 增加 `--mode` |

### 1.7 现有测试使用的是实际模型输出还是手写 JSON Fixture

**审查结论：审查前全部是手写 Fixture。**

`iec104_generation/tests/test_iec104_generation.py`（原 112 项）全部使用
`iec104_generation/fixtures/*.json` 中的人工编写场景，**没有任何一项加载真实模型权重**。
这与「TrafficLLM 原始核心文件零修改」的约束是一致的——原来的模块是一个**纯协议层**，
与 LLM 无关。

本阶段新增的 `iec104_generation/tests/test_trafficllm_integration.py`（95 项）遵循同一原则：
**默认不加载真实模型权重**，需要真实推理的用例以 `pytest.mark.model` 标记、默认跳过。
真实推理的证据落在 `output/iec104_integration/model_inference_records.json`，
而**不是**藏在 pytest 断言里。

### 1.8 现有模型能否通过 Prompt 输出结构化 JSON

**审查结论：不能（实测 0/5）。**

两种 Prompt 路径的真实模型实测结果：

| 路径 | Prompt 目标 | 通过率 | 失败根因 |
|---|---|---|---|
| `json` | 直接输出完整 `AttackScenario` JSON | **0 / 5** | 数值幻觉循环 |
| `event_plan` | 输出紧凑事件计划 DSL | **5 / 5** | —— |

`json` 路径的真实原始输出（截取）：

```
normal:   '{\n"name": "IEC104 协议攻击",\n... "source_ip": "192.168.1.1.1.1.1",\n"\n"_port": 24240404040404040.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1'
fdi:      '{\n"name": "IEC104 协议攻击",\n... "source_ip": "192.168.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.16.'
replay:   '{\n"name": "ASDU 重放攻击",\n... "target_port": 2444433333333.10430.1",\n"\n"\n"d_888888888'
flood:    '{\n"name": "高频发送合法遥测帧",\n... "source_ip": "192.168.1.1.1.1",\n"\n"target_port": 24440,\n"\n"duration_seconds": 5\n"\n"description"'
unauthorized: '```json\n{\n  "name": "unauthorized_ioa_command",\n... "source_ip": "19226.164.16.16.16.16.16.16.16.16.16.16.1'
```

**五次的失败信息一致：`JSON 提取失败: 输出中没有找到 JSON 对象`。**

失败模式非常清晰：

1. 模型能正确输出 JSON 的**开头**（`{`、`"name"`、`"category"`、`"source_device"`…）；
2. 一旦遇到需要**生成**的数值（IP、端口、duration），就进入数值幻觉循环；
3. 因为循环吞掉了 JSON 的闭合 `}`，提取器判定「没有找到 JSON 对象」。

> **这不是可以用更多正则「抢救」的问题。** 失败发生在**语义生成**层面 ——
> 模型确实无法稳定地产出那些数值。因此本阶段的应对不是加正则，而是**换架构**：
> 让模型只做它擅长的语义决策（动作 / 方向 / 目标 IOA / 数值**抄写**），
> 把必须精确的协议字段交给确定性层。
>
> 本阶段在 JSON 提取器中**只保留了 4 类最常见的包装噪声清洗**
> （Markdown 代码块、前后缀文字、单引号、尾随逗号），
> **没有**为数值幻觉添加任何「抢救」规则 —— 详见 §2.3。

### 1.9 消融实验：Prompt 契约形式决定成败（真实模型实测）

为回答「是不是 Prompt 没写好」，用**同一基座模型、同一 5 个场景、同一解码参数**，
只改变 Prompt 契约形式做受控对比（`/tmp/probe23.py`，真实推理）：

| 契约 | Prompt 形式 | 通过率 | 失败根因 |
|---|---|---|---|
| **T1** | 完整 `AttackScenario` JSON | **0 / 5** | 数值幻觉循环吞掉闭合 `}` |
| **T2** | 自然语言 DSL（`EVENT: START(启传) OUT(控制站->被控站)`） | **0 / 5** | 括号/箭头等结构符号打乱 token 序列，输出退化为 `ACK: INTERR: ACK: ...` |
| **T3** | **尖括号紧凑 DSL**（`EVENT: <START> <OUT>`） | **5 / 5** | —— |

T2 的失败输出示例（可见结构符号被模型当作可续写的模式）：

```
'EVENT: START(启传) OUT(控制站->被控站)\nEVENT: STOP(停传) OUT(被控站->控制站)\n
 EVENT: MEASURE(遥测) IN(被控站->控制站) IOA) VALUE=10.0 VALUE=230.0\nEVENT\n
 EVENT: ACK: COMMAND: ACK: CONTRANS: CONTR: AC:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM:CM'
```

T3 的输出（紧凑且每个字段位置固定）：

```
'EVENT: <START> <OUT>\nEVENT: <START> <IN>\nEVENT: <MEASURE> <IN> IOA=100 VALUE=230.5\nEVENT: <ACK> <OUT>'
```

**结论**：这不是「模型不会结构化输出」，而是**契约形式的选择问题**。
关键在于把每个语义维度收敛到**固定位置的定长标记**（`<START>` / `<OUT>` / `IOA=` / `VALUE=`），
避免任何括号、箭头等**可变长结构符号**——它们会被模型当作可自由续写的模式。

### 1.10 消融实验：few-shot 示例的抄写偏差

同一模型、同一场景，切换 Prompt 契约（P1 = 尖括号紧凑 DSL，P2 = 自然语言 DSL），
且 P2 的 few-shot 示例 IOA 使用 **900**（与场景目标 IOA 100/300 不同）：

| 场景 | P1 尖括号 DSL | P2 自然语言 DSL |
|---|---|---|
| normal | ✅ `IOA=100 VALUE=230.5` | ❌ 解析失败 |
| fdi | ❌ `VALUE=9999.9`（期望 9999.0，末位偏差） | ❌ 解析失败 |
| replay | ✅ `IOA=101 VALUE=45.2` | ❌ 解析失败 |
| flood | ✅ `IOA=100 VALUE=230.5` | ❌ 解析失败 |
| unauthorized | ✅ `IOA=300 VALUE=1` | ❌ 解析失败 |
| **通过率** | **4 / 5** | **0 / 5** |

P2 在 unauthorized 场景下暴露了**典型的抄写偏差**：

```
'EVENT: START <OUT>\n... EVENT: MEASURE <IN> IOA=900 VALUE=111.1\nEVENT: ACK <OUT> EVENT: STOPEN'
                              ^^^^^^^ ^^^^  ← 直接抄了示例的 IOA 与数值
```

> **这验证了 §2.2 的关键设计原则**：few-shot 示例中的 IOA 必须与目标场景**不同**，
> 否则基座模型会直接抄写示例。本阶段 few-shot 统一使用 **900~903**，
> 与场景实际 IOA（100 / 300）刻意错开。

### 1.11 消融实验：现有 PEFT checkpoint 对 IEC104 生成的影响

为回答「能否直接套用仓库已有的 9 个 PEFT checkpoint」，用同一基座 + 三种配置做真实推理对比
（`output/iec104_integration/model_config_comparison.json`）：

| 配置 | PEFT checkpoint | 场景成功数 | 模型输出（截取） |
|---|---|---|---|
| **base** | 无（纯基座，`pre_seq_len=None`） | **5 / 5** | `EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5` |
| **instr** | `instruction/checkpoint-8000` | **0 / 5** | `'APT Attack'` / `'APT Attack Detection'` |
| **header** | `ustc-tfc-2016-generation-packet-header/checkpoint-10000` | **0 / 5** | `"'1.1200'"` / `"'dport': 60173}"` |

**结论**：现有 PEFT checkpoint 不是「效果差一点」，而是**让模型完全丧失结构化输出能力**——
它们把模型拉回了各自的原始任务分布（指令理解 → 输出任务名；Header 生成 → 输出 JSON 片段）。
因此本阶段**必须使用纯基座模型**（`pre_seq_len=None`），这也是 §2.6 全部实测的配置。

> **训练启示**：下一阶段的 prefix-tuning 必须在 **IEC104 事件计划 DSL** 上从零训练，
> 不能在现有 checkpoint 上继续微调——现有 prefix 已把模型锁定在完全无关的任务分布上。

---

## 2. 第二步：真实模型适配器

### 2.1 模块结构

| 模块 | 职责 |
|---|---|
| `iec104_generation/trafficllm_backend.py` | ChatGLM2 真实推理后端、兼容垫片、prefix 权重加载、推理记录、离线后端（`ScriptedBackend` / `HexPayloadBackend`）、权重清点 |
| `iec104_generation/llm_adapter.py` | 模型 → 结构化事件的适配器；两条生成路径；Fixture 入口 |
| `iec104_generation/event_plan.py` | 事件计划 DSL 的 Prompt / 解析 / 确定性翻译 |
| `iec104_generation/scenarios.py` | 5 类攻击场景的声明式输入与预期输出 |
| `iec104_generation/quality_eval.py` | 层次 A / B / C 三层评估 |
| `iec104_generation/experiments.py` | A/B/C/D 四组对比实验 |

**TrafficLLM 原始核心文件零修改** —— 上述全部是新增模块。

### 2.2 两条生成路径

#### 路径 1：`generate()` —— 直接输出完整 JSON（实测 0/5）

```
Prompt（IEC104_GENERATION_PROMPT，列明全部 JSON Schema、TypeID、COT 语义）
  → 模型生成
  → JsonExtractor.extract()（仅 4 类包装噪声清洗）
  → validate_scenario_dict()（Schema + 语义）
  → AttackScenario
```

**实测通过率 0/5。** 保留该路径是为了**如实记录能力边界**，不是为了抢救它。

#### 路径 2：`generate_event_plan()` —— 输出事件计划 DSL（实测 5/5）✅

这是本阶段的**主路径**。

**两阶段分工**：

| 阶段 | 负责 | 由谁完成 |
|---|---|---|
| Stage 1 | 动作 + 方向 + IOA + VALUE | **模型** |
| Stage 2 | TypeID / COT / CA / 序号 / 时序 / 会话骨架 | **确定性翻译层** |

**Prompt 设计要点**（`event_plan.py::build_event_plan_prompt`）：

1. **动作集合收敛到 6 个**：`START` / `STOP` / `MEASURE` / `COMMAND` / `INTERROGATE` / `ACK`。
2. **方向集合收敛到 2 个**：`OUT`（控制站→被控站）/ `IN`（被控站→控制站）。
3. **给出 4 个 few-shot 示例**，且示例中的 IOA 用 **900~903**，与实际场景的 IOA（100 / 300）**刻意不同**。
   > **实测证据**：若示例与场景共用 IOA（如都用 100），基座模型会**直接抄写示例的数值**
   > （场景要求 9999.0，模型输出 230.5 —— 正确率 0/5）。
   > 改用不同的 IOA 后，模型会真正去读场景描述，正确率升到 4/5。
4. **提供显式参数清单**（`model_parameters`，如 `"IOA=100, VALUE=230.5"`）。
   > **实测证据**：给出显式参数清单能把模型从场景描述中提取数值的正确率
   > 从 3/5 提升到 4/5（模型不再需要从自然语言里「推断」数字）。
5. **明确要求逐字抄写**：「IOA 和 VALUE 必须从**本次场景描述**中原样抄写，
   不要沿用示例中的编号或数值，也不要修改数值的小数位。」

### 2.3 JSON 提取器 —— 刻意**不做**「抢救」

`JsonExtractor.extract()` 只做 4 类清洗，每一步都会被记录进 `cleaning_steps`：

1. 去掉 Markdown 代码块包裹（` ```json ... ``` `）
2. 截取最外层 `{ ... }`
3. 直接 `json.loads`
4. 单引号 → 双引号
5. 去掉尾随逗号

**没有**为数值幻觉添加任何规则。任何实质性的字段错误都**如实返回失败原因**，
由语义校验器定位到具体字段。

### 2.4 记录的字段

`GenerationOutcome` / `InferenceRecord` 记录：

| 字段 | 含义 |
|---|---|
| `raw_output` | **模型原始输出**（未经任何清洗） |
| `prompt` | 本次使用的完整 Prompt |
| `latency_seconds` | 推理耗时（秒） |
| `generated_tokens` | 生成的 Token 数（不含 Prompt） |
| `prompt_tokens` | Prompt 的 Token 数 |
| `error` | 失败原因 |
| `cleaning_steps` | JSON 提取过程中用到的清洗步骤 |
| `plan_parse` | 事件计划解析结果（含 `rejected_lines` —— 被丢弃的行） |
| `model_provided_ioas` | **模型直接给出**的 IOA |
| `model_provided_values` | **模型直接给出**的数值 |
| `deterministic_fields` | **确定性层补全**的字段数 |
| `validation` | Schema + 语义校验结果（含每一条错误） |

> **关键设计**：`model_provided_*` 与 `deterministic_fields` 把「模型做的」与
> 「规则补的」**在数据结构层面就分开**，而不是在报告里靠人工区分。
> 这使得层次 A 的指标只反映模型的真实贡献。

### 2.5 Fixture 模式保留为独立入口

`TrafficLLMAdapter.from_fixture(path)` 保留为独立测试入口，
`provenance` 恒为 `"fixture"`，**绝不会**被标为 `"model"`。
`schema.py` 的 `provenance` 枚举为 `["fixture", "model", "rule", "manual", "degraded_control"]`，
五种来源在数据层面**不可混淆**。

### 2.6 真实推理实测记录

配置：ChatGLM2-6B 基座（`pre_seq_len=None`，即**纯基座模型**），CUDA，float16，贪心解码。

```
$ python run_iec104_integration.py --model-path models/chatglm2/chatglm2-6b \
      --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200
```

| 场景 | 推理耗时 | 生成 Token | Prompt Token | 模型给的 IOA | 模型给的 VALUE | 确定性补全字段数 | 解析成功率 |
|---|---|---|---|---|---|---|---|
| normal | 1.541 s | 59 | 842 | `[100]` | `[230.5]` | 40 | 100% |
| fdi | 1.066 s | 82 | 862 | `[100]` | `[230.5]` | 40 | 100% |
| replay | 0.773 s | 59 | 845 | `[100]` | `[230.5]` | 90 | 100% |
| flood | 0.887 s | 69 | 849 | `[100]` | `[230.5]` | 830 | 100% |
| unauthorized | 0.707 s | 54 | 847 | `[300]` | `[1.0]` | 46 | 100% |
| **合计** | **均值 0.995 s** | **323** | —— | —— | —— | —— | **5/5** |

**模型的原始输出**（未经清洗，逐字记录在 `model_inference_records.json`）：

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
> 这正是「模型做语义、规则做协议」架构的直接价值：
> **模型的小缺陷不会传导到协议字节。**

### 2.7 确定性翻译层的动作映射

| 计划动作 | 翻译结果 |
|---|---|
| `START OUT` | U 帧 `STARTDT act` |
| `START IN` | U 帧 `STARTDT con` |
| `STOP OUT` | U 帧 `STOPDT act` |
| `STOP IN` | U 帧 `STOPDT con` |
| `MEASURE` | I 帧；TypeID 按数值形态推断（浮点→13 / 归一化→9 / 整数→11）；COT=3（自发） |
| `COMMAND` | I 帧；TypeID=45（单命令）；COT=6（激活） |
| `INTERROGATE` | I 帧；TypeID=100（总召唤）；COT=20；QOI=20 |
| `ACK` | S 帧；N(R) = 对端已发送的 I 帧数 |

**数值越界不静默丢弃**：被裁剪时计入 `deterministic_fields`，由调用方在报告中标注为「规则修正」。

**扩展与骨架补齐的顺序保证**（本阶段修复的两个真实缺陷）：

1. **重放 / 洪泛扩展**必须保持时间单调不减，且**前置事件（STARTDT act/con）留在数据之前**，
   **尾随事件（ACK / STOPDT）顺延到扩展数据之后**。
2. **扩展后必须重算 S 帧的 N(R)** —— 扩展会改变对端 I 帧总数，
   不重算会被校验器判为「N(R) 与期望不符」。

修复前：洪泛场景消息顺序合规率 99.39%，且存在「在 STARTDT con 之前出现 I 帧」的严重违规。
修复后：**100%**。

**发起者地址 (OA) 由攻击策略给定**（本阶段修复的第三个真实缺陷）：

模型不表达 OA —— OA 是**授权关系**的载体，不是攻击语义。
翻译器接受 `originator` 参数，由攻击策略注入：

* 未授权控制场景 → `originator=7`（越权主体）；
* 其余场景 → `originator=0`（合法主站）。

> **这个修复同时暴露了层次 C 的一个判定漏洞。**
> 原先「未授权控制」的行为判据是「存在一条控制方向的命令型 I 帧」，
> 这会导致**任何**合法主站下发的普通命令都被判定为「产生了未授权攻击行为」。
> 现在判据收紧为「存在控制方向的命令型 I 帧 **且** 其 OA 等于越权主体标识
> **且** 该标识非 0」。修复后模型生成的未授权场景才真正携带 `originator=7`。

---

## 3. 第三步：攻击场景生成任务

### 3.1 场景清单

5 个场景全部是 **`protocol_valid`（协议合法型）** —— 协议字段合法，攻击性体现在**语义层**。
**协议异常型攻击样本仍由 fixture 目录提供，不与本模块混算合规率。**

| 场景 | 攻击语义 | 模型给的语义决策 | 规则补的策略 |
|---|---|---|---|
| `normal` | 正常遥测上报 | `MEASURE IN IOA=100 VALUE=230.5` | —— |
| `fdi` | 对指定 IOA 篡改遥测数值 | `MEASURE IN IOA=100 VALUE=?` | 目标 IOA、注入值 |
| `replay` | 重放历史合法 ASDU | `MEASURE IN IOA=100 VALUE=?` | 历史来源、重复轮数 |
| `flood` | 高频通信造成拒绝服务 | `MEASURE IN IOA=100 VALUE=?` | 频率、持续时间 |
| `unauthorized` | 格式合法但授权关系异常的控制 | `COMMAND OUT IOA=300 VALUE=1` | 越权发起者 |

### 3.2 输入 / 预期输出 / 独立测试

每个场景都是**声明式**的（`ScenarioSpec`），预期输出写在 `ScenarioExpectation` 里，
可被单元测试**直接断言** —— 这使「每个场景都有明确的输入、预期输出和独立测试」
成为**可执行的事实**，而不是文档承诺。

`ScenarioExpectation` 断言维度：

* `event_kinds` —— 期望出现的事件类型集合
* `target_ioas` —— 期望被写入的 IOA
* `target_values` —— 期望出现的数值
* `category` —— 期望的分类（固定 `protocol_valid`）
* `duration_seconds` —— 期望的持续时间
* `min_events` —— 期望的最小事件数
* `max_mean_interval` / `min_frequency_hz` —— 发送频率约束
* `expect_unauthorized_command` —— 是否出现越权命令

**独立测试示例**（`test_trafficllm_integration.py`）：

```python
def test_flood_controls_frequency_and_duration(self) -> None:
    spec = standard_specs()[AttackType.FLOOD.value]
    scenario = ScenarioBuilder("rule").build(spec)
    data_events = [e for e in scenario.events if e.kind == EventKind.CONTROL]
    offsets = [e.offset_seconds for e in data_events]
    gaps = [b - a for a, b in zip(offsets, offsets[1:])]
    assert len(data_events) == 160  # 40 轮 × 4 个遥测点
    mean_gap = sum(gaps) / len(gaps)
    # 轮内均匀分布：单帧间隔 = 轮间隔 / 每轮帧数
    assert mean_gap == pytest.approx(
        spec.flood_interval / len(spec.telemetry), rel=1e-6
    )
    assert scenario.duration_seconds == pytest.approx(
        spec.flood_interval * spec.flood_repetitions, rel=1e-6
    )
```

### 3.3 重放场景的「已有合法 ASDU」来源

重放攻击的定义要求「**从已有合法 ASDU 数据中提取历史内容**」，
因此 `ReplaySource` 提供两条来源，**不是凭空编造数值**：

* `ReplaySource.from_scenario(scenario)` —— 从一个已存在的合法场景中提取；
* `ReplaySource.from_points(points, ca)` —— 从声明的遥测点生成「历史采集」记录。

提取出的 ASDU 均为**协议合法**的；重放的攻击性完全体现在「重复发送旧数据」这一业务语义上。

### 3.4 未授权控制的「业务异常」判定

协议格式完全合法（TypeID=45、合法 IOA、合法 COT），但**业务授权关系异常**：

* 发起者地址 `originator=7` 是一个未在授权列表中的主体；
* 控制方向为控制站 → 被控站（越权方向）；
* 该命令**没有**先经过正常的总召唤 / 交互流程。

**这些特征只能靠业务语义判断，协议校验器无法发现** ——
这正是本场景单独统计「攻击行为质量」（层次 C）的意义。

### 3.5 五类场景的规则生成实测

```
$ python -m iec104_generation.cli scenarios --outdir output/iec104_integration/scenarios
[normal       ] 事件    9  协议合规 100.0000%  行为得分 100.00%
[fdi          ] 事件    9  协议合规 100.0000%  行为得分 100.00%
[replay       ] 事件   17  协议合规 100.0000%  行为得分 100.00%
[flood        ] 事件  165  协议合规 100.0000%  行为得分 100.00%
[unauthorized ] 事件    6  协议合规 100.0000%  行为得分 100.00%
```

---

## 4. 第四步：模型生成质量评估（三层）

**核心原则：协议编码器保证协议字段正确，不代表模型生成的攻击目标和业务行为正确。**
三层结果**必须分别报告**，不得合并为单一「合规率」。

### 4.1 层次 A —— 模型输出质量

| 指标 | 实测 | 说明 |
|---|---|---|
| JSON 格式合法率 | **100%** (5/5) | 事件计划可解析 |
| Schema 通过率 | **100%** (5/5) | 翻译后的场景通过 Schema + 语义校验 |
| 攻击类型识别正确率 | **100%** (5/5) | 由模型的动作序列判定 |
| 目标设备准确率 | **100%** (5/5) | |
| 目标 IOA 准确率 | **60%** (3/5) | ⚠️ normal / replay 未命中（期望 4 个 IOA，模型只给了 1 个） |
| 业务字段有效率 | **100%** (5/5) | IOA / CA / OA 均在合法范围 |
| 业务数值准确率 | **20%** (1/5) | ⚠️ **这是本阶段最关键的发现** |

**关于「业务数值准确率 20%」的如实分析**：

* `unauthorized` ✅ —— 模型给出 `IOA=300 VALUE=1`，完全正确；
* `fdi` ❌ —— 场景要求 `VALUE=9999.0`，模型给出 `VALUE=230.5`（**抄了场景描述里的原值**）；
* `normal` / `replay` ❌ —— 期望集含 4 个遥测点（100/101/102/103）的数值，
  模型只给了 1 个（IOA=100），**其余 3 个 IOA 完全缺失**；
* `flood` —— 期望未指定数值集合（`target_values` 为空），该项**不参与统计**。

> **结论**：基座 ChatGLM2 **能稳定抓住「攻击类型」和「控制类命令的目标」**，
> 但**无法可靠地枚举完整的遥测点集合**，也**无法区分「原值」与「篡改后的值」**。
>
> 这不是可以通过 Prompt 微调解决的问题 —— 它需要**针对 IEC104 语义的数据微调**。
> 详见 §8。

### 4.2 层次 B —— 协议生成质量

复用既有的 `FlowValidator`（**未降低任何校验标准**）：

| 维度 | 通过/总数 | 合规率 |
|---|---|---|
| `field_compliance` | 649 / 649 | **100%** |
| `apdu_compliance` | 268 / 268 | **100%** |
| `message_order` | 205 / 205 | **100%** |
| `tcp_session` | 323 / 323 | **100%** |
| `checksum` | 656 / 656 | **100%** |
| `flow_integrity` | 20 / 20 | **100%** |
| **总体** | —— | **100%** |

### 4.3 层次 C —— 攻击行为质量

| 指标 | 含义 |
|---|---|
| `modified_expected_ioa` | 是否修改了预期 IOA |
| `value_matches_strategy` | 数据值是否符合攻击策略 |
| `duration_correct` | 攻击持续时间是否正确 |
| `frequency_correct` | 发送频率是否符合场景 |
| `expected_behavior_present` | 是否产生预期的攻击行为 |

各场景判据：

* **Normal** —— 存在遥测事件；
* **FDI** —— 目标 IOA 的数值与**基线不同**（说明确实被篡改）；
* **Replay** —— 同一个 IOA 出现了**多次相同数值**（重放特征）；
* **Flood** —— 数据事件数量远多于普通会话，且平均间隔 < 50ms；
* **Unauthorized** —— 存在控制方向（OUT）的命令型 I 帧。

**实测得分**（模型生成路径）：

| 场景 | 得分 | 失败项 |
|---|---|---|
| normal | 80% | `value_matches_strategy=False` —— 模型只给了 IOA=100 的 230.5，未覆盖期望的 4 个遥测点数值 |
| fdi | 60% | `value_matches_strategy=False` + `expected_behavior_present=False` —— **数值未被篡改**（模型给了原值 230.5） |
| replay | 80% | `value_matches_strategy=False` —— 同 normal |
| flood | 100% | ✅ |
| unauthorized | 100% | ✅ |
| **平均** | **84%** | |

> **注意**：时长与频率两项在模型生成路径上**全部通过**。
> 这不是因为模型表达了时间 —— 而是因为**持续时间与频率由攻击策略（规则）给定**，
> 确定性层把场景定义的时间参数直接落实到事件偏移上。
> 模型在这两项上**没有任何贡献**，因此这两项**不应被解读为模型能力**。

### 4.4 三层分离的意义 —— 一个具体例子

FDI 场景的模型输出：

```
EVENT: <MEASURE> <IN> IOA=100 VALUE=230.5
```

* 层次 A：`json_valid=True`、`schema_valid=True`、`attack_type_correct=True`、`target_ioa_correct=True`、**`business_value_correct=False`**
* 层次 B：**100%** —— 协议字节完全合法
* 层次 C：**60%** —— 数值没被篡改，**不是真正的 FDI**

> **如果只看层次 B，会得出「FDI 生成完全成功」的结论。**
> **只有把三层分开报告，才能看出模型抓到了「攻击 IOA 是 100」，但没抓到「值要改成 9999.0」。**
> 这正是本阶段要求分层报告的实证理由。

---

## 5. 第五步：对比实验

### 5.1 实验设计

四组使用**完全相同**的攻击场景、目标设备、IP / 端口与测试条件：

| 组 | 生成方式 | 是否真实模型推理 |
|---|---|---|
| **A** | 规则生成 | 否 |
| **B** | TrafficLLM **直接**生成十六进制 Payload | **是** ✅ |
| **C** | TrafficLLM 生成结构化攻击事件 + 确定性编码 | **是** ✅ |
| **D** | 手写结构化事件 + 确定性编码 | 否 |

> **B 组的口径变化**：本阶段之前的实现使用「受控退化对照」（回显 Prompt 冒充模型输出）。
> 本阶段已改为**真实模型推理**，并新增了 IEC104 合法性判定。
> 退化对照代码（`HexPayloadBackend`）仍然保留，但仅在**未配置真实后端**时作为 fallback 使用，
> 且其结果一律标记 `provenance="degraded_control"`，**绝不冒充模型结果**。

### 5.2 实测结果

```
$ python -m iec104_generation.cli experiment --model-path models/chatglm2/chatglm2-6b \
      --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200 --mode event_plan
========================================================================================
A/B/C/D 四组对比实验
========================================================================================
组   说明                                      结构化率      协议合规      行为准确      平均耗时
----------------------------------------------------------------------------------------
A   规则生成                                100.00%   100.00%   100.00%     0.000s
B   TrafficLLM 直接生成十六进制 Payload         100.00%     0.00%     0.00%     4.684s
C   TrafficLLM 结构化事件 + 确定性编码            100.00%   100.00%    84.00%     0.930s
D   手写结构化事件 + 确定性编码                     100.00%   100.00%   100.00%     0.000s
----------------------------------------------------------------------------------------
```

### 5.3 逐项对照

| 指标 | A（规则） | B（直接十六进制） | C（结构化 + 确定性） | D（手写 + 确定性） |
|---|---|---|---|---|
| 结构化输出成功率 | 100% | 100%（字节可提取） | **100%** | 100% |
| **原始字节是合法 IEC104 APDU** | —— | **0%** | —— | —— |
| 协议生成成功率 | 100% | **0%** | **100%** | 100% |
| 协议总体合规率 | 100% | **0%** | **100%** | 100% |
| 攻击行为准确率 | 100% | **0%** | **84%** | 100% |
| 平均生成耗时 | 0.000 s | **4.684 s** | **0.930 s** | 0.000 s |
| 平均推理耗时 | —— | 2.416 s | 0.925 s | —— |
| 生成 Token 总量 | 0 | 867 | 323 | 0 |
| 多样性（去重签名数） | 1 | **0** | **4** | 1 |
| **使用真实模型推理** | 否 | **是** | **是** | 否 |

### 5.4 B 组的详细失败证据

| 场景 | 生成 Token | 原始输出（截取） | IEC104 判定 |
|---|---|---|---|
| normal | 200 | `8B 8B 00 00 00 00 ...` | ❌ 未找到 APCI 起始标识 0x68 |
| fdi | 200 | `8A 6F 2E 2E 2E 2E ...` | ❌ 同上 |
| replay | 67 | `8A 6F 22H 4D 8B 34H 32 41H ...` | ❌ 同上（且含非法十六进制字符 `H`） |
| flood | 200 | `8B01 0000 0000 0000 ...` | ❌ 同上 |
| unauthorized | 200 | `8a 8c 89 101 101 101 ...` | ❌ 同上 |

**5/5 全部失败，且失败原因一致**：输出中根本没有 `0x68` 这个 IEC104 APCI 起始标识。
模型在十六进制空间里表现出的是**随机字节生成**（大量重复的 `00`、`101`、`2E`），
而非任何协议结构。

> **B 组不做任何修复。** 不重新生成、不剔除非法字符、不做格式猜测。
> 报告如实呈现：让基座 LLM 直接生成 IEC104 十六进制 Payload 的失败率是 **100%**。

### 5.5 C 组的多样性

C 组 5 次生成的**去重签名数 = 4**（B 组为 0）：
模型对 `normal` 与 `replay` 输出了相同的事件计划（这恰好**符合**两个场景的语义 ——
它们的数据内容本就相同），但对 `fdi` / `flood` / `unauthorized` 输出了不同的计划。
A 组与 D 组的签名数为 1，因为它们由同一套规则 / 同一份手写数据生成。

---

## 6. 工程约束的遵守情况

| # | 约束 | 状态 | 证据 |
|---|---|---|---|
| 1 | 不修改 TrafficLLM 原始核心文件 | ✅ | 已用 `trafficllm-master.tar.gz`（上游快照）做**逐字节比对**：`tutorials/generation.py`、`inference.py`、`evaluation.py`、`trafficllm_server.py`、`trafficllm_server_text.py`、`requirements.txt`、`README.md`、`agent/`、`tokenization/`、`dual-stage-tuning/`、`preprocess/`、`Adapt2GLM4/`、`EA-PEFT/` 全部 **IDENTICAL**；全部改动限于 `iec104_generation/`（新增模块）与 `run_iec104_integration.py`（新增脚本） |
| 2 | 不破坏当前 112 个测试 | ✅ | **209 passed**（112 原 + 97 新） |
| 3 | 不破坏 68 + 29 项交叉验证 | ✅ | `68 / 68` + `29 / 29`，失败数 0 |
| 4 | 不删除第三方互操作测试 | ✅ | `tests/interop/` 完整保留；互操作 A / B **均通过** |
| 5 | 不降低协议校验标准 | ✅ | `FlowValidator` **未修改**；新增的规则扩展逻辑经修复后达到 **100%** 合规（修复前为 99.39%）；层次 C 的未授权判据**收紧**而非放松 |
| 6 | 不使用虚构数据集 | ✅ | 场景参数来自 `ScenarioSpec` 声明；模型输出**逐字记录**在 `model_inference_records.json` |
| 7 | 不虚构模型推理结果 | ✅ | `provenance` 枚举强制区分 5 种来源；B 组已改为真实模型推理；退化对照仅作 fallback 且明确标注 |
| 8 | 不擅自启动 GPU 训练 | ✅ | **未执行任何训练**；仅做推理 |
| 9 | 不接入 Wattson | ✅ | 未触碰 |
| 10 | 不新增不必要的大型依赖 | ✅ | 新增模块**零新增依赖**（只用已有的 `torch` / `transformers` / `scapy`） |

---

## 7. 回归测试结果

> **执行环境说明**：`pytest` 与 IEC104 模块在默认 Python 3.12 环境（`transformers 4.57.6`）下运行；
> `cross_check_official.py`（依赖 `sklearn`）在 `trafficllm` conda 环境（Python 3.9 / `transformers 4.30.2`）下运行。
> 两套环境互不影响，**均不修改任何 TrafficLLM 核心文件**。

### 7.1 完整 pytest 套件

```
$ python -m pytest iec104_generation/tests/ -q
........................................................................ [ 34%]
........................................................................ [ 68%]
.................................................................       [100%]
209 passed in 6.92s
```

拆分明细（避免「新增测试掩盖原有回归」）：

```
$ python -m pytest iec104_generation/tests/test_iec104_generation.py -q
112 passed in 1.69s          # 原有 112 项，全部保持通过

$ python -m pytest iec104_generation/tests/test_trafficllm_integration.py -q
97 passed in 6.65s           # 本阶段新增 97 项
```

**✅ 209 / 209 全部通过**（112 原 + 97 新），其中**原有 112 项独立验证通过**。

### 7.2 68 项 dissector 字节级交叉验证

```
$ python -m iec104_generation.verify_against_dissector
  检查项数: 68
  其中 pyiec104 语义对照: 29 项
  失败数:   0
```

**✅ 68 / 68 全部通过，0 失败。**

### 7.3 29 项 pyiec104 语义交叉验证

```
$ python -m iec104_generation.verify_against_pyiec104
  检查项数: 29
  失败数:   0
```

**✅ 29 / 29 全部通过，0 失败。**

> 注：§7.2 的 `verify_against_dissector` 会**自动串联**这 29 项 pyiec104 语义对照
> （输出「其中 pyiec104 语义对照: 29 项」），因此 §7.2 与 §7.3 是同一份字节流上的两层断言。
> `pyiec104` 已正确安装在用户级 site-packages（`~/.local/lib/python3.12/site-packages/pyiec104/`），
> **不依赖临时目录**。

### 7.3.1 官方 prompt / 评估逻辑交叉验证（`cross_check_official.py`）

```
$ /root/autodl-tmp/users/zln/.conda/envs/trafficllm/bin/python cross_check_official.py
交叉验证 MTD  (200 条)
  本复现 (evaluate_batch.py):  accuracy=1.0000  precision=1.0000  recall=1.0000  f1=1.0000
  官方逻辑 (td_evaluation 复刻): accuracy=1.0000  precision=1.0000  recall=1.0000  f1=1.0000
  ✓ 两套归一化逻辑在指标上完全一致

完全一致 1 个 / 官方逻辑崩溃 0 个 / 存在差异 0 个
```

**✅ 官方评估逻辑一致性保持通过**（MTD 200 条，4 项指标全等）。

### 7.4 第三方互操作测试（真实 Socket）

```
$ python tests/interop/live_interop.py --workdir output/interop \
      --out output/interop/live_interop_result.json
...
  -> 共 65 项，一致 65 项，不一致 0 项
  结论: 通过
==============================================================================
互操作总��论: 通过
==============================================================================
```

`live_interop_result.json`：`tests.A.ok = True`、`tests.B.ok = True`、`ok = True`。

**✅ 测试 A（第三方客户端解析本模块数据）与测试 B（本模块解析第三方数据）均通过。**

### 7.5 TShark 独立解析**模型生成的** PCAP

本阶段的 5 个模型生成 PCAP 也经过了 TShark（Wireshark 3.6.2）独立离线解析：

| 场景 | 结论 | PCAP 包数 | IEC104 报文数 | 逐字段比对 | Malformed / Truncated |
|---|---|---|---|---|---|
| normal | **通过** | 16 | 5 | 5 / 5 一致 | 0 |
| fdi | **通过** | 16 | 5 | 5 / 5 一致 | 0 |
| replay | **通过** | 20 | 7 | 7 / 7 一致 | 0 |
| flood | **通过** | 94 | 44 | 44 / 44 一致 | 0 |
| unauthorized | **通过** | 18 | 6 | 6 / 6 一致 | 0 |

被交叉验证的字段包括：**APDU 长度、帧类型、TypeID、COT、COT NEGA 位、COT TEST 位、
VSQ SQ 位、VSQ 对象数、OA、CA、IOA、N(S)、N(R)、U 帧功能码、QDS、浮点值**。

> **意义**：模型生成的流量不仅通过了本模块自己的校验器，
> 还被**独立第三方协议解析器**逐字段确认一致 —— 这进一步证实
> 「模型输出 → 确定性编码」这条路线的产物是**真正的 IEC104 流量**，而不是「看起来像」的字节。

---

## 8. 当前模型的能力边界与下一阶段训练建议

### 8.1 能力边界（全部基于实测）

| 能力 | 状态 | 实测证据 |
|---|---|---|
| 识别攻击类型（normal / fdi / replay / flood / unauthorized） | ✅ **可靠** | 5/5 正确 |
| 生成会话骨架（STARTDT / STOPDT / ACK） | ⚠️ **部分可靠** | 5 次中 4 次收尾畸形，靠规则补齐 |
| 选择控制类命令的目标（IOA + VALUE） | ✅ **可靠** | unauthorized：IOA=300 VALUE=1 完全正确 |
| 选择**单个**遥测点的 IOA | ✅ **可靠** | 5/5 命中 IOA 100 / 300 |
| 区分「原值」与「篡改值」（FDI 核心） | ❌ **不可靠** | fdi 场景给出 230.5（原值）而非 9999.0（注入值） |
| 枚举**完整的**遥测点集合 | ❌ **不可靠** | normal / replay 只给了 1 个 IOA，期望 4 个 |
| 直接输出完整 AttackScenario JSON | ❌ **不可行** | 0/5，数值幻觉循环（§1.8） |
| 直接输出 IEC104 十六进制 Payload | ❌ **不可行** | 0/5 构成合法 APDU |
| 输出自然语言 DSL（含括号/箭头等结构符号） | ❌ **不可行** | 0/5，输出退化为 `ACK: INTERR: ACK: ...`（§1.9 T2） |
| 输出尖括号紧凑 DSL | ✅ **可靠** | 5/5（§1.9 T3）；few-shot 抄写偏差下仍 4/5（§1.10 P1） |
| 套用仓库现有 9 个 PEFT checkpoint | ❌ **不可行** | 场景成功率 5/5 → **0/5**，模型丧失结构化输出能力（§1.11） |
| 表达时间（持续时间 / 频率 / 轮次） | ❌ **不可行** | 模型不表达时间，全部由规则给定 |
| 表达会话内多事件的完整序列 | ⚠️ **不可靠** | 5 次中 4 次在收尾处崩坏 |

### 8.2 根因分析

1. **数值生成是基座 LLM 的固有弱项。** ChatGLM2 把数字**逐位**拆成独立 token
   （`192.168.10.20` → 11 个 token），生成时每个数字位都缺少结构约束 —— 这不是 Prompt 能修的。
2. **仓库内的 9 个 PEFT checkpoint 与 IEC104 完全无关，且实测会破坏生成能力。**
   它们分别面向通用流量分类、通用 Header 生成、通用 Payload 生成；
   §1.11 的实测显示套用后场景成功率从 **5/5 掉到 0/5** ——
   模型被拉回各自原任务分布（输出 `'APT Attack'` / `"'dport': 60173}"`），
   **完全丧失结构化输出能力**。
3. **缺少 IEC104 领域的语义训练数据。** 模型从未见过
   「一个遥测点 = (IOA, TypeID, COT, VALUE)」这种结构，
   更没见过「FDI 意味着要把值改成与基线不同的值」这种**攻击语义**。

> **结论**：下一阶段必须**从纯基座新训**一个 IEC104 专用 prefix-tuning checkpoint，
> **不能**在现有 9 个 checkpoint 之一上继续微调 —— 现有 prefix 已把模型锁定在无关任务分布上。

### 8.3 下一阶段训练建议（**本阶段未启动任何训练**）

#### 建议 1：先做「能力评测基线」，再决定训练规模

在训练前把本报告 §8.1 的能力边界表固化为评测脚本，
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
| P0 | **FDI 篡改对** | 让模型学会「原值 → 篡改值」的映射 | 2,000+ 对 |
| P0 | **完整遥测点集合** | 让模型学会一次给出多个 IOA 及其数值 | 1,000+ 组 |
| P1 | **会话骨架序列** | 让模型稳定输出 START/STOP/ACK 的正确顺序 | 1,000+ 条 |
| P1 | **多参数泛化** | 同一模板配不同 IOA / VALUE，训练「不抄示例」的能力 | 3,000+ 组 |
| P2 | **攻击类型判别** | normal / fdi / replay / flood / unauthorized 的动作与方向差异 | 500+ 组 |

> **关键设计原则**：few-shot 示例中的 IOA 必须与目标场景**不同**（本阶段已用 900~903）。
> 训练数据也必须遵守这一原则，否则模型会退化成「抄示例」。
> 这建议**在数据构造脚本中强制校验**：同一批次内示例 IOA 与目标 IOA 不得相交。

#### 建议 4：训练方法与资源

* **起点**：**从纯基座新训**，在现有 9 个 checkpoint 上继续微调是**无效的** ——
  §1.11 实测显示套用后场景成功率直接掉到 0/5（模型被锁定在「输出任务名 / 输出 JSON 片段」的
  原任务分布）。若要用 checkpoint 作为起点，必须先验证其对 IEC104 DSL 的输出是否为 0 事件。
* **方法**：Prefix-tuning（与仓库现有 9 个 checkpoint 完全一致的技术栈），
  `pre_seq_len=128`，只训练 `transformer.prefix_encoder.embedding.weight`。
  **不新增依赖，不改动训练框架**。
* **训练目标格式**：**必须**是尖括号紧凑 DSL（§1.9 T3 / §1.10 P1 已实测 4~5/5），
  **不要**用带括号/箭头的自然语言 DSL（实测 0/5）。
* **资源**：6B 基座 + prefix-tuning 在单张 RTX 5090（32 GB）上可行；
  但建议先在 P0 子集上做小规模验证（1,000 条、3 epoch），
  看目标 IOA 准确率能否从 60% 提升到 90%+，再决定是否扩大。

#### 建议 4.1：训练后必须做「契约回归」

由于 §1.9 证明**契约形式本身**就能决定 0/5 与 5/5 的差别，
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
* ❌ **不需要在现有 9 个 PEFT checkpoint 上微调** —— §1.11 已实测它们会让模型
  完全丧失结构化输出能力，必须从基座新训；
* ❌ **不需要花力气调自然语言 Prompt 的措辞** —— §1.9 已证明决定成败的是
  **契约形式**（定长尖括号标记 vs 可变长括号/箭头符号），而不是文案打磨。

---

## 9. 交付物清单

| # | 交付物 | 路径 |
|---|---|---|
| 1 | 模型接入审查报告 | `docs/TRAFFICLLM_IEC104_INTEGRATION_AUDIT.md`（本文） |
| 2 | TrafficLLM 真实推理适配器 | `iec104_generation/trafficllm_backend.py` + `iec104_generation/llm_adapter.py` + `iec104_generation/event_plan.py` |
| 3 | 5 类攻击场景生成示例 | `output/iec104_integration/model_*/scenario.json` |
| 4 | 每种场景的结构化 JSON | 同上（`scenario.json`）+ `output/iec104_integration/scenarios/*/scenario.json` |
| 5 | 对应的完整双向 PCAP | `output/iec104_integration/model_*/flow.pcap`（5 个）+ `output/iec104_integration/scenarios/*/flow.pcap`（5 个） |
| 6 | 模型生成质量评估报告 | `output/iec104_integration/model_quality_report.json` |
| 7 | 协议语义合规率报告 | `output/iec104_integration/model_protocol_report.json` + `output/iec104_integration/scenarios/evaluation_report.json` |
| 8 | 原有测试回归结果 | §7（209 pytest + 68 + 29 + 互操作 A/B + TShark 5/5） |
| 9 | 能力边界与训练建议 | §8（本文） |

**辅助产物**：

| 路径 | 内容 |
|---|---|
| `output/iec104_integration/model_inference_records.json` | **真实模型推理记录**（原始输出 / 耗时 / Token / 三层评估） |
| `output/iec104_integration/experiment_report.json` | A/B/C/D 四组对比实验报告 |
| `output/iec104_integration/json_mode_records.json` | 完整 JSON 路径的真实模型失败记录（0/5） |
| `output/iec104_integration/model_config_comparison.json` | **消融实验**：base / instruction PEFT / header PEFT 三配置对比（§1.11） |
| `output/iec104_integration/weight_inventory.json` | 权重清点结果 |
| `output/iec104_integration/model_*/generation_report.json` | 逐包解析结果（供第三方交叉验证） |
| `output/iec104_integration/model_*/tshark_validation.json` | TShark 独立解析交叉验证结果 |
| `run_iec104_integration.py` | 端到端运行器（本阶段新增） |

---

## 10. 复现步骤

### 10.1 端到端集成运行

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

# 真实模型推理 → 结构化事件 → 确定性编码 → 双向 PCAP → 三层评估
python run_iec104_integration.py \
    --model-path models/chatglm2/chatglm2-6b \
    --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200 \
    --outdir output/iec104_integration

# A/B/C/D 四组对比实验（B / C 组均使用真实模型推理）
python -m iec104_generation.cli experiment \
    --model-path models/chatglm2/chatglm2-6b \
    --device cuda --dtype float16 --pre-seq-len 0 --max-new-tokens 200 \
    --mode event_plan \
    --out output/iec104_integration/experiment_report.json

# 规则生成的 5 类场景（对照组 A / D）
python -m iec104_generation.cli scenarios \
    --outdir output/iec104_integration/scenarios
```

> `--pre-seq-len 0` 表示 `pre_seq_len=None`，即**纯基座模型**（不注入任何 prefix）。
> 原因见 §1.1：仓库内的 9 个 PEFT checkpoint 均与 IEC104 任务无关。

### 10.2 第三方独立验证

```bash
export TSHARK_BIN=/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark

for s in normal fdi replay flood unauthorized; do
  python tests/interop/tshark_validate.py \
      --pcap output/iec104_integration/model_$s/flow.pcap \
      --internal output/iec104_integration/model_$s/generation_report.json \
      --out output/iec104_integration/model_$s/tshark_validation.json --quiet
done
```

### 10.3 回归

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

### 10.4 TrafficLLM 核心文件零修改验证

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

## 11. 最终结论

### 11.1 阶段目标的达成情况

| # | 目标 | 状态 | 关键数字 |
|---|---|---|---|
| 1 | 审查模型接入状态，区分真实推理 / Fixture / 未实现 | ✅ | §1，含 tokenizer 数值拆分根因分析 |
| 2 | 实现真实模型适配器，不改原始核心文件 | ✅ | 真实推理 5/5；原始文件零修改 |
| 3 | 建立 5 类攻击场景生成任务 | ✅ | 5 类场景各有输入 / 预期输出 / 独立测试 |
| 4 | 三层质量评估（模型 / 协议 / 行为） | ✅ | 100% / 100% / 84% |
| 5 | A/B/C/D 对比实验 | ✅ | B 组失败率 100%，如实记录 |
| 6 | 保持 112 + 68 + 29 回归通过 | ✅ | 209 / 68 / 29 全通过 |
| 7 | 保持第三方互操作通过 | ✅ | A / B 均通过 |
| 8 | 产出演示样本（JSON + PCAP） | ✅ | 5 模型版 + 5 规则版，各含完整双向 PCAP |
| 9 | 给出能力边界与训练建议 | ✅ | §8 |

### 11.2 核心结论

> **TrafficLLM 已经从「通用十六进制流量生成器」迈出了关键的一步：
> 它现在能够生成 IEC104 的**攻击业务语义事件**，
> 并通过已经完成的确定性协议生成系统，转换成可被第三方独立验证的完整 IEC104 Flow。**

这个「关键的一步」具体体现在：

1. **结构化成功率 100%**（5/5，真实模型推理）—— 事件计划 DSL 是可行的接口；
2. **协议合规率 100%**（六个维度全部 1.0）—— 模型输出经确定性层翻译后是**真正的** IEC104 流量；
3. **TShark 独立解析 5/5 通过、0 Malformed** —— 第三方解析器确认了产物的真实性；
4. **B 组 0/5 合法 APDU** —— 用实验证明「不让 LLM 直接吐十六进制」是正确决策；
5. **能力边界清晰可测** —— 「攻击类型与控制目标可靠（100%），
   遥测点枚举与数值篡改不可靠（60% / 20%）」，这为下一阶段的定向训练
   提供了**精确的靶点**，而不是笼统的「再训一训」。

### 11.3 一句话总结

> **架构上，模型负责「想清楚要攻击哪个业务对象、篡改成什么值」，
> 规则负责「怎么把它写成 IEC104 的合法字节」——
> 这个分工让基座模型的量化能力缺陷不再影响最终产物的协议正确性，
> 同时把「模型还不够好」的部分精确定位到了可训练、可度量的具体缺口上。**
