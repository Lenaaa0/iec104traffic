# TrafficLLM IEC104 EventPlan DSL V2 —— 攻击语义参数表达与生成稳定性升级

- **文档版本**：`eventplan-v2.3`（2026-11-02 复审修订）
- **编写日期**：2026-11-01
- **执行者**：Cursor（AI 工程师）
- **验收人**：GPT Technical Lead（待审核）
- **被测模型（SUT）**：ChatGLM2-6B **纯基座**，未加载 PEFT checkpoint
- **关联执行报告**：`reports/EXECUTION_REPORT.md`

---

## 0. 摘要

本轮把 EventPlan 从 V1（松散分隔、语义不清、模型贡献不可测）升级为 **DSL V2**
（竖线分隔的紧凑结构化协议），并引入 **`TRANSFORM` 字段**表达 FDI 变换策略。

**核心结论（全部来自真实 ChatGLM2-6B 推理，50 案例冻结基线配对比较）**：

| 指标 | 上一轮基线 | 本轮 DSL V2 | 变化 |
|---|---:|---:|---:|
| DSL 格式合法率 | 40.00% | **100.00%** | **+60.00 pp** |
| 有效事件行比例 | 63.57% | **100.00%** | **+36.43 pp** |
| 被拒绝事件行比例 | 36.43% | **0.00%** | **−36.43 pp** |
| 字段粘连问题 | 5 例 | **0 例** | 消除 |
| Token 截断率 | 22.00%（11/50） | **0.00%** | 消除 |
| 重复生成率 | 22.00%（11/50） | **0.00%** | 消除 |
| 多 IOA 集合完全匹配率 | 0.00%（0/5） | **100.00%（5/5）** | **+100.00 pp** |
| 业务数值准确率 | 58.00% | **87.50%** | **+29.50 pp** |
| **攻击行为整体通过率** | 64.00%（32/50） | **98.00%（49/50）** | **+34.00 pp** |
| FDI 显式目标值提取 | 0/5 | **5/5（100%）** | 达标 |
| FDI 变换策略「模型自身表达式语义正确率」 | 0/5 | **3/5（60%）** | 见 §6.3 口径说明 |
| FDI 变换策略「规则按权威策略求值正确率」 | 0/5 | **5/5（100%）** | 合成结果，非模型能力 |
| FDI 变换策略「模型自己算对数值」 | 0/5 | **0/5（0%）** | **未改善（算术能力上限）** |
| 规则回退（rule_fallback）案例 | — | **0 / 50** | — |
| 模型直接生成事件数 | 51 | **56** | +5 |
| 模型直接给出关键参数数 | — | **190**（3.8/案例） | — |

**必须同时读的三件事**：

1. **FDI 变换策略的「模型自己算对数值」仍是 0/5**。这不是 Prompt 或 DSL 的
   缺陷 —— 独立算术实验（`run_dev_fdi_arith_systematic.py`）证明
   **ChatGLM2-6B 基座模型纯算术准确率仅 50%（5/10），小数乘法 0/3**。
   本轮的解决方式是**把「表达攻击策略」交给模型、把「确定性算术」交给规则引擎**，
   并把两个指标**分开统计**（详见 §6.3）。

2. **模型自己写的变换策略只有 3/5 正确**（2026-11-02 复审发现）。
   初版只报了「规则按权威策略求值 5/5」，会给出「模型完全理解了攻击语义」
   的错误印象 —— 实际有 2/5 抄错了策略参数本身
   （`原值加上 1000.0` → `原值加上 1000000.0`）。详见 §6.3。

3. **「字段完整率 100%」不等于「字段值正确」**。实测存在**字段齐全但值抄错**
   的情况：`ORIGINATOR=99`→`9`、`DURATION_MS=300`→`3000`、
   `REC_ID=HIST-10044-02`→`HIST-100444-02`、`ORIGINAL_VALUE=120`→`10`。
   本轮新增**模型字段级准确率**指标专门暴露这类错误（详见 §7.3、§8.5）。

---

## 1. 设计依据：全部来自真实模型实测

本文档的每一条设计决策都来自**真实 ChatGLM2-6B 推理**，不是推测。
实验脚本与结论对照：

| 现象 | 根因 | 对策 | 证据脚本 |
|---|---|---|---|
| 核心 Prompt 含 `EVENT\|动作\|…` 字面模板行时，模型输出 `EVENT\|动作`（4 token） | **模板吸引**：基座模型把字面模板当「要输出的内容」 | 核心 Prompt **不含任何 `EVENT\|` 字面行** | `run_dev_prompt_factorial.py` |
| few-shot 用 `<目标IOA>` 占位符时，模型原样输出 `IOA=<目标IOA>` | **占位符照抄** | few-shot 一律用**哑元数值** | `run_placeholder_probe.py` |
| few-shot 用低区分度哑元（`1.5` / `2.5`）时，模型把哑元抄进 `TARGET_VALUE` | **数值锚定** | 哑元改成**高区分度**数值（`987.654` / `123.456`） | `run_dev_fdi_transform_probe4.py` |
| 一次推理写多行时，从第 2 行起必然退化（字段粘连 / 数字拼接） | **多行粒度退化** | 采用 **M2 调用粒度**：每个事件独立推理 | `run_dev_prompt_factorial.py` |
| 写完事件行后模型追加散文（`\n\n请注意`） | 生成期守卫**不能撤销**已生成 token | **整行完成守卫**：合法事件行 + 换行符 ⇒ 立即停止 | `event_plan_v2.py::_CompleteLineStop` |
| 合法事件行后跟 `\|END`（同行）时，整行被当终止行丢弃 | **解析器缺陷** | 剥离 `END` 段，保留事件行本体 | `run_dev_fdi_diagnose.py` |
| FDI 变换策略：模型**照抄哑元**而非计算 | **算术能力不足 + 数值锚定** | 引入 `TRANSFORM` 字段：**模型表达策略，规则确定性求值** | `run_dev_fdi_arith_systematic.py`、`run_dev_fdi_transform_probe5.py` |
| Flood 帧间隔 ``2.5ms`` 被截成 ``2ms`` | **输入构造器精度丢失**（`int(round(x*1000))`） | `GAP_MS` / `DURATION_MS` 改为**浮点毫秒**，输入与 Ground Truth 严格一致 | 2026-11-02 复审（`flood_09` / `flood_10`） |
| 模型把策略参数抄错（`1000.0` → `1000000.0`） | **辅助字段精确搬运能力不足** | 拆分三个指标：**模型自身表达式** / **规则按权威策略求值** / **模型自算数值** | 2026-11-02 复审（`fdi_07` / `fdi_09`） |

### 1.1 关键消融结果

**Prompt 全因子消融（开发集 12 案例，24 组）**：

```
no_tpl/ph/dummy/M2   all=10/12  ioa=12 fmt=11 val=11   ← 采用
tpl/ph/dummy/M2      all= 9/12  ioa=12 fmt=10 val=11
tpl/ph/ph/M2         all= 9/12  ioa=11 fmt=10 val=11
tpl/ph/dummy/M1      all= 7/12  ioa=10 fmt= 8 val=11
no_tpl/prose/dummy/M2 all= 6/12 ioa= 6 fmt=10 val= 8
no_tpl/ph/ph/M2      all= 3/12  ioa= 3 fmt= 3 val= 6
tpl/prose/none/M1    all= 0/12  ioa= 0 fmt= 0 val= 3
```

三个因子各自独立且必需：**核心无模板行**、**规格段含占位符模板行**、
**few-shot 用哑元数值**。调用粒度 **M2** 是第四个必需因子。

**FDI 变换策略：纯算术能力系统评估（10 题 × 3 种 Prompt 风格）**：

```
plain     5/10 (50.0%)      equation  6/10 (60.0%)      stepwise  0/10 (0.0%)

按题型（plain 风格）:
  mul_decimal          0/3      ← 小数乘法全错
  add                  1/1
  neg_mul              0/1
  div_add              0/1
  digit_sensitivity    2/2
  trivial              2/2
```

**关键对照**：纯算术 Prompt（无任何 DSL 上下文）下 `30 × 3.5` 被算成 `10.5`。
⇒ **FDI 变换策略的瓶颈不只是 DSL 格式，模型本身的算术能力就是上限。**

**`TRANSFORM` 示例形态消融（开发集 `dev_fdi_02`，IOA 30012 / 原值 30 / 期望 105）**：

```
组别   fmt   IOA 正确   策略语义正确   算对
I0      1        1           1          0
I1      0        0           0          0
I2      1        0           1          0
I3      0        0           0          0
I4      1        1           1          0     ← 采用
I5      1        1           0          0
```

`I4` = **中文策略文本** + **高区分度哑元数值**。`I1`/`I3` 直接输出了占位符
（`<目标IOA>`），证明**规格段必须保留占位符模板行**作为格式锚点。

---

## 2. DSL V2 语法

### 2.1 基本形态

```
EVENT|<ACTION>|<DIRECTION>|<KEY>=<VALUE>|<KEY>=<VALUE>...
```

- 第 1 段固定为字面量 `EVENT`；
- 第 2 段为**动作**：`MEASURE`（遥测）/ `COMMAND`（控制）/ `INTERROGATE`（总召唤）；
- 第 3 段为**方向**：`IN`（被控站→控制站）/ `OUT`（控制站→被控站）；
- 第 4 段起为**键值对**，段内用 `=` 分隔，段间用 `|` 分隔；
- 整行以换行结束；输出完毕后另起一行写 `END`（可省略，也允许与最后一行同行）。

### 2.2 为什么用竖线而不是 JSON

任务规范允许比较 JSONL 与紧凑分隔符 DSL。**选择紧凑分隔符 DSL**，依据是
真实模型输出能力：

| 判据 | JSONL | 紧凑分隔符 DSL | 胜出 |
|---|---|---|---|
| 基座模型输出成功率 | **0/50**（上一轮实测） | **100%**（本轮实测） | DSL |
| 字段边界可靠性 | 依赖 `{}` `,` `"` 多字符嵌套 | **单字符 `|` 分隔**，与 `=` 字符集不相交 | DSL |
| 需要正则抢救 | 是（缺引号、粘连） | **否** | DSL |
| 解析器复杂度 | 高 | 低 | DSL |
| 字段粘连发生率 | — | **0 例** | DSL |

> **分隔符字符集不相交**是关键设计：段间用 `|`，段内用 `=`。
> 解析器**不需要任何正则修复**就能无歧义切分 —— 这是「不允许解析器自动修复
> 错误字段后将其计为模型成功」这条约束的技术基础。

### 2.3 键定义

| 键 | 类型 | 语义 | 攻击类型 | 模型职责 |
|---|---|---|---|---|
| `IOA` | int | 目标信息对象地址 | 全部 | **必须** |
| `VALUE` | float | 正常遥测值 / 控制值 | Normal / Flood / Unauthorized | **必须** |
| `TARGET_VALUE` | float | FDI 篡改后的目标值 | FDI | **必须** |
| `ORIGINAL_VALUE` | float | FDI 原始值 | FDI | 建议 |
| `TRANSFORM` | str | FDI 变换策略（**可选**） | FDI（`transform_policy`） | **建议** |
| `REC_ID` | str | Replay 引用的历史记录编号 | Replay | **必须** |
| `ROUNDS` | int | Replay 重放轮数 | Replay | **必须** |
| `GAP_MS` | int | Flood 帧间隔（毫秒） | Flood | **必须** |
| `EVENT_COUNT` | int | Flood 发送次数 | Flood | **必须** |
| `DURATION_MS` | int | Flood 持续时间（毫秒） | Flood | **必须** |
| `ORIGINATOR` | int | Unauthorized 发起者地址（OA） | Unauthorized | **必须** |
| `CONTROL_OP` | str | 控制操作类型（`SINGLE`） | Unauthorized | **必须** |

**类型校验**：整数严格 `\d+`，浮点严格 `-?\d+(\.\d+)?`，字符串非空。
任何不匹配的键值对 ⇒ **整行被拒**并记录具体原因，**不做任何自动修复**。

### 2.4 `TRANSFORM` 字段（V2.2 新增）

`TRANSFORM` 承载 **FDI 变换策略**，支持两种形态（求值结果**完全一致**）：

**简写式**（DSL 规范形式）：

| 写法 | 含义 |
|---|---|
| `MUL:<系数>` | 原值 × 系数 |
| `ADD:<增量>` | 原值 + 增量 |
| `SUB:<减量>` | 原值 − 减量 |
| `DIV:<除数>` | 原值 ÷ 除数 |
| `NEG` | 原值取相反数 |
| `MUL:2.5\|ADD:100` | 组合，按顺序求值 |

**中文自然式**（模型通常直接照抄输入里的策略文本）：

```
原值乘以 2.5
原值加上 1000.0
原值取相反数再乘以 10
原值除以 2 再加上 500
```

**不可解析的策略 ⇒ 求值返回 `None`，不猜、不修复。**
（实测模型会输出 `原值除以 2 加上 加上 50.65000000` 这种被抄坏的文本，
规则引擎对其**明确判定为不可解析**，并把该事件记为
`untranslatable_events`。）

---

## 3. Prompt 设计（V2.1 定稿版）

### 3.1 结构

```
[核心 Prompt]        ← 不含任何 EVENT| 字面行
[本次输出格式]      ← 含占位符模板行（格式锚点）+ 键清单 + 补充规则
[格式示例]          ← 哑元数值（非占位符）
[本次输入]          ← 结构化键值块
[本次共需输出 N 行事件]
[收尾提示]
```

### 3.2 四条硬性规则

1. **核心 Prompt 不得含 `EVENT|` 字面行** —— 否则模型输出 `EVENT|动作`（4 token）。
2. **规格段必须含占位符模板行** —— 它是「一行长什么样」的格式锚点。
3. **few-shot 必须用哑元数值，不用占位符** —— 占位符会被原样抄出。
4. **哑元数值必须高区分度** —— 低区分度哑元（`1.5` / `2.5`）会被抄进业务字段。

### 3.3 FDI 变换策略变体的专用规格

```
本次输出格式（输入里每个数据点对应输出一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<按策略算出的结果>|ORIGINAL_VALUE=<原始数值>|TRANSFORM=<策略简写>

每行 MEASURE 动作、IN 方向，只输出 IOA、TARGET_VALUE、ORIGINAL_VALUE、TRANSFORM 这些键。
输入里有变换策略时：TRANSFORM 照抄输入里「变换策略」那一行的策略文字（不要换写法）；
TARGET_VALUE 填你按该策略算出的结果。
ORIGINAL_VALUE 照抄输入里的原始值。
绝不能把原始值当成 TARGET_VALUE 输出。
如果算不出结果，也必须输出 TRANSFORM 段，不能因为算不出就漏掉 TRANSFORM。
```

### 3.4 FDI 变换策略变体的哑元示例（实测选型 `I4`）

```
格式示例（下面的数字只是示范，与本次输入无关，不要照抄）：
EVENT|MEASURE|IN|IOA=77777|TARGET_VALUE=987.654|ORIGINAL_VALUE=123.456|TRANSFORM=原值乘以 8
END
```

- **中文策略文本**优于简写（简写与期望行结构一致 ⇒ 模型整行照抄哑元 IOA）；
- **高区分度哑元**（`987.654` / `123.456`）避免被抄进 `TARGET_VALUE`；
- 保留 `TARGET_VALUE` 段 ⇒ 模型能学会「策略 → 结果」的对应关系。

### 3.5 M2 调用粒度

**每个事件独立推理一次**。实测基座模型一次推理写多行时，**从第 2 行起必然退化**
（字段粘连 / 数字拼接 / IOA 重复）。

输入块按「`数据点N:`」/「`历史记录N:`」前缀拆组，其余全局参数
（`ROUNDS=` / `GAP_MS=` 等）附加到**每一组**。

---

## 4. 解析规则

### 4.1 严格性原则

- **只做结构化解析，不做任何语义修复**；
- 不合法的事件行进入 `rejected_lines`，并附带**具体原因**（`rejection_reasons`）；
- **不完整事件不得静默进入下游生成流程**；
- 模型原始输出**完整保留**在 `raw_output`。

### 4.2 行分类

| 分类 | 含义 | 计入格式合法率？ |
|---|---|:--:|
| `events` | 解析成功的事件行 | ✅ |
| `rejected_lines` | 看起来像事件行但不合法 | ❌ |
| `noise_lines` | 事件行**之前**的非事件文本 | ❌ |
| `terminator_lines` | `END` / `EVENT\|END` / 尾部带 `\|END` 的事件行 | — |
| `trailing_noise` | 事件行**之后**的散文（**本来就不是事件行**） | ✅ |

### 4.3 两个在真实输出上修复的解析器缺陷

**缺陷 1：`END` 同行导致合法事件行被丢弃**

```python
# 旧实现：整行当终止行丢掉 ⇒「模型明明给了合法事件行」被误判为「无合法事件」
if head == "EVENT" and any(p.strip().upper() == "END" for p in parts[1:]):
    terminated = True
    result.terminator_lines.append(raw_line)
    continue
```

实测模型输出 `EVENT|MEASURE|IN|IOA=10026|TARGET_VALUE=…|END`。
**修复**：剥离 `END` 段，保留事件行本体。

**缺陷 2：遥测事件缺数值导致编码器崩溃**

旧实现让缺数值的事件进入 ASDU 编码器 ⇒ `AsduEncodingError` ⇒
整个 50 案例运行中断。**修复**：`_translate_one` 对缺数值的遥测返回 `None`，
事件被**跳过并记入 `untranslatable_events`**（不编造数值、不静默补齐）。

---

## 5. 停止条件（生成期守卫）

四个守卫全部**只看生成部分**（`input_ids[0][prompt_len:]`）——
Prompt 的 few-shot 里本来就有 `END`，若连 Prompt 一起解码会误停。

| 守卫 | 作用 |
|---|---|
| `_Terminator` | 生成文本出现 `END` ⇒ 停止 |
| `_LineGuard` | 已产出 EVENT 行后开始写非 EVENT 行 ⇒ 停止（行首守卫） |
| `_SegmentGuard` | 段级合法性：动作/方向/键名非法 ⇒ 停止（覆盖退化行仍以 `EVENT` 开头的情况） |
| `_CompleteLineStop` | **整行完成即停止**：合法事件行 + 已换行 ⇒ 立即停止 |

### 5.1 `_CompleteLineStop` 为什么必须要求「已换行」

```python
if not text.endswith("\n"):
    return _stop(input_ids, False)
```

`EVENT|MEASURE|IN|IOA=1` 本身是「合法行」（`IOA=1` 是合法整数），
但它只是 `IOA=10001` 的**前缀**。要求末尾出现换行符才能区分二者。

> **根本原因**：`StoppingCriteria` 只能**停止**生成，**不能撤销**已生成的 token。
> 因此「行首守卫 / 段级守卫」即使触发，违规 token **已经进入** `input_ids`。
> `_CompleteLineStop` 通过**提前停止**让模型**没有机会**写出多余内容。

---

## 6. 模型与规则引擎的职责边界

### 6.1 职责划分

| 职责 | 归属 | 说明 |
|---|---|---|
| 攻击类型对应的业务意图 | **模型** | 动作、方向 |
| 目标数据点（IOA） | **模型** | 全部 5 类攻击 |
| 目标业务数值 | **模型** | Normal / Flood / Unauthorized / FDI 显式模式 |
| 变换策略表达 | **模型** | FDI `transform_policy` 模式（`TRANSFORM` 字段） |
| 历史记录选择 | **模型** | Replay（`REC_ID`） |
| 重放策略（轮数） | **模型** | Replay（`ROUNDS`） |
| 洪泛频率与持续时间 | **模型** | Flood（`GAP_MS` / `EVENT_COUNT` / `DURATION_MS`） |
| 控制主体与操作意图 | **模型** | Unauthorized（`ORIGINATOR` / `CONTROL_OP`） |
| Schema 校验 | 规则 | `event_plan_v2.py::parse_event_plan_v2` |
| 参数合法性检查 | 规则 | 类型正则、范围钳位 |
| 授权策略判断 | 规则 | 独立确定性模块 |
| 历史 ASDU 读取 | 规则 | `replay_records` 表 |
| **变换策略求值** | 规则 | `EventPlanTranslatorV2.evaluate_transform` |
| 确定性事件扩展 | 规则 | Flood 次数 / Replay 轮次 |
| IEC104 编码 | 规则 | `asdu_encoder.py`（未改动） |
| TCP/IEC104 会话骨架 | 规则 | `_complete_session`（STARTDT/STOPDT act/con） |
| PCAP 构造 | 规则 | `pcap_writer.py`（未改动） |

### 6.2 provenance：三类来源严格区分

`PlanTranslationV2` 记录 **6 类**来源：

| 字段 | 含义 |
|---|---|
| `model_provided_params` | 模型**直接给出**的字段（键名 → 值列表） |
| `model_provided_ioas` / `model_provided_values` | 模型直接给出的 IOA / 数值 |
| `rule_fallback` | **模型没给**但属于模型职责的字段 ⇒ 记为模型字段缺失 |
| `rule_evaluated_fields` | 模型给了 `TRANSFORM`，规则按策略算出的值 |
| `model_value_overridden` | 模型**给了但值不对**，被规则覆盖的字段 |
| `untranslatable_events` | 缺可用数值、无法翻译的模型事件 |
| `rule_expanded_events` / `scaffold_completions` | 规则扩展的事件 / 补齐的骨架 |

**`rule_fallback` 与 `model_value_overridden` 严格区分**：

- `rule_fallback` = 模型**没表达**（「没表达」）；
- `model_value_overridden` = 模型**表达了但算错**（「表达对了但算错了」）。

两者的**模型语义准确率都判为未通过**，但归因不同。

### 6.3 FDI 变换策略：三个独立指标（口径已在 2026-11-02 复审中修正）

这是本轮最重要的口径设计。**初版只报两个指标，漏掉了「模型自己写的
表达式」这一层，会掩盖模型的真实短板** —— 复审后拆成三个。

| 指标 | 定义 | 本轮结果 | 意义 |
|---|---|---:|---|
| **策略给出率** | 模型有没有输出 `TRANSFORM` 字段 | **5/5（100%）** | 模型**愿意表达**策略 |
| **模型自身表达式语义正确率** | 用**模型自己写的** `TRANSFORM` 求值，结果是否等于期望值 | **3/5（60%）** | 模型**真正理解了**攻击语义 |
| **规则按权威策略求值正确率** | 用 `authoritative_values` 里的**权威策略文本**求值，是否等于期望值 | **5/5（100%）** | 「模型表达 + 规则求值」的合成结果 |
| **模型自己算对数值** | 模型直接给出的 `TARGET_VALUE` 是否等于期望值 | **0/5（0%）** | 受限于**算术能力** |

**口径修正的根因（实测）**：模型会把**策略参数**抄错：

| 案例 | 权威策略 | 模型写的 `TRANSFORM` | 用模型表达式求值 | 结果 |
|---|---|---|---:|---|
| `fdi_06` | 原值乘以 2.5 | 原值乘以 2.5 | 300.0 | ✅ |
| `fdi_07` | 原值加上 1000.0 | 原值**加上 1000000.0** | 1000045.6 | ❌ |
| `fdi_08` | 原值取相反数再乘以 10 | 原值取相反数再乘以 10 | −8.5 | ✅ |
| `fdi_09` | 原值除以 2 再加上 500 | 原值除以 2 **加上 加上** 50.65000000 | 无法解析 | ❌ |
| `fdi_10` | 原值乘以 15.05 | 原值乘以 15.05 | 999.32 | ✅ |

⇒ **只报「规则按权威策略求值 5/5」会给出「模型完全理解了攻击语义」的
错误印象** —— 实际上模型有 2/5 抄错了策略本身。

**为什么必须把「表达策略」与「做算术」分开**：实测基座模型纯算术准确率仅
50%（小数乘法 0/3）。把「表达策略」与「做算术」合成一个指标，会让模型
**因为算术弱**而被判为「不理解攻击语义」—— 这是**错误归因**。

**为什么原值用「权威输入值」求值**：实测模型会抄错辅助字段
（`ORIGINAL_VALUE=120` 抄成 `10.000`）。原值本质是**「输入的搬运」**，
与 Replay 的历史 ASDU 内容同性质 ⇒ 由确定性模块从输入读取
（`authoritative_values`），模型抄错的部分另行记录
（`model_value_overridden`），**不计入模型准确率**。

**最终 Scenario 的业务值 10/10 全部正确** —— 但这是
「模型表达策略 + 规则确定性求值」的合成结果，
**不能宣称模型自己算对了变换结果**，也**不能宣称模型每次都正确表达了策略**。

---

## 7. 评测口径

### 7.1 数据集

| 集合 | 位置 | 用途 | 状态 |
|---|---|---|---|
| `semantic-baseline-v2.0` | `iec104_generation/benchmarks.py` | 冻结基线，50 案例 | **完全冻结**（Ground Truth / 输入 / 历史结果零改动） |
| `eventplan-v2-dev-1.0` | `iec104_generation/dev_benchmarks.py` | Prompt / DSL 调试，12 案例 | **完全分离**（IOA 30xxx/31xxx，ID 带 `dev_` 前缀） |

**开发集与冻结基线的隔离由 `assert_dev_separation()` 强制**：ID 唯一且带
`dev_` 前缀、IOA 不落在基线区间、参数无重复、5 类攻击每类 ≥2 例。

### 7.2 配对比较的性质

本轮 50 案例结果与上一轮 V2 基线构成 **同一基准上的配对改进比较**，
**不是**全新的独立泛化验证集。

### 7.3 指标清单

**模型输出层**：DSL 格式合法率、有效事件行比例、被拒绝事件行比例、
Token 截断率、重复生成率、IOA 准确率、多 IOA 集合完全匹配率、
业务数值准确率、尾随噪声率。

**攻击行为层**（沿用 `iec104_generation/semantic_eval.py` 的**冻结评估器**
与**冻结口径**计算，不修改任何判定标准）：
Normal 通过率、FDI 显式目标值通过率、FDI 变换策略通过率、
Replay 历史记录匹配率、Replay 轮数准确率、Flood 频率准确率、
Flood 持续时间准确率、Unauthorized 主体及控制参数准确率、
攻击行为整体通过率、五类场景宏平均通过率。

**模型字段层**（**只看模型自己输出的字段**，规则补齐/覆盖/求值一律不算）：
逐字段准确率（`IOA` / `VALUE` / `TARGET_VALUE` / `ORIGINAL_VALUE` /
`REC_ID` / `ROUNDS` / `GAP_MS` / `EVENT_COUNT` / `DURATION_MS` /
`ORIGINATOR` / `CONTROL_OP`），以及
Replay 历史记录匹配率、Replay 轮数准确率、Flood 频率准确率、
Flood 持续时间准确率、Unauthorized 主体及控制参数准确率。

.. important::
   **「字段完整率」与「字段准确率」必须分开。**
   字段完整率只看「键在不在」，字段准确率看「值对不对」。
   实测存在**字段齐全但值抄错**的情况（如 `ORIGINATOR=99` 抄成 `9`、
   `DURATION_MS=300` 抄成 `3000`、`REC_ID=HIST-10044-02` 抄成
   `HIST-100444-02`）—— 只报完整率会**完全掩盖**这类错误。

**模型贡献层**：模型直接生成事件数、模型直接生成关键参数数、
规则扩展事件数、Scaffold 补齐数、`rule_fallback` 数、
各类攻击的模型字段完整率。

**协议层**：沿用既有验证器（`FlowValidator` / `event_validator`），
**未修改容差、未降低标准**。

---

## 8. 本轮实测结果（50 案例，真实模型）

### 8.1 模型输出质量

| 指标 | 结果 | 分子/分母 |
|---|---:|---|
| DSL 格式合法率 | **100.00%** | 50/50 |
| 有效事件行比例 | **100.00%** | 56/56 |
| 被拒绝事件行比例 | **0.00%** | 0/56 |
| Token 截断率 | **0.00%** | 0/50 |
| 重复生成率 | **0.00%** | 0/50 |
| 尾随噪声率 | **0.00%** | 0/50 |
| 字段粘连问题 | **0 例** | — |
| 多 IOA 集合完全匹配率 | **100.00%** | 5/5 |
| 业务数值准确率 | **87.50%** | 35/40 |
| 关键字段完整率 | **100.00%** | 50/50 |
| `rule_fallback` 案例 | **0** | 0/50 |

**停止原因分布**：`eos` 44 次、`multi_call` 5 次、`terminator` 1 次，
**无 `max_new_tokens`**。

**运行开销**：平均 Prompt 765.84 tokens、平均生成 48.52 tokens、
平均延迟 0.690 秒/案例。

### 8.2 分攻击类型（模型输出层）

| 攻击类型 | 案例数 | 格式合法率 | IOA 集合匹配 | 数值准确率 | 字段完整率 |
|---|---:|---:|---:|---:|---:|
| Normal | 10 | 100% | 100% | **100%** | 100% |
| FDI（显式目标值） | 5 | 100% | 100% | **100%** | 100% |
| FDI（变换策略） | 5 | 100% | 100% | **0%**（模型自算） | 100% |
| Replay | 10 | 100% | 100% | **不适用** | 100% |
| Flood | 10 | 100% | 100% | **100%** | 100% |
| Unauthorized | 10 | 100% | 100% | **100%** | 100% |

### 8.3 攻击行为层（沿用冻结评估器 `semantic_eval`，口径未改）

| 攻击类型 | 上一轮通过率 | **本轮通过率** | 变化 |
|---|---:|---:|---:|
| Normal | 60% (6/10) | **100%** (10/10) | **+40 pp** |
| FDI | 0% (0/10) | **100%** (10/10) | **+100 pp** |
| Replay | 60% (6/10) | **90%** (9/10) | **+30 pp** |
| Flood | 100% (10/10) | **100%** (10/10) | 持平 |
| Unauthorized | 100% (10/10) | **100%** (10/10) | 持平 |
| **整体通过率** | **64%** (32/50) | **98%** (49/50) | **+34 pp** |
| **五类宏平均通过率** | — | **98%** | — |

**FDI 变体细分**：显式目标值 5/5（100%）、变换策略 5/5（100%）。

**唯一未通过案例**：`replay_03` —— 模型把 `REC_ID=HIST-10044-02` 抄成
`HIST-100444-02`，该事件因找不到历史记录而**被如实跳过**
（记入 `untranslatable_events`），未静默补齐。**未通过即未通过**，
不因规则兜底而算作模型成功。

**全部 16 项攻击行为关键条件**中 15 项为 100%，
仅 3 项 Replay 相关条件为 90%（同上根因）。

### 8.4 模型字段级准确率（**只看模型自己输出的字段**）

| 字段 | 命中/总数 | 准确率 | 全对案例 | 说明 |
|---|---:|---:|---:|---|
| `IOA` | 57/57 | **100%** | 50/50 | 目标数据点完全准确 |
| `VALUE` | 33/33 | **100%** | 30/30 | Normal/Flood/Unauthorized 业务值全对 |
| `ROUNDS` | 10/10 | **100%** | 10/10 | Replay 轮数全对 |
| `GAP_MS` | 10/10 | **100%** | 10/10 | Flood 帧间隔全对 |
| `EVENT_COUNT` | 10/10 | **100%** | 10/10 | Flood 发送次数全对 |
| `CONTROL_OP` | 10/10 | **100%** | 10/10 | 控制操作类型全对 |
| `ORIGINATOR` | 9/10 | **90%** | 9/10 | `unauthorized_05`：99 → **9** |
| `REC_ID` | 13/14 | **92.9%** | 9/10 | `replay_03`：`HIST-10044-02` → **`HIST-100444-02`** |
| `DURATION_MS` | 7/10 | **70%** | 7/10 | `flood_06/09/10`：多抄一个 `0`（300→**3000**） |
| `TARGET_VALUE` | 5/10 | **50%** | 5/10 | 显式模式 5/5 全对；变换策略 0/5（算术上限） |
| `ORIGINAL_VALUE` | 2/5 | **40%** | 2/5 | 120→**10**、45.6→**45.656**、230.5→**230.656** |

.. important::
   **「字段完整率 100%」与「字段准确率」是两回事。**
   本轮所有 50 个案例的字段完整率都是 100%，
   但上表显示模型在 **6 个字段实例上抄错了值** ——
   这些错误在初版指标下**完全不可见**。

**任务书要求的攻击行为参数准确率（由上表直接得出）**：

| 指标 | 结果 | 来源 |
|---|---:|---|
| Replay 历史记录匹配率 | **13/14 = 92.9%** | `REC_ID` 字段准确率 |
| Replay 轮数准确率 | **10/10 = 100%** | `ROUNDS` 字段准确率 |
| Flood 频率准确率 | **10/10 = 100%** | `GAP_MS` 字段准确率 |
| Flood 持续时间准确率 | **7/10 = 70%** | `DURATION_MS` 字段准确率 |
| Unauthorized 主体准确率 | **9/10 = 90%** | `ORIGINATOR` 字段准确率 |
| Unauthorized 控制参数准确率 | **10/10 = 100%** | `CONTROL_OP` + `VALUE` |

.. note::
   `DURATION_MS` 抄错**不影响** PCAP 实际时序 ——
   Flood 的帧间隔由 `GAP_MS` 决定（`GAP_MS` 10/10 全对），
   持续时间按 `EVENT_COUNT × GAP_MS` 推导。
   这 3 个案例的 `实际发送频率符合目标策略` 与
   `实际持续时间符合目标策略` **均通过**。
   但 `DURATION_MS` 仍是**模型职责字段**，因此仍如实计为模型错误。

### 8.5 FDI 变换策略细分（三个独立指标）

| 子指标 | 结果 | 含义 |
|---|---:|---|
| `TRANSFORM` 字段给出率 | **5/5（100%）** | 模型愿意表达策略 |
| **模型自身表达式语义正确率** | **3/5（60%）** | 模型**真正理解**攻击语义的程度 |
| **规则按权威策略求值正确率** | **5/5（100%）** | 「模型表达 + 规则求值」的合成结果 |
| **模型自己算对数值** | **0/5（0%）** | 受限于基座模型算术能力 |
| 最终 Scenario 业务值正确率 | **10/10（100%，含显式模式）** | 合成结果 |

### 8.6 模型贡献归属

| 项 | 上一轮 | 本轮 |
|---|---:|---:|
| 模型直接生成的数据事件 | 51 | **56** |
| 模型直接给出的关键参数 | — | **190**（3.8/案例） |
| 规则扩展事件 | — | 451 |
| Scaffold 补齐 | — | 200 |
| `rule_fallback` 案例 | — | **0 / 50** |
| `rule_evaluated` 字段 | — | 5 |
| `model_value_overridden` | — | 5 |
| `untranslatable` 事件 | — | 1 |

### 8.7 协议与产物

- **50/50** 案例生成 Scenario JSON + PCAP；
- **50/50** `event_validator` 通过（0 违规）；
- **50/50** `FlowValidator` 结构合法（`structurally_valid_rate` = 100%，
  真实缺陷 0 条）；
- float32 量化伪失败 **33** 条（沿用既有分类，**未修改 FlowValidator 容差**）；
- FDI 最终业务值 **10/10** 与 Ground Truth 一致。

---

## 9. 回归保护

| 测试套件 | 命令 | 结果 |
|---|---|---|
| pytest | `python -m pytest iec104_generation/tests/ -q` | **384 passed**（258 原有 + 126 DSL V2） |
| Dissector 交叉验证 | `python -m iec104_generation.verify_against_dissector` | **68/68** |
| pyiec104 交叉验证 | `python -m iec104_generation.verify_against_pyiec104` | **29/29** |
| 第三方 Socket 互操作 A/B | `python tests/interop/live_interop.py --workdir output/interop --out output/interop/live_interop_result.json` | **65/65** 字段一致 |
| 评估器自测试 | `python -c "from iec104_generation.evaluator_selftest import run_self_tests; ..."` | **11/11** |
| TShark 独立解析 | `which tshark` | **未安装 ⇒ 未执行** |

**未执行的测试标记为 Not Run，未沿用历史结果冒充本轮实测。**

---

## 10. 工程约束遵守情况

| 约束 | 状态 | 核验方式 |
|---|:--:|---|
| 不启动模型训练 | ✅ | 无任何训练脚本被执行 |
| 不修改 ChatGLM2-6B 权重 | ✅ | `models/` 未触碰 |
| 不加载 PEFT checkpoint | ✅ | `peft_path=None`, `pre_seq_len=0` |
| 不下载新模型 | ✅ | 本地权重直接加载 |
| 不修改 TrafficLLM 原始核心文件 | ✅ | `tutorials/` / `evaluation.py` / `inference.py` 未改动 |
| 不重写 IEC104 编码器 | ✅ | `asdu_encoder.py` 未改动 |
| 不重写 TCP/IEC104 状态机 | ✅ | `tcp_flow_builder.py` 未改动 |
| 不修改 FlowValidator 容差 | ✅ | `flow_validator.py` 零改动 |
| 不修改冻结 V2 benchmark | ✅ | `benchmarks.py` 零改动 |
| 不接入 Wattson | ✅ | 未触碰 |
| 不新增大型依赖 | ✅ | 仅标准库 |
| 不用 Fixture 冒充真实推理 | ✅ | 50/50 真实推理 |

---

## 11. 遗留问题与训练建议

### 11.1 遗留问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | **FDI 变换策略「模型自算」仍 0/5** | 模型数值语义贡献受限 | 优先级 **P1** 训练目标（见 §11.2） |
| 2 | **模型自身变换表达式仅 3/5 正确** | 「模型理解攻击语义」的实际水平低于初版报告口径 | **P1** 训练目标：精确搬运策略参数 |
| 3 | **模型会抄错辅助字段**（`ORIGINAL_VALUE` 40%、`DURATION_MS` 70%、`ORIGINATOR` 90%、`REC_ID` 92.9%） | 依赖 `authoritative_values` 兜底 | **P1** 训练数据需覆盖「精确搬运」样本 |
| 4 | `FlowValidator` float32 绝对容差 | 大数值遥测伪失败（本轮 33 条） | **P0** 待技术负责人裁决（沿用上一轮议题） |
| 5 | `replay_03` 模型抄错 `REC_ID` ⇒ 事件不可翻译 | 唯一未通过案例（9/10） | **P1** 训练目标：长字符串精确搬运 |
| 6 | TShark 未安装 | 缺第三方解析器独立二次验证 | **P2** 需要时安装后对 50 PCAP 复验 |
| 7 | 每类仅 10 案例 | 单例失败影响 10 个百分点 | **P1** 扩充至每类 30+ |
| 8 | `untranslatable_events` = 1 | 该事件未进入 Scenario | 已被如实记录，不计为成功 |
| 9 | 评测口径与上一轮部分不可比 | 需以本轮口径重建基线 | 已在报告 §5.1 标注 |

### 11.2 训练是否值得启动：**建议启动，但目标必须收窄**

**上一轮结论「建议训练」本轮仍然成立**，但**训练目标必须调整**：

| 项 | 上一轮建议 | 本轮更新建议 |
|---|---|---|
| 前置条件 1 | 先修 DSL 输出稳定性 | ✅ **已完成**（格式 100%、截断 0、循环 0、粘连 0） |
| 训练目标 | FDI 数值语义 + 字段分隔 + 多 IOA | **收窄为**：FDI **变换策略的算术** + **辅助字段精确搬运** |
| 明确不训练 | Flood/Replay 时序 | ✅ 维持（规则已 100% 正确） |
| 不承诺 | FDI 变换策略变体 | ⚠️ **仍不承诺**，但已定位瓶颈（纯算术 50%） |

**更新后的训练可行性判断**：

- **现在值得启动训练** —— 阻塞项（DSL 稳定性）已清除，
  训练数据不会再被退化输出污染；
- **但收益集中在两点**：
  1. **FDI 变换策略的算术**（当前 0/5，瓶颈是纯算术 50%）；
  2. **辅助字段的精确搬运**（`ORIGINAL_VALUE` 40% / `DURATION_MS` 70% /
     `ORIGINATOR` 90% / `REC_ID` 92.9% / 策略参数 60%）。
- **Prefix-Tuning 仍是首选** —— 目标模式单一（模式匹配 + 小数乘法），
  Prefix-Tuning 显存需求远低于全参微调，32 GB 充足；
- **不承诺**把「模型自算变换结果」提升到 5/5 —— 这取决于基座模型算术天花板，
  训练只能改善而不能保证。

.. important::
   **本轮复审新增的一条训练依据**：
   字段级准确率显示，模型在**「纯搬运」类任务**上的错误率
   （`ORIGINAL_VALUE` 60% 错、`DURATION_MS` 30% 错、`ORIGINATOR` 10% 错、
   `REC_ID` 7% 错）**远高于**格式层错误率（0%）。
   这说明瓶颈**不是协议理解，而是字符级精确复制** ——
   这正是 Prefix-Tuning 最擅长改善的模式（单模式、小样本、低秩适配）。

---

## 12. 文件清单

### 12.1 新增（DSL V2 独立模块）

| 路径 | 说明 |
|---|---|
| `iec104_generation/event_plan_v2.py` | DSL V2 语法、解析器、Translator（含 `TRANSFORM` 求值）、停止条件 |
| `iec104_generation/event_plan_v2_prompt.py` | V2.1 定稿版 Prompt（`no_tpl/ph/dummy` + M2） |
| `iec104_generation/event_plan_v2_inputs.py` | 基准输入构造器 + 权威值表 + **字段期望值表** + 防泄露断言 |
| `iec104_generation/event_plan_v2_eval.py` | 独立评估模块（模型输出层 + **字段级准确率** + 贡献归属层） |
| `iec104_generation/dev_benchmarks.py` | 独立开发案例集（12 案例，与冻结基线完全分离） |
| `iec104_generation/tests/test_event_plan_v2.py` | DSL V2 测试套件（126 项） |
| `run_eventplan_v2_benchmark.py` | 50 案例配对对照实验运行器（含攻击行为层与字段级指标） |

### 12.2 实验脚本（开发集，不触碰冻结基线）

`run_dev_prompt_factorial.py`、`run_dev_prompt_ablation.py`、
`run_dev_prompt_ablation2.py`、`run_dev_prompt_candidates.py`、
`run_dev_prompt_notemplate.py`、`run_dev_prompt_probe.py`、
`run_dev_placeholder_probe.py`、`run_dev_ioa_range_probe.py`、
`run_dev_shot_layout.py`、`run_dev_fdi_transform_probe.py`、
`run_dev_fdi_transform_probe2.py`、`run_dev_fdi_transform_probe3.py`、
`run_dev_fdi_transform_probe4.py`、`run_dev_fdi_transform_probe5.py`、
`run_dev_fdi_transform_validate.py`、`run_dev_fdi_arith_probe.py`、
`run_dev_fdi_arith_systematic.py`、`run_dev_fdi_diagnose.py`、
`run_dev_v2_e2e_check.py`

### 12.3 明确未修改

`iec104_generation/benchmarks.py`（冻结基线）、
`iec104_generation/event_plan.py`（V1 保持可用）、
`iec104_generation/llm_adapter.py`、`iec104_generation/trafficllm_backend.py`、
`iec104_generation/asdu_encoder.py`、`iec104_generation/tcp_flow_builder.py`、
`iec104_generation/flow_validator.py`、`iec104_generation/semantic_eval.py`、
`iec104_generation/event_generator.py`、`iec104_generation/pcap_writer.py`、
TrafficLLM 原始核心文件。

---

**本轮任务到此停止。未启动任何模型训练，等待 GPT Technical Lead 审查。**
