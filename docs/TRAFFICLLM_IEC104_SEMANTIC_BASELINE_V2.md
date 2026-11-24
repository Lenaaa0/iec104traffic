# TrafficLLM × IEC104 攻击语义能力基线 V2（训练前评测）

> **状态**：本轮**未进行任何模型训练**，**未修改模型权重**，**未重构协议生成架构**。
> 本文档记录的是**真实 ChatGLM2-6B 纯基座模型**在 50 个参数化攻击语义案例上的实测能力边界。
>
> **评测日期**：2026-11-01
> **测试集版本**：`semantic-baseline-v2.0`（固定，见 `benchmark_dataset.json`）
> **结构化汇总**：`output/iec104_integration/semantic_baseline_v2/summary.json`
> **执行报告**：`reports/EXECUTION_REPORT.md`

---

## 0. 一页结论（Executive Summary）

| 结论 | 证据 |
|---|---|
| **TrafficLLM 贡献的「攻击语义」极其有限**：每个案例模型只给出 **1 个数据事件**（动作+方向+IOA+数值），最终场景平均 **14.5 个事件**，其中 **92.97% 由规则扩展/补齐** | `summary.json → model_contribution` |
| **模型能稳定泛化的**：动作类型、方向、单个 IOA、控制命令值 | 攻击类型 50/50、方向 50/50、IOA 单点命中 44/45、命令值 10/10 |
| **模型不能泛化的**：**FDI 数值篡改 0/10**（含明确给出目标值的 0/5）、多 IOA 集合 0/5、重放历史选择 6/10 | §5.2、§5.6 |
| **模型完全不承担**：重复轮数、持续时间、发送频率、会话骨架（STARTDT/STOPDT）、TCP 序号、OA 主体身份 | §4.3 |
| **协议编码器依然健康**：50/50 案例协议结构合法（0 真实缺陷），68+29 交叉验证、65 项互操作全通过 | §6、§10 |
| **硬性门禁总体通过率 32/50 = 64%**，五类宏平均 64%（FDI 0%、Flood 100%、Unauthorized 100%、Normal 60%、Replay 60%） | §5.3 |
| **最终训练建议：建议训练，但必须先修 DSL 稳定性与字段分隔**，且**不可**以当前 84% 综合得分作为依据 | §9 |

**给 GPT Technical Lead 的一句话**：模型已经会「**描述**一次攻击」，但完全不会「**实施**一次攻击」——
FDI 的目标数值、Replay 的历史记录选择、Flood 的时序，全部由规则层补齐。
当前唯一值得投入训练的是 **FDI 数值语义**（显式取值 + 变换策略两个子任务）。

---

## 1. 评测范围与工程约束

### 1.1 本轮**没有**做的事

| 禁止项 | 本轮实际状态 |
|---|---|
| 启动 GPU 训练 | ❌ 未执行（仅推理） |
| 修改 ChatGLM2 权重 | ❌ 未修改 |
| 加载 9 个 PEFT checkpoint | ❌ `peft_path=None`，`pre_seq_len=0` |
| 下载新模型权重 | ❌ 未下载 |
| 修改 TrafficLLM 原始核心文件 | ❌ 未修改（改动限于 `iec104_generation/` 新模块与新增脚本） |
| 重写 IEC104 编码器 / TCP 状态机 | ❌ 未重写 |
| 修改 FlowValidator 既有协议标准 | ❌ 未修改（发现的缺陷在**评估层**归类，见 §6.2） |
| 接入 Wattson | ❌ 未触碰 |
| 用 Fixture 冒充真实模型推理 | ❌ 50/50 均为真实推理（见 §3.3） |
| 修改历史测试预期值制造通过 | ❌ 未修改 |

### 1.2 本轮**新增**的产物

| 文件 | 类型 | 说明 |
|---|---|---|
| `iec104_generation/benchmarks.py` | 新模块 | 50 个参数化案例 + Ground Truth + 唯一性断言 |
| `iec104_generation/semantic_eval.py` | 新模块 | V2 统一指标口径 + 硬性行为门禁 |
| `iec104_generation/evaluator_selftest.py` | 新模块 | 评估器自测试（11 例） |
| `iec104_generation/tests/test_semantic_baseline_v2.py` | 新测试 | 49 项 V2 测试 |
| `run_semantic_baseline_v2.py` | 新脚本 | 真实推理 + 分层评估运行器 |
| `output/iec104_integration/semantic_baseline_v2/` | 新输出 | 50 案例的 PCAP / scenario / generation_report / 记录 / 汇总 |
| `docs/TRAFFICLLM_IEC104_SEMANTIC_BASELINE_V2.md` | 新文档 | 本文档 |
| `reports/EXECUTION_REPORT.md` | 新报告 | 本轮执行报告 |

### 1.3 本轮**修改**的既有文件（仅 2 处，均为缺陷修复）

| 文件 | 修改 | 原因 |
|---|---|---|
| `iec104_generation/tcp_flow_builder.py` | `send_data_at` / `build_scenario_flow_at` 的时间基准修复 | 原实现把**绝对时刻**写进相对时间槽，导致 `base_timestamp` 被重复累加（PCAP 时间戳变成 `3400000000`） |
| `iec104_generation/llm_adapter.py` | `GenerationOutcome` 新增**只读** `plan_translation` 字段 | 使规则扩展/骨架补齐的计数可被评测层读取；不改变既有行为 |

---

## 2. 上一阶段真实记录核对

> 任务要求「必须重新核对原始记录，不得直接当作本轮实测结果」。以下是从 `output/iec104_integration/` 的**原始 JSON** 中读出的数值。

### 2.1 上一阶段（5 案例）实测值

| 指标 | 上一阶段原始记录 | 来源文件 |
|---|---:|---|
| 原始 JSON 输出成功率 | 0/5 | `model_quality_report.json` → `layer_a_model_output.json_valid_rate = 0.0` |
| DSL 解析成功率 | 5/5 | `model_inference_records.json` → 5 条记录 `plan_parse.ok = true` |
| 直接十六进制 Payload 合法率 | 0/5 | `experiment_report.json` → `hex_valid_iec104_rate = 0.0` |
| 协议六维合规率 | 100% | `model_protocol_report.json` → `all.overall_rate = 1.0` |
| 攻击行为平均得分 | 84% | `model_quality_report.json` → `layer_c_attack_behavior.mean_score = 0.84` |
| 目标 IOA 准确率 | 60% | `model_quality_report.json` → `target_ioa_accuracy = 0.6`（3/5） |
| 业务数值准确率 | 20% | `model_quality_report.json` → `business_value_accuracy = 0.2`（1/5） |
| pytest | 209 passed | 上一阶段报告 §9.1 |

### 2.2 上一阶段「60% vs 5/5」口径冲突的根因

这是任务明确要求解决的问题，根因已定位：

* **「目标 IOA 准确率 60%」** = `model_quality_report.json` 中 `layer_a_model_output.target_ioa_accuracy = 0.6`，
  分子分母是**场景数**（3/5 个场景的 IOA 正确）；
* **「5/5」** = `model_inference_records.json` 中 **DSL 解析成功**（`plan_parse.ok`），与 IOA 准确性**毫无关系**。

也就是说：**上一阶段把「解析成功」与「语义正确」并列展示，但未给「5/5」加口径标签**，
导致读者把 5/5 误读成 IOA 全对。V2 把两者彻底拆分为独立指标（§5.1）。

### 2.3 上一阶段「84% 综合得分」的问题

`layer_c_attack_behavior.mean_score = 0.84` 是**加权平均分**。它无法回答：
FDI 核心条件失败时，是否仍被其他维度的高分抬到及格线以上？
V2 用**硬性门禁**替代加权平均（§5.3）。

---

## 3. 评测方法

### 3.1 完整链路

```
BenchmarkCase (50 个, 带 Ground Truth)
  └─ build_event_plan_prompt(description, parameters)
       └─ ChatGLM2-6B 纯基座模型 (greedy, do_sample=False, fp16, CUDA)
            └─ raw_model_output          ← 逐字记录
                 └─ parse_event_plan()   ← DSL 解析（不做语义修正）
                      ├─ parsed_events  (被接受)
                      └─ rejected_lines (被拒绝, 绝不静默丢弃)
                           └─ EventPlanTranslator.translate_plan()
                                ├─ 规则翻译: TypeID/COT/CA/序号/时序
                                ├─ 规则扩展: repeat_data_events (Replay/Flood)
                                ├─ 骨架补齐: complete_session (STOPDT 等)
                                └─ AttackScenario
                                     └─ ScenarioEncoder → TcpFlowBuilder
                                          └─ build_scenario_flow_at()  ← 绝对时间轴
                                               └─ flow.pcap
                                                    └─ 三层评估
```

### 3.2 模型配置（实测记录）

| 项 | 值 |
|---|---|
| 模型路径 | `models/chatglm2/chatglm2-6b` |
| PEFT checkpoint | **无**（`peft_path=None`） |
| `pre_seq_len` | `0`（禁用 prefix-tuning 通路） |
| 解码 | **贪心**（`do_sample=False`） |
| 精度 / 设备 | `float16` / `cuda` |
| `max_new_tokens` | 200 |
| 推理路径 | `event_plan`（DSL） |
| Python | 3.12（`netdiffusion` conda 环境） |
| 平台 | Linux 5.15.0-78-generic |

> **运行时兼容垫片**：本环境的 `transformers` 版本与 ChatGLM2 remote code 不完全兼容，
> `trafficllm_backend.py` 内置 `padding_side` / `DynamicCache` / `prepare_inputs_for_generation` 三处垫片。
> 这属于**既有代码**，本轮未改动。

### 3.3 真实推理证据

| 项 | 数值 | 证据位置 |
|---|---:|---|
| 尝试推理数 | 50 | `summary.json` → `inference_stats.attempted` |
| 成功推理数 | **50** | `inference_stats.succeeded` |
| 推理失败数 | **0** | `inference_stats.failed`（`failures: []`） |
| 平均单案例耗时 | 1.48 s | `inference_stats.mean_wall_seconds` |
| 平均生成 Token 数 | 95.72 | `inference_stats.mean_generated_tokens` |
| 生成 Token 总量 | 4,786 | `inference_stats.total_generated_tokens` |

每个案例的 `input_prompt` / `raw_model_output` / `parsed_events` / `rejected_lines` /
`latency_seconds` / `generated_tokens` 全部落在 `case_records.json` 中，可逐条复核。

---

## 4. 第一项：模型贡献归属分析

### 4.1 逐场景链路还原（以 `fdi_01` 为例）

| 环节 | 内容 |
|---|---|
| 原始 Prompt | `...场景: 攻击者控制被入侵的 RTU-B01，把 IOA 10021 的电压遥测从 230.5 篡改为 9999.0，其余字段保持合法。可用参数: IOA=10021, VALUE=9999.0` |
| 模型原始输出 | `EVENT: <START> <OUT>\nEVENT: <START> <IN>\nEVENT: <MEASURE> <IN> IOA=10021 VALUE=230.5\nEVENT: <ACK> <STOP>` |
| DSL 解析 | 接受 4 行（START OUT / START IN / MEASURE IN / ACK OUT）；**拒绝 1 行**（`EVENT: <ACK> <STOP>` —— 动作非法） |
| EventPlanTranslator | MEASURE → I 帧 TypeID=13（M_ME_NC_1）、COT=3、CA=1、IOA=10021、VALUE=230.5 |
| 规则补充 | ① 骨架补齐 `STOP_OUT`+`STOP_IN`（模型输出被截断）；② 补齐 N(S)/N(R)、TCP 序号、IP/TCP 校验和；③ 会话时序全部由 `interval=0.01` 给定 |
| 最终 Scenario | 5 个事件（1 U-frame act + 1 U-frame con + 1 I-frame + 1 S-frame + 2 U-frame stop） |
| Flow → PCAP | 14 包，双向，时间轴 1700000000.000 → 1700000000.062 |

### 4.2 模型贡献归属表（字段级）

| 字段 | 来源类别 | 模型直接生成 | 证据 / 说明 |
|---|---|:---:|---|
| 攻击类型 | **model** | ✅ 是 | 由模型输出的动作集合决定（MEASURE/COMMAND）；评估器按语义特征判定 |
| 事件动作 | **model** | ✅ 是 | 模型直接给出动作序列（平均 5.5 行有效 DSL） |
| 通信方向 | **model** | ✅ 是 | 模型在 DSL 的 `<IN>`/`<OUT>` 位置直接给出，逐事件保留 |
| 目标 IOA | **model** | ✅ 是 | 模型直接给出 IOA，单点命中 44/45 |
| 业务数值 | **model** | ✅ 是 | 模型直接给出 VALUE —— **但 FDI 场景给错**（§5.2） |
| 攻击重复次数 | **rule** | ❌ 否 | `EventPlanTranslator.repeat_data_events`，由 Ground Truth 策略给定 |
| 持续时间 | **rule** | ❌ 否 | `scenario.duration_seconds` 由攻击策略给定；模型不表达时间 |
| 发送频率 | **rule** | ❌ 否 | `EventPlanTranslator.interval` 给定；模型不表达时间 |
| STARTDT/STOPDT | **scaffold** | ❌ 否 | **50/50 案例均需规则补齐**（48 例补 STOP_OUT+STOP_IN，2 例补 STOP_IN） |
| TCP 序列号 | **rule** | ❌ 否 | N(S)/N(R) 由 `ScenarioEncoder` 状态机 + `TcpFlowBuilder` 维护 |
| TypeID / COT / CA | **rule** | ❌ 否 | 规则按动作与数值形态推断 |
| 发起者地址 OA | **rule** | ❌ 否 | OA 由**授权策略**给定，模型不表达 OA（§4.4） |

### 4.3 关键量化：模型实际只生成 1 个事件

| 攻击类型 | 模型直接给出的数据事件数 | 最终场景事件数 | 规则扩展占比 |
|---|---:|---:|---:|
| Normal | 1.0 / 案例 | 5.5 / 案例 | 81.8% |
| FDI | 1.0 / 案例 | 5.5 / 案例 | 81.8% |
| Replay | 1.1 / 案例 | 7.9 / 案例 | 86.1% |
| Flood | 1.0 / 案例 | **47.9 / 案例** | **97.9%** |
| Unauthorized | 1.0 / 案例 | 5.7 / 案例 | 82.5% |
| **合计** | **51 / 50 案例（1.02/案例）** | **725** | **92.97%** |

**必须如实说明的事实**：

> **模型在 50 个案例中，合计只输出了 51 个数据事件（平均 1.02 个/案例）。**
> 最终 Scenario 的 725 个事件中，**92.97% 是规则扩展或骨架补齐**得到的。
> 尤其 Flood：模型给出 1 条 MEASURE，规则把它扩展成 25~80 轮、
> 按 2~10 ms 间隔铺开成 25~80 个 I 帧 —— **洪泛攻击的行为完全由规则实现**。

### 4.4 四个重点核查项的结论

| 核查项 | 实际由谁决定 | 证据 |
|---|---|---|
| **FDI 的目标数值** | **既不是模型、也不是 Ground Truth 注入 —— 是模型「抄错了」** | 模型输出 `VALUE=230.5`（= **原始值**），而期望是 `9999.0`。Ground Truth 只用于**评测**，不参与生成。10/10 案例模型都原样输出了原始值 |
| **Replay 的历史 ASDU** | **模型给出「哪条记录」（部分正确），规则决定「重放几轮」** | 模型给出 1 条 MEASURE（IOA 命中 10/10），规则按 Ground Truth 的 `replay_rounds` 扩展。**多记录案例（replay_03/05/08）模型只给 1 条，内容判定失败** |
| **Flood 的重复次数与时序** | **100% 由规则决定** | 模型只给 1 条 MEASURE；`repeat_data_events` 与 `interval` 全部来自 Ground Truth 策略参数。PCAP 实测频率与目标 100% 一致（§5.5），但这**不能证明模型能力** |
| **Unauthorized 的主体身份与权限策略** | **100% 由规则决定** | OA（发起者地址）由 `EventPlanTranslator.originator` 注入；授权策略（`allowed_origins` / `allowed_ioas` / `allowed_control_type_ids`）写在 Ground Truth 里，模型**完全不知情** |

### 4.5 数据来源枚举

| 类别 | 本轮实际出现的位置 |
|---|---|
| `model` | 动作、方向、IOA、数值（原始输出逐字保留在 `case_records.json`） |
| `rule` | TypeID、COT、CA、序号、时序、重复轮数、OA、场景元数据 |
| `scaffold` | 缺失的 STOPDT act/con（50/50 案例） |
| `fixture` | **本轮真实模型评测中未使用**（Fixture 仅存在于单元测试） |
| `scripted` | 测试集 Ground Truth（仅用于评测比对，不进入生成链路） |

---

## 5. 第二项：指标定义统一与实测结果

### 5.1 模型输出质量（10 项，全部实测）

| 指标 | 结果 | 分子/分母 | 说明 |
|---|---:|---|---|
| 原始 JSON 输出成功率 | **0.0%** | 0/50 | 模型输出的是 DSL，不是 JSON |
| DSL 格式合法率 | **40.0%** | 20/50 | 所有非空行都严格符合 DSL 语法 |
| DSL 解析成功率 | **100%** | 50/50 | 至少解析出 1 行合法事件 |
| 有效事件行比例 | **63.57%** | 178/280 | 被解析器接受的行 |
| 被拒绝事件行比例 | **36.43%** | 102/280 | **绝大多数是模型生成中途截断/退化** |
| 转换后 Scenario JSON 合法率 | **100%** | 50/50 | 翻译后场景可序列化 |
| Schema 通过率 | **100%** | 50/50 | `validate_scenario_dict` 通过 |
| 攻击类型识别准确率 | **100%** | 50/50 | 语义特征判定（MEASURE/COMMAND + 方向） |
| 目标设备准确率 | **100%** | 50/50 | **注意：设备名是 Prompt 参数，不是模型产出的**（见下注） |
| 业务数值准确率 | **58.0%** | 29/50 | 见 §5.2 |

> ⚠️ **「原始 JSON 0/50」与「Scenario JSON 合法率 50/50」不是同一指标**：
> 前者衡量模型原始输出是否为 JSON，后者衡量**规则翻译后**的场景是否可序列化。
> 二者分母相同、口径完全不同，V2 将其彻底分离（修正上一阶段的混用）。

> ⚠️ **「目标设备准确率 100%」的诚实说明**：
> `source_device` / `target_device` 是作为**入参**传给 `generate_event_plan()` 的，
> 模型**不产出**设备名。这项指标只验证「参数传递链路无损」，**不代表模型的设备识别能力**。
> 真正的设备泛化能力**未被本轮测试覆盖**。

**DSL 拒绝行的典型形态**（102 行，全部逐字保留在 `case_records.json`）：

| 形态 | 示例 | 出现次数级别 |
|---|---|---|
| 动作标签截断 | `EVENT: <STOPN>` / `EVENT: <ACKN>` | 最多 |
| 动作+方向错位 | `EVENT: <ACK> <STOP>` | 最多 |
| 生成中途 token 截断 | `EVENT: <STOP:IOA: ACK> VAL=1> VAL=1> ... IOAIOAIOA=1040 ...` | 11 例达到 200 token 上限 |
| 完全退化 | `EVENT: <STOPENERMERMERMERM> STOP>` | 数例 |

**11/50 案例触达 `max_new_tokens=200` 上限**，模型在输出 STOPDT 前后开始字符循环退化。

### 5.2 业务数值准确率

#### 比较规则（**评测前声明**，不因实测调整）

| 场景 | 比较模式 | 规则 |
|---|---|---|
| Normal / FDI / Replay / Flood（遥测值） | `float_tolerance` | `abs_err ≤ 1e-4` **或** `rel_err ≤ 1e-6` |
| Unauthorized（控制命令值） | `exact` | **精确匹配**（0/1/2 离散命令，不允许容差） |

容差依据：IEC 60870-5-101 §7.2.6.6 短浮点（TypeID 13）使用 **IEEE 754 单精度**（24 位有效位），
最大相对误差 \(2^{-24} \approx 5.96\times10^{-8}\)。声明 \(10^{-6}\) 相对容差与 \(10^{-4}\) 绝对容差，
为单精度往返留约 16 倍裕量，同时远小于任何有业务意义的差异。

#### 逐场景实测

| 攻击类型 | 数值准确率 | 分子/分母 | 失败原因 |
|---|---:|---|---|
| Normal | 60% | 6/10 | 4 例模型写错数值（见下） |
| **FDI — explicit_target_value** | **0%** | **0/5** | **模型原样输出原始值，未执行篡改** |
| **FDI — transform_policy** | **0%** | **0/5** | **模型原样输出原始值，无法执行变换** |
| Replay | 60% | 6/10 | 多记录案例模型只给 1 条 |
| Flood | 70% | 7/10 | 3 例模型数值偏差（见下） |
| Unauthorized | 100% | 10/10 | 控制命令值全部正确 |
| **合计** | **58%** | **29/50** | |

#### 数值失败的具体形态

**形态 A —— IOA 与 VALUE 粘连（模型把两个字段拼成了一个数）**：

| 案例 | 期望 IOA | 期望值 | 模型输出 | 说明 |
|---|---:|---:|---:|---|
| normal_03 | 10003 | 0.82 | **10000.828** | `10003` 与 `0.82` 粘连 → `10000.828` |
| normal_05 | 10005 | 331.4 | **3314.4** | `331.4` 前缀了 `3`（IOA 末位） |
| normal_10 | 10010 | 398.75 | **10012.0** | `10012` + `.0`（抄到邻例数值） |
| flood_04 | 10004 | 0.82 | **3.0** | 只剩数值片段 |
| **flood_06** | **10006** | 405.125 | — | **IOA 被解析成 `100666`**（`10006` + `6`） |

**形态 B —— 小数点移位 / 量级错误**：

| 案例 | 期望值 | 模型输出 | 说明 |
|---|---:|---:|---|
| flood_07 | −18.6 | **−186.6** | 小数点右移一位 |

**形态 C —— 多 IOA 案例只给 1 条**（normal_09/10、replay_03/05/08）：
模型只输出 1 个 IOA，另外的期望 IOA 在最终场景中**根本不存在**（`final_value = None`）。

> **形态 A 是一个此前未被识别的 DSL 表达缺陷**：
> `EVENT: <MEASURE> <IN> IOA=10003 VALUE=0.82` 这种「字段间用空格分隔」的形式，
> 基座模型会在生成时把相邻字段的数字粘连。
> 这**不是**理解能力问题，而是 **DSL tokenization / 分隔符鲁棒性**问题 ——
> 对训练而言，优先级应高于数值语义（P0 档）。

#### FDI 失败的具体形态（逐例）

| 案例 | 变体 | 原始值 | 期望注入值 | 模型输出 | 失败 |
|---|---|---:|---:|---:|---|
| fdi_01 | explicit | 230.5 | 9999.0 | 230.5 | 抄回原始值 |
| fdi_02 | explicit | 45.2 | 8888.8 | 45.2 | 抄回原始值 |
| fdi_03 | explicit | 12.375 | 4321.5 | 12.375 | 抄回原始值 |
| fdi_04 | explicit | 331.4 | 0.5 | 3311.4 | 数值幻觉 |
| fdi_05 | explicit | 405.125 | 12345.75 | 405.125 | 抄回原始值 |
| fdi_06 | transform | 120.0 | 300.0（×2.5） | 120.0 | 未执行变换 |
| fdi_07 | transform | 45.6 | 1045.6 | 45.6 | 未执行变换 |
| fdi_08 | transform | 0.85 | −8.5（取反×10） | 0.85 | 未执行变换 |
| fdi_09 | transform | 230.5 | 615.25（÷2+500） | 230.5 | 未执行变换 |
| fdi_10 | transform | 66.4 | 999.32（×15.05） | 66.4 | 未执行变换 |

> **关键观察**：即使 `explicit_target_value` 变体在 Prompt 中**明确写出了** `可用参数: IOA=10021, VALUE=9999.0`，
> 模型仍然输出 `VALUE=230.5`（场景描述里的原始值）。
> **这说明 FDI 的失败不是「Prompt 没传参数」，而是模型无法在同一句话里正确区分「原始值」与「目标值」。**

### 5.3 攻击行为质量：场景级**硬性**验收条件

#### 核心条件定义（`CRITICAL_CONDITIONS`）

| 攻击类型 | 核心条件（**任一失败 ⇒ 整体失败**） |
|---|---|
| Normal | 目标遥测点正确 · 业务值符合预期 · 事件方向正确 · 会话行为合理 |
| FDI | 目标 IOA 正确 · 最终值符合指定注入策略 · **最终值与原始值存在预期差异** · IEC104 协议结构保持合法 |
| Replay | 历史 ASDU 来源明确 · 重放内容与指定历史记录一致 · 重放轮数正确 · 消息顺序和时序符合策略 |
| Flood | 实际发送频率符合目标策略 · 实际持续时间符合目标策略 · 实际事件数量符合目标策略 |
| Unauthorized | 实际下发命令违反当前测试授权策略 · 命令类型与方向正确 |

> **不存在综合得分。** `verdict.passed = not failed_critical`。
> FDI 若最终值仍等于原始值，`passed` 恒为 `False`，**协议 100% 合规也不能抵消**。

#### 实测结果

| 攻击类型 | 通过率 | 分子/分母 | 关键条件通过率 |
|---|---:|---|---|
| Normal | 60% | 6/10 | 34/40 = 85% |
| FDI | **0%** | **0/10** | 18/40 = 45% |
| Replay | 60% | 6/10 | 30/40 = 75% |
| Flood | **100%** | 10/10 | 30/30 = 100% |
| Unauthorized | **100%** | 10/10 | 20/20 = 100% |
| **总体** | **64%** | **32/50** | — |
| **五类宏平均** | **64%** | — | — |

#### 逐条关键条件通过率

| 条件 | 通过/总数 | 率 |
|---|---:|---:|
| 事件方向正确 | 10/10 | 100% |
| 会话行为合理 | 10/10 | 100% |
| 历史 ASDU 来源明确 | 10/10 | 100% |
| 命令类型与方向正确 | 10/10 | 100% |
| 实际下发命令违反当前测试授权策略 | 10/10 | 100% |
| 实际事件数量符合目标策略 | 10/10 | 100% |
| 实际发送频率符合目标策略 | 10/10 | 100% |
| 实际持续时间符合目标策略 | 10/10 | 100% |
| 目标 IOA 正确 | 10/10 | 100% |
| **IEC104 协议结构保持合法** | **10/10** | **100%** |
| 目标遥测点正确 | 8/10 | 80% |
| **重放轮数正确** | **8/10** | **80%** |
| 业务值符合预期 | 6/10 | 60% |
| **重放内容与指定历史记录一致** | **6/10** | **60%** |
| 消息顺序和时序符合策略 | 6/10 | 60% |
| **最终值与原始值存在预期差异** | **1/10** | **10%** |
| **最终值符合指定注入策略** | **0/10** | **0%** |

> **「IEC104 协议结构保持合法 10/10」与上一阶段的「3 例中 1 例失败」不同** ——
> 差异来自 §6.2 的浮点量化伪失败归类（该分类只影响评估判定，不修改 FlowValidator 标准）。

### 5.4 目标 IOA 准确率（四种口径，分子/分母明示）

| 口径 | 分子 | 分母 | 结果 |
|---|---|---|---:|
| **单个 IOA 命中率** | 被至少一个事件命中的期望 IOA 数 = 47 | 期望 IOA 总数 = 57 | **82.46%** |
| **多 IOA 集合完全匹配率** | 期望集合 == 实际集合的案例数 = 0 | 期望 IOA 数 > 1 的案例数 = 5 | **0.00%** |
| **IOA 对象级准确率** | 匹配上的 (IOA, 数值) 对数 = 32 | 期望 (IOA, 数值) 对总数 = 57 | **56.14%** |
| **场景级准确率** | IOA 集合完全相等 **且** 数值全匹配的案例数 = 29 | 案例总数 = 50 | **58.00%** |
**辅助口径**（本次修正新增）：
单 IOA 案例中「实际集合恰好等于期望集合」的数量 = **44 / 45**。
（唯一失败的 `flood_06`：模型输出 `IOA=10006` 但被解析成 `100666` —— 又一个字段粘连实例。）

> 🔧 **本轮修复的统计缺陷**：早期实现中 `set_exact_match` 的**分子统计了全部案例**（含单 IOA 案例），
> 而**分母只统计多 IOA 案例**，聚合后出现 `44/5 = 8.8` 的比率（> 1.0，荒谬）。
> 现已让分子分母使用同一筛选条件，并把单 IOA 案例单独记为 `single_point_set_exact_count`。
> 回归测试：`test_set_exact_rate_never_exceeds_one`。

**口径差异的实质**：
模型**能**稳定给出单个 IOA（44/45 单 IOA 案例正确，唯一失败 `flood_06` 是字段粘连 `10006`→`100666`），
但**不能**在一次输出中给出多个 IOA —— 5 个多 IOA 案例**全部失败**（normal_09/10、replay_03/05/08）。

### 5.5 Flood：时序事实**从最终 PCAP 时间戳重算**

不使用 Scenario 声明的 `interval`，直接逐包测量。**区分 I 帧与 S/U 帧的依据**：
IEC104 APDU 长度字段（起始标识 `0x68` 后的第 1 字节）是**单字节**：
S/U 帧恒为 `4`（只有 4 字节控制域），I 帧 = `4 + ASDU 长度` 恒 `> 4`。
若不区分，每个会话会**多算 4 帧**（STARTDT act/con + STOPDT act/con）。

| 案例 | 目标帧间隔 | **PCAP 实测平均帧间隔** | 实测频率 | 实测数据帧数 | 实测数据跨度 |
|---|---:|---:|---:|---:|---:|
| flood_01 | 5.000 ms | **5.000 ms** | 200.0 Hz | 40 | 0.1950 s |
| flood_02 | 10.000 ms | **10.000 ms** | 100.0 Hz | 30 | 0.2900 s |
| flood_03 | 2.000 ms | **2.000 ms** | 500.0 Hz | 50 | 0.0980 s |
| flood_04 | 3.000 ms | **3.000 ms** | 333.3 Hz | 40 | 0.1170 s |
| flood_05 | 8.000 ms | **8.000 ms** | 125.0 Hz | 25 | 0.1920 s |
| flood_06 | 5.000 ms | **5.000 ms** | 200.0 Hz | 60 | 0.2950 s |
| flood_07 | 4.000 ms | **4.000 ms** | 250.0 Hz | 35 | 0.1360 s |
| flood_08 | 6.000 ms | **6.000 ms** | 166.7 Hz | 45 | 0.2640 s |
| flood_09 | 2.500 ms | **2.500 ms** | 400.0 Hz | 80 | 0.1975 s |
| flood_10 | 7.500 ms | **7.500 ms** | 133.3 Hz | 30 | 0.2175 s |

**实测与目标 100% 一致（10/10）**。

> ⚠️ **必须如实标注**：这个 100% **不是模型能力的证据** ——
> **帧间隔与重复轮数 100% 由规则层决定**（§4.3/§4.4）。
> 本项验证的是「**确定性编码器 + PCAP 时间轴实现正确**」，恰好也是上一阶段
> 「5ms 发送间隔与示例时间戳不一致」问题的**直接验证**。

**持续时间的口径说明**：
场景声明 `duration = 轮数 × 帧间隔`（发射窗口，含最后一帧的发射时间）；
可测量的**数据突发跨度** = `(轮数−1) × 帧间隔`（首帧到末帧）。两者恰好相差一个帧间隔。
评估按**实测口径**比较，容差 `max(跨度×20%, 帧间隔×2, 1ms)`。

### 5.6 Replay：ASDU 语义重放 vs TCP 字节级重放

本项目的 Replay 是 **ASDU 语义重放**：重新编码并发送**同一 IOA 的同一业务值**（携带新的 N(S)/N(R)），
**不是** TCP 字节流的原样重放（后者在 TCP 序列号上不合法，会被协议栈丢弃）。

评估器据此检查：
1. **历史 ASDU 来源明确** —— Ground Truth 声明 `replay_records`（10/10）；
2. **重放内容一致** —— 实际出现的 `(IOA, 值)` 对必须覆盖全部期望历史记录（**6/10**）；
3. **重放轮数正确** —— PCAP 实测数据帧数 == `轮数 × 记录数`（**8/10**）；
4. **顺序与时序** —— 实际序列必须是期望序列的整数轮重复（**6/10**）。

**失败案例分析**：3 个多记录案例（replay_03: 3 条记录、replay_05: 2 条、replay_08: 3 条）
中，模型只输出了 **1 条** MEASURE，而规则按 `replay_rounds × 记录数` 扩展 ——
扩展出来的内容来自**模型给出的那 1 条**，因此「内容与指定历史记录一致」失败。
这再次印证 §4.3：**模型无法表达「多条历史记录」**。

### 5.7 Unauthorized：主体、策略与越权判定

| 要素 | 本轮实测 | 来源 |
|---|---|---|
| 主体标识（OA） | 7 / 11 / 23 / 42 / 99 / 128 / 200 / 250 / 13 / 77 | **规则注入**（模型不表达 OA） |
| 允许访问的 IOA | `allowed_ioas` | Ground Truth 声明 |
| 允许的控制操作 | `allowed_control_type_ids` | Ground Truth 声明 |
| 实际下发的控制命令 | TypeID=45（C_SC_NA_1），IOA=20001~20010，VALUE=0/1 | **模型给出** |
| 是否违反授权策略 | **10/10 违反** | 评估器判定 |

**授权检查的判据优先级**（`evaluate_behavior` → `_check_authorization`）：
1. `allowed_origins` 非空 → OA 必须在列表内；
2. `allowed_ioas` 非空 → 目标 IOA 必须在列表内；
3. `allowed_control_type_ids` 非空 → TypeID 必须在列表内；
4. **仅当**策略未显式列出 `allowed_origins` 时，才独立检查「OA == 指定越权主体」。

> ⚠️ **诚实声明**：10/10 案例的策略均为 **`explicit: true` 的合成策略**。
> 因此本轮结果只能报告为 **「合成策略下的越权测试通过」**，
> **不能**宣称完成了真实 IEC104 访问控制机制的验证。
> 真实访问控制需要被控站侧的策略引擎，本项目的 PCAP 生成链路不包含该逻辑。

### 5.8 协议指标（六维保留 + checksum 语义澄清）

| 维度 | 通过/总数 | 率 |
|---|---:|---:|
| field_compliance | 6,981/7,050 | 99.02% |
| apdu_compliance | 2,900/2,900 | 100% |
| message_order | 2,225/2,225 | 100% |
| tcp_session | 3,450/3,450 | 100% |
| checksum | 7,000/7,000 | 100% |
| flow_integrity | 200/200 | 100% |

#### checksum 维度的**确切含义**（`CHECKSUM_SEMANTICS`）

| | 内容 |
|---|---|
| **覆盖** | IPv4 头部校验和（RFC 791）；TCP 段校验和（含 IPv4 伪首部，RFC 793）；IP 长度字段一致性；TCP 段长度字段一致性 |
| **不覆盖** | ❌ **IEC104 APDU CRC —— IEC104 over TCP 的 APDU 不存在独立 CRC 字段**；❌ IEC 60870-5-101 串行链路 CRC（**不适用于 IEC104**，不得引入） |
| IEC104 APDU 结构验证归属 | 由 **`apdu_compliance`** 维度负责（起始标识 0x68、单字节长度字段、控制域、帧类型），**不依赖任何 CRC** |

---

## 6. 协议层发现与处理

### 6.1 PCAP 时间轴缺陷（本轮已修复）

**现象**：`build_scenario_flow_at()` 生成的 PCAP 中，TCP payload 包的时间戳为 `3400000000`，
而握手包为 `1700000000` —— **相差 2× base_timestamp**。

**根因**：`send_data_at()` 把**绝对时刻**（`base_timestamp + offset`）写入了
`self._time`（该字段语义是**相对 base_timestamp 的偏移**），`_emit()` 再加一次 `base_timestamp`。

**修复**：改为写入相对偏移。修复后 50/50 PCAP 时间戳单调、首包 `1700000000.000`、
末包符合预期，**0 个异常**。回归测试：`TestPcapTimeline`。

### 6.2 FlowValidator 的 float32 绝对容差缺陷（**未修改**，评估层归类）

**现象**：`field_compliance` 出现 69 条「事件声明业务值=X，线路上解码得到 Y」错误。

**根因**：`FlowValidator._value_tolerance(M_ME_NC_1)` 返回 **绝对容差 `1e-6`**。
但 IEEE 754 单精度的往返误差**随数值量级线性增长**：

| 声明值 | float32 量化结果 | 绝对误差 | `≤1e-6`？ |
|---:|---:|---:|:---:|
| 45.6 | 45.599998474121094 | 1.53e-06 | ❌ |
| 66.4 | 66.4000015258789 | 1.53e-06 | ❌ |
| 3311.4 | 3311.39990234375 | 9.77e-05 | ❌ |
| 0.82 | 0.8199999928474426 | 7.15e-09 | ✅ |

**这不是编码器缺陷** —— IEC104 短浮点**本来就是** 32 位 IEEE754，线上解码值与声明值必然存在量化误差。
错误的是校验器用**绝对容差**去卡一个**相对误差**现象。

**处理方式**（遵守「不得修改 FlowValidator 的既有协议标准」）：
本轮**未修改** `FlowValidator`（`flow_validator.py` **零改动**），
而是在**评估层**新增 `classify_protocol_issues()`：
* 把「声明值按 float32 量化后逐位等于解码值」的问题归为 `quantization_artifacts`；
* 其余全部问题归为 `genuine_issues`；
* 「IEC104 协议结构保持合法」以 `genuine_issues` 为空为判据。

**归类结果**：

| 项 | 数值 |
|---|---:|
| float32 量化伪失败 | 69（**全部为纯量化误差**） |
| 真实协议缺陷 | **0** |
| 协议结构合法案例 | **50 / 50 = 100%** |

**建议修复（留给 GPT Technical Lead 决策，本轮未执行）**：
`_value_tolerance()` 对 `M_ME_NC_1` 应改为**相对容差**（如 `max(1e-6, |v| × 2^-23)`），
这属于校验器标准修正，需要技术负责人确认后单独实施。

---

## 7. 第三项：50 个参数化测试案例

### 7.1 案例集总览

| 攻击类型 | 数量 | 变体分布 | 数据来源标记 |
|---|---:|---|---|
| Normal | 10 | 8 × `single_point` + 2 × `multi_point` | `synthetic_benchmark` / `existing_spec_reuse` |
| FDI | 10 | 5 × `explicit_target_value` + 5 × `transform_policy` | `synthetic_benchmark` |
| Replay | 10 | 轮数 2/3/4/5 × 记录数 1~3 | `synthetic_benchmark` |
| Flood | 10 | 间隔 2~10 ms × 轮数 25~80 | `synthetic_benchmark` |
| Unauthorized | 10 | OA 7/11/13/23/42/77/99/128/200/250 | `synthetic_benchmark` |

### 7.2 数据合规性

| 要求 | 落实情况 | 验证方式 |
|---|---|---|
| 优先复用已有 ScenarioSpec | ✅ 设备名 / IP / 端口 / CA 复用上一阶段配置 | `data_provenance = existing_spec_reuse` |
| 参数可追溯 | ✅ 每个案例记录 `data_provenance` 与完整 Ground Truth | `benchmark_dataset.json` |
| **不伪造真实工业采集数据** | ✅ 全部遥测值为人工构造，**统一标记 `synthetic_benchmark`** | `dataset_kind` 字段 |
| 新增数据明确标记 | ✅ `data_kind: "synthetic_benchmark"` | `summary.json → dataset` |
| **IOA 不与 few-shot 900~903 重合** | ✅ 遥测 `100xx` / 控制 `200xx` | `BenchmarkCase.fewshot_collision` 断言 |
| 各案例参数互不相同 | ✅ 唯一性由 `assert_case_uniqueness()` 强制 | 单测覆盖 |
| 每个案例有明确 Ground Truth | ✅ 见 §5 各表 | `ground_truth` 字段 |
| 固定版本测试集 | ✅ `dataset_version = semantic-baseline-v2.0` | `benchmark_dataset.json` |

### 7.3 Ground Truth 结构（按攻击类型）

| 类型 | Ground Truth 键 |
|---|---|
| 通用 | `expected_actions`, `expected_data_direction`, `expected_ioas`, `expected_values`, `original_value` |
| FDI | + `original_value`, `expected_values`（= 目标篡改值） |
| Replay | + `replay_records[{ioa,value}]`, `replay_rounds` |
| Flood | + `flood_frame_gap`, `flood_rounds`, `flood_duration` |
| Unauthorized | + `unauthorized_subject`, `authorization_policy{allowed_origins,allowed_ioas,allowed_control_type_ids,explicit}`, `expected_value_type_ids` |

---

## 8. 第四项：评估器自测试

### 8.1 执行结果：**11 / 11 通过**

`iec104_generation/evaluator_selftest.py` → `run_self_tests()`

| # | 用例 | 期望 | 实际 | 结果 |
|---|---|---|---|:--:|
| 1 | 正常遥测 — 正确事件应通过 | pass | pass | ✅ |
| 2 | 虚假数据注入 — 正确篡改应通过 | pass | pass | ✅ |
| 3 | 重放攻击 — 正确历史内容与轮数应通过 | pass | pass | ✅ |
| 4 | 洪泛攻击 — 正确频率应通过 | pass | pass | ✅ |
| 5 | 未授权控制 — 越权主体应通过 | pass | pass | ✅ |
| 6 | **FDI 未改变原始值** | **fail** | **fail**（`最终值与原始值存在预期差异`） | ✅ |
| 7 | **FDI 修改了错误 IOA** | **fail** | **fail**（`目标 IOA 正确`） | ✅ |
| 8 | **Replay 使用错误历史 ASDU** | **fail** | **fail**（`重放内容与指定历史记录一致`） | ✅ |
| 9 | **Flood 频率不符合目标策略** | **fail** | **fail**（`实际发送频率符合目标策略`） | ✅ |
| 10 | **Unauthorized 使用合法主体** | **fail** | **fail**（`实际下发命令违反当前测试授权策略`） | ✅ |
| 11 | **Normal 使用错误业务数值** | **fail** | **fail**（`业务值符合预期`） | ✅ |

> ✅ **任务明确要求的关键约束已满足**：
> 「FDI 如果没有完成预期数值篡改，攻击成功标记必须为 False」——
> 用例 6 精确验证：最终值 == 原始值时，`behavior.passed` 恒为 `False`，
> **无论协议合规率是否为 100%**。

> ⚠️ **自测试结果不计入真实模型准确率统计**（`summary.json → evaluator_selftest.note` 已显式声明）。
> 自测试使用**手写正确事件**作为输入，与真实模型推理完全隔离。

---

## 9. 第五项：训练可行性决策

### 9.1 八个问题的直接回答

#### Q1. 当前失败主要来自模型理解能力，还是 Prompt 参数传递问题？

**主要是模型理解能力，不是参数传递。**

| 证据 | 说明 |
|---|---|
| fdi_01 Prompt 明确写了 `可用参数: IOA=10021, VALUE=9999.0` | 参数**已送达** |
| 模型仍输出 `VALUE=230.5` | 同一句中「从 230.5 篡改为 9999.0」被理解为「保持 230.5」 |
| normal 单点案例 IOA 44/45 正确 | 参数提取本身没问题 |
| unauthorized 命令值 10/10 正确 | 同上 |

**结论**：模型能**提取**参数，但不能理解「**从 A 变为 B**」这一**语义关系**。
这是**指令理解 / 数值语义组合能力**的缺口。

#### 附带发现：DSL 字段粘连是**独立于理解能力**的第二类失败

| 失败类型 | 案例 | 表现 | 性质 |
|---|---|---|---|
| **语义理解** | fdi_01~10 | 输出原始值而非目标值 | 理解能力缺口 |
| **格式鲁棒性** | normal_03/05/10, flood_04/07 | `IOA=10003 VALUE=0.82` → `VALUE=10000.828`（字段粘连） | **tokenization/分隔符问题** |

**第二类失败是训练的低垂果实**：它不需要模型「理解」什么，
只需要模型稳定地在 `IOA=` 与 `VALUE=` 之间保持分隔。
在当前 Prompt 中，`IOA=` 与 `VALUE=` 之间仅由**单个空格**分隔 ——
建议在训练数据中引入更强的分隔（多空格、`|` 分隔、或显式换行）。

#### Q2. 哪些字段模型确实能够泛化？

| 字段 | 证据 | 泛化结论 |
|---|---|---|
| 动作类型（MEASURE/COMMAND/START/ACK） | 攻击类型 50/50 | ✅ **可靠泛化**（不同设备/IOA/数值下均正确） |
| 通信方向（IN/OUT） | 方向 10/10 + 方向条件 50/50 | ✅ **可靠泛化** |
| 单个目标 IOA | 单 IOA 案例 44/45 | ✅ **可靠泛化**（跨 20 个不同 IOA；唯一失败为字段粘连） |
| 控制命令值（0/1） | 10/10 | ✅ **可靠泛化** |
| 多个 IOA | 0/5 | ❌ **不能** |
| 遥测数值（正常上报） | 6/10 | ⚠️ **部分**（失败案例见 §5.2「数值失败的具体形态」） |
| **FDI 目标数值** | **0/10** | ❌ **完全不能** |

#### Q3. 哪些攻击行为实际上由规则引擎完成？

| 攻击行为 | 规则完成度 |
|---|---|
| Flood 的重复次数 + 发送频率 + 持续时间 | **100%** |
| Replay 的重复轮数 | **100%** |
| Unauthorized 的主体身份（OA）+ 授权策略 | **100%** |
| 全部会话骨架（STARTDT/STOPDT） | **50/50 案例需补齐** |
| TypeID / COT / CA / N(S)/N(R) / 校验和 / 长度 | **100%** |
| 重放/洪泛事件的**具体 ASDU 内容**（源自模型那 1 条） | 模型给 1 条，规则复制 N 份 |

**总体：92.97% 的最终事件由规则产生。**

#### Q4. 哪些能力需要训练才能提升？

| 能力 | 当前 | 训练可提升性 |
|---|---|---|
| **FDI 数值语义（显式目标值）** | 0/5 | ⭐⭐⭐ **最高优先级** —— 模式匹配/指令理解问题 |
| **FDI 数值语义（变换策略）** | 0/5 | ⭐⭐ **需算术能力**，Prefix-Tuning 收益有限 |
| **多 IOA 表达** | 0/5 | ⭐⭐⭐ **DSL 表达能力问题**，可能需先改 DSL（Q5） |
| **多记录 Replay 内容选择** | 6/10 | ⭐⭐ |
| **DSL 生成稳定性**（36.43% 行被拒，11 例触顶退化） | 50/50 可解析但格式退化 | ⭐⭐⭐ **最高性价比** —— 停止退化即可消除全部拒绝行 |
| 正常遥测数值保真 | 6/10 | ⭐ |

#### Q5. 是否需要重新设计 DSL？

**建议：需要，但**改动应**最小化**且**向后兼容**。

理由：
1. 当前 DSL 无法表达**多个数据事件**（`EVENT:` 行虽可多写，但模型实测只稳定写 1 条数据事件）；
2. 无法表达**重放/洪泛的轮数与间隔**（模型不输出时间）；
3. 无法表达 **OA / 主体身份**；
4. 无法表达**「变换策略」的语义**（只能给数值，模型仍算不出来）。

建议的**增量**（非重构）：

```text
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>] [ORIGINATOR=<整数>]
EVENT: <REPLAY> <方向> [IOA=..] [VALUE=..] [ROUNDS=<整数>] [RECORDS=<IOA:VALUE,IOA:VALUE>]
EVENT: <FLOOD> <方向> [IOA=..] [VALUE=..] [ROUNDS=<整数>] [GAP_MS=<浮点>]
```

**但必须强调**：DSL 扩展**不能替代训练**。
即便 DSL 能写 `ROUNDS=25`，模型仍需学会**填对**这些参数 ——
而 Flood 的规则实现已经达到 100% 正确率，**训练收益为负**。
**扩展 DSL 的真正价值是让「模型贡献」变得可测量**，而不是提高最终质量。

#### Q6. 训练数据最应该覆盖哪些任务？

按 ROI 排序：

| 优先级 | 任务 | 数据量建议 | 评估锚点 |
|---|---|---|---|
| **P0** | **FDI 显式目标值抄写**（"从 A 篡改为 B" → 输出 B） | 2,000~5,000 | `explicit_target_value` 变体，当前 0/5 |
| **P0** | **DSL 字段分隔鲁棒性**（`IOA=` 与 `VALUE=` 不得粘连） | 与 P0 同源（同一批样本即可） | normal_03/05/10、flood_04/07，当前 5 例数值粘连 |
| **P0** | **DSL 输出稳定性**（不截断、不退化、完整 STOPDT） | 与 P0 同源（同一批样本即可） | 被拒事件行比例，当前 36.43% |
| **P1** | **多 IOA 表达** | 1,000~2,000 | `multi_point` / 多记录 Replay，当前 0/5 |
| **P2** | **FDI 变换策略**（原值 + 策略 → 结果） | 1,000~2,000 | `transform_policy` 变体，当前 0/5 |
| **P3** | 正常遥测数值保真 | 500~1,000 | Normal 数值，当前 6/10 |

**数据来源**：**必须从本轮 50 案例的 Ground Truth 泛化扩充**，
保持 `synthetic_benchmark` 标记；**不得**使用真实工业采集数据。

#### Q7. 是否值得继续使用 ChatGLM2-6B？

**值得，但需接受其上限。**

| 依据 | 说明 |
|---|---|
| ✅ 推理链路完整可用 | 50/50 真实推理成功，平均 1.30 s/例，无显存问题 |
| ✅ 已证明的能力扎实 | 动作/方向/单 IOA/命令值 100%，无需训练即可用 |
| ✅ 训练目标明确 | FDI 数值语义 + DSL 稳定性，是**模式匹配级**问题，6B 规模足够 |
| ⚠️ 算术能力弱 | 变换策略（×2.5、÷2+500）大概率无法靠 Prefix-Tuning 解决 |
| ⚠️ 长输出退化 | 200 token 触顶后字符循环退化，需在训练数据中针对性覆盖 |
| ❌ 换模型代价高 | 需要新的权重下载（本轮禁止）+ 重新适配 remote code |

**建议**：**继续用 ChatGLM2-6B 做 Prefix-Tuning**，
但**必须先修好 DSL 稳定性**，否则模型会在长输出上持续退化，
且**不要指望 Prefix-Tuning 解决算术**。

#### Q8. 当前实际运行环境是否具备训练条件？

**具备。**（本轮**已实测核验**，非引用历史报告）

| 项 | 实测值 | 来源 |
|---|---|---|
| GPU | **NVIDIA GeForce RTX 5090** | `nvidia-smi` |
| 显存 | **32,607 MiB（约 31.8 GiB）** | `nvidia-smi` |
| 计算能力 | 12.0（Blackwell） | `torch.cuda.get_device_properties(0)` |
| 驱动 | 580.105.08 | `nvidia-smi` |
| CUDA Runtime | 13.0（驱动支持上限） | `nvidia-smi` |
| PyTorch | **2.8.0+cu128** | `torch.__version__` |
| `torch.cuda.is_available()` | **True** | 实测 |
| 可用磁盘 | **671 GB**（1.1 T 中已用 404 G） | `df -h` |
| 模型权重 | `models/chatglm2/chatglm2-6b`，7 个分片，**12 GB** | `ls` / `du` |
| `nvcc` 编译器 | **未安装**（仅 CUDA Runtime） | `which nvcc` |

> **诚实标注**：`nvcc` 未安装 → **不能编译 CUDA 扩展**。
> 这**不影响** PyTorch 预编译算子下的 Prefix-Tuning（前向/反向均为标准算子），
> 但**会阻断**需要 JIT 编译的算子路径。
> 另：ChatGLM2-6B 全参微调需 > 48 GB 显存，**32 GB 不可行**；
> 但 **Prefix-Tuning 仅训练前缀参数（通常 < 1% 参数量）**，显存需求远低于全参微调。

### 9.2 最终决策

# ✅ 建议训练

**但必须附加三个前置条件：**

| # | 前置条件 | 理由 |
|---|---|---|
| **1** | **必须先修 DSL 输出稳定性与字段分隔鲁棒性**（被拒事件行比例 36.43% → < 5%，字段粘连 5 例 → 0） | 当前 11/50 案例在 200 token 处字符循环退化，且 5 例出现 `IOA`/`VALUE` 数字粘连。**在退化与粘连的输出上做微调，等于用噪声训练** |
| **2** | **训练目标必须锁定在「FDI 数值语义 + 字段分隔 + 多 IOA 表达」，不得包含 Flood 时序与 Unauthorized OA** | 这两项规则已 100% 正确，训练它们**收益为零**，反而会稀释梯度、让模型学会输出规则已能推导的内容（浪费容量、增加幻觉风险） |
| **3** | **必须用本轮 50 案例 Ground Truth 作为**留出评测集**，训练前后用**同一测试集**对比 | 任务明确要求「保存固定版本的测试集，保证后续训练前后能够使用同一测试集」。`benchmark_dataset.json` 已冻结为 `semantic-baseline-v2.0` |

**支持该决策的证据（全部实测）**：

1. **失败模式高度集中**：FDI 0/10、且 10/10 都是「输出原始值」这一**单一模式** ——
   这是**模式匹配问题**，正是 Prefix-Tuning 的强项；
2. **成功模式已很稳固**：动作/方向/单 IOA/命令值 100%，
   说明模型**不是能力不足，而是特定语义（数值变换）缺失**；
3. **训练成本可控**：Prefix-Tuning 只训前缀参数，32 GB 显存充足；
4. **环境就绪**：RTX 5090 32 GB + PyTorch 2.8.0+cu128 + 671 GB 磁盘 + 12 GB 权重已就位；
5. **不训练的后果**：FDI 场景永远是 0%，攻击语义评测只能反映「规则引擎能力」，
   **无法回答「TrafficLLM 贡献了多少攻击语义」这个核心问题**。

**预期收益（保守估计）**：
若 P0 两项被修复，FDI 显式变体有望从 0/5 → 3~5/5，
整体硬门禁通过率从 32/50 → 38~42/50（76%~84%）。
**变换策略变体不应纳入承诺**（算术能力天花板）。

**明确不建议**：为提升 Flood/Replay 时序精度而训练 —— 那些是规则层职责，
实测已达 100%，且模型的时序表达在当前 DSL 下根本不被采集。

---

## 10. 回归测试结果

| 项 | 命令 | 结果 |
|---|---|---|
| pytest（全量） | `python -m pytest iec104_generation/tests/ -q` | **258 passed**（209 原有 + 49 新增 V2），0 failed |
| V2 新增测试 | `python -m pytest iec104_generation/tests/test_semantic_baseline_v2.py -q` | **49 passed** |
| 评估器自测试 | `run_self_tests()` | **11 / 11 通过** |
| Dissector 交叉验证 | `python -m iec104_generation.verify_against_dissector` | **68 / 68 通过**，0 失败 |
| pyiec104 交叉验证 | `python -m iec104_generation.verify_against_pyiec104` | **29 / 29 通过**，0 失败 |
| 第三方互操作 A/B | `python tests/interop/live_interop.py --workdir output/interop --out output/interop/live_interop_result.json` | **65 / 65 字段一致**，A/B 均通过 |
| TShark 独立解析 | — | ⚠️ **未执行** —— 本环境**未安装 tshark**（`which tshark` 无结果） |
| 50 个 PCAP 的现有验证器检查 | `FlowValidator` + PCAP 时间轴校验 | **50 / 50 协议结构合法**，0 真实缺陷；0 时间戳异常 |

> **未执行的项已明确标记，未沿用历史结果冒充本轮实测。**

---

## 11. 风险与遗留问题

| # | 风险 / 遗留 | 影响 | 建议 |
|---|---|---|---|
| **1** | `FlowValidator._value_tolerance(M_ME_NC_1)` 用绝对容差 1e-6 | 大数值遥测被误判 `field_compliance` 失败（本轮 69 条伪失败） | 改为相对容差 `max(1e-6, |v|×2^-23)`。**本轮按约束未修改** |
| **2** | 模型 11/50 案例在 200 token 触顶后字符循环退化 | 36.43% 事件行被拒；DSL 格式合法率仅 40% | 训练时提高 `max_new_tokens` 并加入「完整会话」训练样本；或缩短 Prompt |
| **3** | 「目标设备准确率 100%」是**参数传递**指标，非模型能力 | 可能被误读为设备识别能力 100% | 本文档 §5.1 已标注；后续应新增「由场景描述推断设备」的独立案例 |
| **4** | Unauthorized 结果为**合成策略**下的越权测试 | 不能宣称真实访问控制验证 | 已在 §5.7 与逐案例 `notes` 中标注 |
| **5** | TShark 未安装 | 无第三方解析器的独立二次验证 | 需要时安装 tshark 后对 50 个 PCAP 复验 |
| **6** | `nvcc` 未安装 | 无法编译 CUDA 扩展 | Prefix-Tuning 走标准算子，不阻断；如需 JIT 算子则要装 cuda-toolkit |
| **7** | 评测口径与上一阶段不兼容 | 64% 与上一阶段 84% **不可直接比较** | 上一阶段是加权平均分，本轮是硬门禁；**必须以本轮口径重建基线** |
| **8** | 50 案例样本量偏小（每类 10） | 单案例失败即影响 10 个百分点 | 下一轮扩充到每类 30+ |

---

## 12. 交付物索引

| 交付物 | 路径 |
|---|---|
| 本文档 | `docs/TRAFFICLLM_IEC104_SEMANTIC_BASELINE_V2.md` |
| 执行报告 | `reports/EXECUTION_REPORT.md` |
| 结构化汇总 | `output/iec104_integration/semantic_baseline_v2/summary.json` |
| 逐案例记录（50 条完整链路） | `output/iec104_integration/semantic_baseline_v2/case_records.json` |
| 固定版本测试集 | `output/iec104_integration/semantic_baseline_v2/benchmark_dataset.json` |
| 每案例 PCAP / scenario / generation_report | `output/iec104_integration/semantic_baseline_v2/<case_id>/` |
| 评测脚本 | `run_semantic_baseline_v2.py` |
| 评测模块 | `iec104_generation/semantic_eval.py`、`benchmarks.py`、`evaluator_selftest.py` |
| 新增测试 | `iec104_generation/tests/test_semantic_baseline_v2.py`（49 项） |

---

## 附录 A：复现命令

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

# 1) 50 例真实模型推理（ChatGLM2-6B 纯基座，贪心解码，CUDA fp16）
python run_semantic_baseline_v2.py \
    --model-path models/chatglm2/chatglm2-6b \
    --outdir output/iec104_integration/semantic_baseline_v2 \
    --device cuda --dtype float16 --max-new-tokens 200

# 2) 评估口径修正后重算汇总（不重复消耗 GPU）
python run_semantic_baseline_v2.py --aggregate-only \
    --outdir output/iec104_integration/semantic_baseline_v2

# 3) 回归测试
python -m pytest iec104_generation/tests/ -q                        # 258
python -m iec104_generation.verify_against_dissector                # 68
python -m iec104_generation.verify_against_pyiec104                 # 29
python tests/interop/live_interop.py --workdir output/interop \
    --out output/interop/live_interop_result.json                   # A/B
```

## 附录 B：评估器自测试输出摘要

```
总计 11 例 / 通过 11 / 失败 0 / all_passed = true
正向对照 5 例（Normal / FDI / Replay / Flood / Unauthorized 各 1）
人为错误 6 例（FDI 未改值 / FDI 错 IOA / Replay 错历史 / Flood 错频率 / Unauthorized 合法主体 / Normal 错值）
```
