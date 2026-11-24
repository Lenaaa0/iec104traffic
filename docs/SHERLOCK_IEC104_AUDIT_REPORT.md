# Sherlock IEC-104 流量生成系统：阶段 0 审计报告

> 审计日期：2026-11-15  
> 本轮范围：只审计，不启动训练，不覆盖旧权重、PCAP 或日志。

## 1. 审计结论摘要

1. **STARTDT 实际线上编码正确**：编码器使用 Wireshark 解码后的功能标识 `0x01/0x02`，随后通过 `bit2..bit7` 移位编码为线上控制域 `0x07/0x0B`。现有 PCAP 中实际字节为：
   - STARTDT act：`68 04 07 00 00 00`
   - STARTDT con：`68 04 0B 00 00 00`
2. **交接文档中的 STARTDT 字节记录错误**：`docs/SHERLOCK_IEC104_HANDOFF.md` 写成 `68 04 01 00 00 00` / `68 04 02 00 00 00`，与真实代码和 PCAP 不一致，应改为 `0x07/0x0B`。
3. **Header/Session 字段职责冲突目前只存在于训练目标设计，尚未进入推理链路**：Header 输出完整 APCI（含 N(S)/N(R) 候选），Session 输出也含 N(S)/N(R)；但评估/组流脚本完全没有加载 Session PEFT。后续必须统一职责，避免两个模型同时拥有最终序号语义。
4. **Session 独立训练会话只有 25 条，且每条都被截断为 64 个 APDU**。该规模不足以可靠训练“通用会话生成”；更严重的是当前 Session 样本丢失了每个包所属的原始来源、时间和前置状态，无法支持窗口化和时序条件学习。
5. **当前 v2 数据构建器存在会话识别风险**：仅以归一化双向五元组作为 session key，忽略 TCP 五元组复用、来源 PCAP 和连接生命周期；跨四个来源合并后得到 32 个 key，若五元组在来源内复用，会错误合并为一个会话。

---

## 2. P0 问题

### P0-1：STARTDT 编码与现有 PCAP 审计

#### 相关代码位置

- `iec104_generation/constants.py`：59-67
- `iec104_generation/apdu_encoder.py`：88-127、205-224
- `iec104_native/scripts/assemble_sherlock_flow.py`：303-316

#### 实际实现

`UFrameFunction.STARTDT_ACT = 0x01`、`STARTDT_CON = 0x02` 是控制域 `bit2..bit7` 的**解码后功能标识**。`encode_u_frame()` 调用 `_pack_control()`，后者执行：

```python
ctrl |= (u_function & 0x3F) << 2
```

因此线上第一个控制字节分别是 `0x07`、`0x0B`。没有发现把 `0x01/0x02` 直接写入控制域的错误。

#### 实测结果

执行当前编码器得到：

| 功能 | 实际线上 APDU |
|---|---|
| STARTDT act | `680407000000` |
| STARTDT con | `68040b000000` |
| STOPDT act | `680413000000` |
| STOPDT con | `680423000000` |
| TESTFR act | `680443000000` |
| TESTFR con | `680483000000` |

从现有 `sherlock_flow_final.pcap` 回读 TCP payload，也实际观察到：

- `680407000000`
- `68040b000000`

所以“历史 PCAP 的 STARTDT 字节错误”这一担忧不成立。真实问题是**交接文档记录错误**。

#### 为什么仍需关注

现有自动插入逻辑只检查 `startdt_inserted` 布尔值，且 repair 模式会无条件在每条会话前插入 STARTDT。它没有区分：

- 原始样本/模型是否已有 STARTDT；
- 已存在的是 act、con，还是二者；
- 原始数据是否因抓包起点截断而缺失 STARTDT；
- act/con 的方向是否正确。

虽然当前旧模型只生成了 S 帧和非法帧类型 2，尚未产生 U 帧冲突，但新 Session 模型加入后，该风险会变成现实问题。

#### 建议修改方案

1. 保留 `constants.py` 与编码器语义；不要把枚举改成 `0x07/0x0B`，否则会破坏解码掩码约定。
2. 在组流器中先扫描原始会话的 U 帧：
   - 已有 act/con：不重复插入；
   - 只有 act：补 con，并记录 `repair_action`；
   - 都没有：按生成策略补 act/con，并记录 `inserted_by_repair=true`。
3. 建立明确的会话控制状态：`STOPPED -> STARTDT_ACT_SENT -> STARTED -> STOPDT_ACT_SENT -> STOPPED`。
4. 修复交接文档的字节表。

#### 验证方法

- 新增字节级测试：见 `iec104_generation/tests/test_p0_iec104_protocol.py`。
- 使用 TShark 固定版本解析，要求显示 `STARTDT act/con`。
- 对每个会话记录：
  - act 数量必须为 1；
  - con 数量必须为 1；
  - act 必须 client -> server；
  - con 必须 server -> client；
  - con 时间必须晚于 act；
  - 不得同时存在“模型生成”和“repair 插入”的重复 act。

#### TShark 环境状态

当前环境未发现 `tshark` 可执行文件，因此本轮无法完成外部 dissector 验证。该项保持为 **P0 未闭环**，不能用项目内解析器替代。

---

### P0-2：Header PEFT 与 Session PEFT 的 APCI/序号职责冲突

#### 相关代码位置

- `iec104_native/scripts/build_sherlock_generation_dataset_v2.py`：122-152
- `iec104_native/scripts/eval_sherlock_generation.py`：27、129-238
- `iec104_native/scripts/assemble_sherlock_flow.py`：108-136、324-382
- `iec104_native/scripts/train_sherlock_gen_v2.sh`：33-57

#### 具体风险

当前字段归属如下：

| 字段 | Header 数据目标 | Session 数据目标 | 组流 repair |
|---|---|---|---|
| 五元组 | 有 | 有（每事件重复） | 使用 Header/样本头 |
| 帧类型 | APCI 隐含 | 显式 | 使用解析结果 |
| N(S)/N(R) | APCI 隐含 | 显式 | 状态机覆盖 |
| APDU LL | 置 0 | 无 | 确定性重算 |

这存在三类问题：

1. Header 的 APCI 候选和 Session 的事件序号目标会学习同一部分信息；
2. Session 输出包含 ASDU，等于再次拥有 Payload 的内容语义；
3. 评估脚本只调用 Header/Payload，不调用 Session，因此当前 Session 训练链路没有端到端生成和评估入口。

#### 为什么产生问题

v2 目标沿用了“包级双 PEFT”的输出结构，随后直接把同一会话的 N(S)/N(R) 放入 Session 目标，没有先定义事件计划与原始 APCI 的分层。因此 Session 同时学习：

- 事件序列；
- 最终序号；
- ASDU 内容；
- 重复的五元组。

这既增加职责冲突，也让 25 条会话更难学。

#### 建议修改方案

采用明确分层，且不推翻现有双 PEFT：

- **Header PEFT**
  - 五元组；
  - 原始 APCI 候选控制字段；
  - 候选 N(S)/N(R) 仅用于 preserve 评估。
- **Session PEFT**
  - 只输出事件计划：`direction + frame_type + optional payload_ref/type_id + timing class`；
  - 不输出最终 N(S)/N(R)；
  - 不输出 ASDU hex；I 帧只给 TypeID/Payload 调用条件。
- **Payload PEFT**
  - 只输出 TypeID 条件下的 ASDU。
- **Protocol State Machine**
  - 最终 N(S)/N(R) 的唯一所有者。
- **Deterministic Encoder**
  - LL、帧长度、APDU 拼装。
- **TCP Builder**
  - Seq/Ack。

这样 Session 只负责“发生了什么、顺序和方向是什么”，而 Header 保留原始 APCI 候选用于模型能力评估。

#### 验证方法

1. 增加字段所有权测试，禁止 Session schema 出现 `n_s/n_r/asdu_hex`。
2. 增加重复注入测试：同一事件同时经过 Header、Session、Payload 时，只允许状态机写最终序号。
3. 输出三种来源的对照：
   - Header-only preserve；
   - Session event plan + Payload；
   - repair。
4. 分别报告模型预测的 N(S)/N(R) 命中率和 repair 后合法率，不能只报告 repair。

---

### P0-3：Session 数据规模与样本语义不足

#### 相关代码位置

- `iec104_native/scripts/build_sherlock_generation_dataset_v2.py`：66-72、180-231、255-294
- `iec104_native/data_sherlock_gen_v2/manifest.json`

#### 实测数据

v2 manifest：

| Split | 独立会话 | Header 行 | Payload 行 | Session 行 | TypeID |
|---|---:|---:|---:|---:|---|
| train | 25 | 1600 | 800 | 25 | 仅 13 |
| validation | 3 | 192 | 96 | 3 | 仅 13 |
| test | 4 | 256 | 128 | 4 | 仅 13 |

进一步逐样本检查：

- train 25 条 Session 样本长度全部为 64；
- validation 3 条全部为 64；
- test 4 条全部为 64；
- 每条均为双向 32 + 32；
- 全部为 I/S 帧，没有 U 帧；
- 训练集中 I 帧方向占主导，另一方向全部为 S 帧；
- I 帧 N(S) 在样本内连续，但起点大多在 6/7/4 一带；
- Session 样本不含 `source_pcap_id`、`session_id`、时间戳、包序号、窗口前置状态。

418097 是解析出的合法 APDU 数量，不是独立会话数量。当前 Session 真正训练样本是 **25 条**。

#### 原始来源复核

本次复核原始四个 PCAP 的单向 TCP payload 流：

| 来源 PCAP | 单向流 | payload 包 |
|---|---:|---:|
| `switch-n302-pcap-mir2.pcap` | 64 | 307110 |
| `switch-n303-pcap-mir6.pcap` | 10 | 48465 |
| `switch-n318-pcap-mir3.pcap` | 12 | 53892 |
| `switch-n321-pcap-mir2.pcap` | 2 | 8630 |

合计 88 个单向流、418097 个 payload 包，与 v2 manifest 一致。归一化后为 44 个潜在双向连接；当前构建器得到 32 个双向会话，说明已有 12 个方向没有形成双向 key 或被长度条件过滤。

#### 原始 STARTDT 复核

在上述四个来源 PCAP 中，按精确线上字节检查：

- `680407000000`
- `68040b000000`

**0 个单向流包含这两种 APDU**。这说明真实捕获数据没有可直接复用的 STARTDT act/con。repair 模式插入 STARTDT 必须明确标记为确定性修复，不能宣称是模型生成或真实数据复现。

#### 为什么产生问题

`max_packets_per_session=64` 将每条会话的前 64 个 APDU直接截断，未保留：

- 完整会话长度；
- 原始连接生命周期；
- 起始状态；
- 时间轴；
- 窗口边界状态。

同时 `sessions_by_key` 跨所有来源 PCAP 合并，key 中不含来源 PCAP、TCP 握手、FIN/RST 或连接实例标识。若五元组复用，会把多个独立连接错误合并。

此外，`split_sessions()` 只切完整会话列表，没有生成滑动窗口，也没有验证窗口是否跨 split；`session_output()` 中的 ASDU 又与 Payload PEFT 职责重复。

#### 建议修改方案

1. **不要立即把 Session PEFT 训练目标标为可支撑**。25 条独立会话只能作为可行性/过拟合基线，不能证明泛化能力。
2. 重建 session key，至少包含：
   - `source_pcap_id`；
   - 双向五元组；
   - 连接实例序号；
   - 必要时 TCP SYN/FIN 边界。
3. 每个会话保留完整事件序列，然后按连接实例先切 train/validation/test。
4. 在各自 split 内生成滑动窗口；每个窗口提供：
   - `session_id/window_id`；
   - `start_ns`；
   - `receive_expected_ns`；
   - `startdt_state`；
   - 事件列表。
5. Session 目标改为事件计划，不输出最终 N(S)/N(R) 和 ASDU hex。
6. 报告独立会话数、窗口数、窗口长度分布和窗口来源比例，明确窗口数不等于独立会话数。
7. 在只有 32 个双向会话的情况下，Session 训练应先做基线；若验证集泛化差，应如实报告数据不足，而不是扩大重叠窗口制造规模。

#### 验证方法

- 构建器输出 `session_manifest.json`，列出每个来源、连接实例、split、窗口；
- 自动检查同一 `session_id` 不跨 split；
- 自动检查每窗口前置状态与上一窗口末尾一致；
- 检查每个窗口 token 长度不超过上下文；
- 做留一来源 PCAP holdout，仅作为补充实验，并明确训练规模下降。

---

## 3. P1 问题

### P1-1：协议状态机职责不完整，尚未真正接入组流器

#### 位置

- `iec104_generation/protocol_state.py`：59-161
- `iec104_native/scripts/assemble_sherlock_flow.py`：292-382

#### 风险

`ProtocolState` 实际是“控制站视角”的简化状态，而不是双向会话状态；`on_startdt_act()` 会直接把传输状态置为 `STARTED`，与用户要求“收到 con 后才进入数据传输状态”不一致。组流器没有使用该类，而是维护两个字典：

- `next_ns`
- `expected_nr`

这与建议的 `send_ns/receive_expected_ns/last_advertised_nr` 语义相近，但没有独立的 `last_advertised_nr`，也没有区分“已接收进度”和“已对外通告的确认位置”。

#### 建议与验证

- 重构为双向 `DirectionalSequenceState`；
- 修正 act/con 状态转换；
- 用组流器替换本地临时字典；
- 增加回绕、双向独立、禁止超前确认、延迟确认测试。

### P1-2：N(R) 单调性校验不适用于模 32768 序号

#### 位置

- `assemble_sherlock_flow.py`：244-252

当前使用普通整数比较 `rrs[i+1] >= rrs[i]`，当 N(R) 从 32767 回绕到 0 时会被误判。应使用模差值并结合“已确认 I 帧计数”。

### P1-3：评估脚本的“合法率”口径偏弱

#### 位置

- `eval_sherlock_generation.py`：99-123、171-229

`normalize_apci()` 会把 LL 置零；`parse_apdu()` 只要能解析就被视为有效。旧模型还生成 frame type `2`，这是保留位，不属于合法 I/S/U 帧，但汇总只展示计数，没有将其列入错误率。因此“APCI 合法率 100%”只代表“字节能被宽松解析”，不代表协议帧型合法。

建议区分：

- 字节可解析率；
- 帧型合法率；
- LL/ASDU 结构合法率；
- 会话序号合法率。

### P1-4：v2 Payload 训练数据在切分后几乎退化为单一 TypeID

全局有 6 个 TypeID，但各 split 统计只显示 TypeID 13。原因是绝大部分报文是 TypeID 13，少数其他类型所在会话被整体分配到其他 split，且 header/payload 统计按会话内样本生成，无法保证每个 split 的 TypeID 多样性。

建议在保持会话级隔离的前提下采用分层分组切分或按 TypeID 覆盖报告；不能通过包级随机切分解决。

### P1-5：训练脚本当前存在实际参数问题

`train_sherlock_gen_v2.sh` 中 `--fp16` 后紧接 `--seed`，仍可被 argparse 解析为布尔标志加独立值；更大的风险是脚本没有显式 `--do_eval`，因此历史训练状态中 `best_model_checkpoint=null`，不能证明完成了有效验证选优。旧 Header/Payload 日志显示训练 1 epoch、4000 steps，而非交接文档中的统一 2 epoch。

建议分别核对：

- Header/Payload/Session 实际启动参数；
- eval 是否执行；
- optimizer steps；
- NaN/Inf；
- 最佳 checkpoint；
- 学习率实验。

### P1-6：PCAP 时间仍是固定模板

组流器使用 `base_timestamp + session_index * 10.0`，每个数据帧固定延迟 1ms，握手固定 1ms RTT。当前 PCAP只适合协议调试，不是统计保真结果。

原始来源复核表明各来源时间结构差异明显：

| 来源 | 单向流开始跨度 | 相邻开始间隔 min/median/max |
|---|---:|---|
| n302 | 9.9768s | 0.000624 / 0.049402 / 6.339108s |
| n303 | 2.6940s | 0.025057 / 0.160329 / 1.026872s |
| n318 | 9.1274s | 0.076826 / 0.196272 / 6.680198s |
| n321 | 1.0391s | 1.039103 / 1.039103 / 1.039103s |

这里按“单向流开始”统计，不能直接当作“32 条双向会话”的最终口径。后续应按正确连接实例重算并实现 `synthetic/sherlock/replay`。

---

## 4. P2 问题

1. **缺少 Session PEFT 的推理入口**：现有评估与组流脚本不加载 Session adapter。
2. **缺少请求/响应业务语义关联模型**：TypeID 13 主导会话，未建立 COT/TypeID/方向配对规则。
3. **ASDU 结构校验不完整**：当前主要检查首字节/长度，尚未按 TypeID 校验 VSQ/COT/OA/CA/IOA/对象数量。
4. **来源级数据泄漏检查不足**：现有只做归一化五元组交集，没有 `source_pcap_id` 分布和连接实例检查。
5. **Wireshark/TShark 固定版本未落地**：当前环境无 `tshark`，无法完成 P0-1 的外部解析闭环。
6. **preserve 的非法生成记录存在静默丢弃风险**：组流器在初始解析阶段直接 `continue`，只记录“不可解析”，没有完整保留原始生成文本和失败分类。
7. **旧交接文档与真实实现不一致**：除 STARTDT 字节外，文档称双 PEFT 为“原始双 PEFT”，但 v2 目标与旧评估的 instruction/output 格式并不完全相同，应区分 v1 权重与 v2 数据口径。

---

## 5. 本轮实际修改与验证

### 已完成

- 新增 `iec104_generation/tests/test_p0_iec104_protocol.py`：
  - U 帧六种功能的精确线上字节；
  - STARTDT act/con 编码与方向顺序；
  - N(S) 32767 -> 0 回绕；
  - N(R) 32767 -> 0 回绕；
  - APDU LL=253 边界；
  - S/U 帧长度。
- 执行测试：`10 passed in 0.03s`。

### 本轮未修改

- 未修改协议编码实现，因为实际编码正确；
- 未修改 `trafficllm_backend.py`；
- 未修改旧权重；
- 未修改旧 PCAP、报告或训练日志；
- 未启动任何训练。

### 资产保护状态

| 资产 | 状态 |
|---|---|
| `iec104_native/peft/sherlock_header` | 未修改 |
| `iec104_native/peft/sherlock_payload` | 未修改 |
| `iec104_native/output/sherlock_gen_final/*` | 未修改 |
| `iec104_native/peft/header_train.log` | 未修改 |
| `iec104_native/peft/payload_train.log` | 未修改 |
| `iec104_native/data_sherlock_gen_v2` | 未修改 |

---

## 6. 下一阶段建议顺序

1. **P0-2 字段职责落地**
   - 修改 `build_sherlock_generation_dataset_v2.py` 的 Session schema；
   - 增加 session 事件计划解析器；
   - 增加字段所有权测试。
2. **P0-3 会话实例与来源追踪**
   - 增加 `source_pcap_id/session_id/flow_id/packet_index/timestamp/relative_session_time`；
   - 先切连接，再在 split 内生成窗口；
   - 修正五元组复用导致的会话误合并。
3. **P0-1 状态机接入与控制帧去重**
   - 双向序号状态；
   - 已有 STARTDT 检测；
   - repair 插入审计记录；
   - 尝试提供/安装 TShark 后执行外部验证。
4. **P1 评估口径修正**
   - 严格帧型、LL、TypeID/ASDU、会话序号分开统计；
   - preserve 原始输出全量落盘，不静默删除。
5. 完成以上 P0 后，再决定 Session PEFT 是否值得进入正式学习率实验和训练。

---

## 7. 当前可信与不可信的结论

### 可信

- 当前编码器生成 STARTDT act/con 的线上字节正确；
- 现有 PCAP 中的 STARTDT 实际字节为 `0x07/0x0B`；
- 418097 是 APDU 数，不是会话数；
- v2 Session train 只有 25 条独立会话；
- tuple overlap=0 是当前构建器确实报告的结果；
- 当前旧模型原始会话序号合法会话为 0/17，与报告一致；
- repair 后 17/17 是状态机重写后的结果，不等价于模型自主能力。

### 不可信或需降级使用

- “历史 STARTDT 编码为 `68 04 01/02`”——与代码/PCAP 不符；
- “包级合法率 100%”——只代表宽松解析，不是严格协议合法；
- “三个模型统一训练 2 epoch”——现有旧权重日志显示 1 epoch/4000 steps，Session 尚无权重；
- “Session 已建立会话级训练集”——目前只有 25 条截断样本，缺状态/时间/来源；
- “32 条双向会话的最终时间统计”——需按真实连接实例重新计算。
