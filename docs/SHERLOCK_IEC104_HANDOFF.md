# Sherlock IEC-104 生成模型：总体实施计划与交接 Prompt

> **新 Agent 会话使用方式**：将本文件完整交给新 Agent，并要求它先阅读相关源码和已有产物，再从“当前状态/待办”继续；不要重新下载数据、不要破坏旧基线、不要跳过会话级切分与统计保真要求。

---

## 一、最终目标

基于真实 Sherlock `01-Basic` IEC-104 流量，改造并重训 TrafficLLM 的原始 MTG 双 PEFT 生成链路：

- **Header PEFT**：学习五元组 + APCI；
- **Payload PEFT**：学习 ASDU；
- **Session PEFT（新增）**：学习完整 TCP 会话、帧顺序与连续 N(S)/N(R)；
- 最终生成不仅能被 Wireshark 识别为 IEC-104，而且**协议语义、连接生命周期和时间统计特征都接近真实 Sherlock** 的双向流 PCAP。

项目不是只追求 APDU 字节合法，而是同时追求：

1. **协议合法性**：TCP、APCI、I/S/U 帧、ASDU 均合法；
2. **会话一致性**：N(S)/N(R)、STARTDT、请求确认关系自洽；
3. **统计保真性**：五元组、帧类型、ASDU 类型、方向、包长和时间分布接近 Sherlock；
4. **模型自主能力**：模型原始输出与规则修复后结果分开评估，不能用后处理掩盖模型缺陷。

---

## 二、已确认的架构与口径

### 2.1 双 PEFT + Session PEFT

沿用原版 TrafficLLM MTG 架构，不写死五元组：

- Header 输出：`{'src', 'dst', 'proto', 'sport', 'dport', 'apci'}`；
- Payload 输出：`{'type_id', 'asdu': 'hex'}`；
- Session 输出：一条双向 TCP 连接的有序包序列。

### 2.2 APCI 与 ASDU 分离

- Header PEFT 学五元组和 APCI；
- Payload PEFT 学 ASDU；
- S/U 帧没有 ASDU，不调用 Payload PEFT；
- I 帧必须具有完整 ASDU。

### 2.3 APDU Length

训练时 Header 的 APCI 长度字段 LL 归零，避免两个 PEFT 独立生成导致长度不一致。

推理时按帧类型规则回填：

- I 帧：`LL = 4 + len(ASDU)`；
- S 帧：`LL = 4`，APDU 总长严格为 6 字节；
- U 帧：`LL = 4`，APDU 总长严格为 6 字节。

### 2.4 数据切分

- 按**双向 TCP 会话/五元组**切分；
- 同一会话不能跨 train/validation/test；
- 不允许退回随机包级切分；
- 当前 v2 的 tuple overlap 已为 0。

### 2.5 模型与协议栈的职责

- 模型决定“生成什么报文”；
- 协议状态机负责保证“这些报文在同一会话内彼此自洽”；
- 评估必须分别报告：
  - 模型原始输出（preserve）；
  - 确定性协议修复后输出（repair）。

---

## 三、总体实施顺序（必须持续遵循）

### 1. 保留当前权重作为基线

旧权重：

- `iec104_native/peft/sherlock_header`
- `iec104_native/peft/sherlock_payload`

旧基线包级合法率已为 100%，但模型原始会话序号合法会话为 0/17。旧权重只作为对照，不得覆盖。

### 2. 修复并统一训练脚本参数

当前统一基线：

- `num_train_epochs=2`
- `learning_rate=1e-2`
- `warmup_ratio=0.05`
- `per_device_train_batch_size=4`
- `gradient_accumulation_steps=2`
- `pre_seq_len=128`
- `fp16`
- `seed=42`

训练脚本与实际启动参数必须一致，三个 PEFT 串行训练。

### 3. 重建会话级切分的数据集

当前 `iec104_native/data_sherlock_gen_v2` 已完成基础版本：

- 32 条双向会话；
- 64 个单向五元组；
- 418097 个合法 APDU；
- train/validation/test tuple overlap = 0。

仍需增强：

- 增加每会话更多包数或合理的数据扩增；
- 保存**按来源 PCAP 分组**的真实相对时间轮廓；
- 保存每包相对会话起点的时间偏移；
- 统计五元组、TypeID、帧类型、ASDU 长度、方向和时间的经验分布；
- 评估 Session train 仅 25 条是否足以训练会话模型。

### 4. 增加条件化 instruction

Header instruction 必须携带五元组条件，例如：

```text
Please generate an IEC104 packet from 172.16.1.2 to 172.16.3.15,
source port 38618, destination port 2404, protocol 6.
```

Payload instruction 必须携带 ASDU TypeID 条件，例如：

```text
Please generate the ASDU payload for IEC104 type 13 (M_ME_NC_1).
```

Session instruction 必须携带连接五元组条件。

### 5. 增加带 ASDU 类型的联合训练目标

Payload 目标不能只是裸 hex，应为：

```python
{'type_id': 13, 'asdu': '0d040100...'}
```

这样才能直接评估 ASDU TypeID 准确率，并让 Payload 生成受类型条件约束。

### 6. 加入会话级样本，让模型学习连续序号

每个 Session 样本对应一条双向连接，输出按时间顺序记录：

- 五元组与方向；
- 帧类型；
- N(S)/N(R)；
- ASDU。

目标是让模型学习包之间关系，而不只是独立包。

### 7. 重训 Header、Payload 和 Session

```bash
nohup bash iec104_native/scripts/train_sherlock_gen_v2.sh \
  > iec104_native/peft/train_v2.log 2>&1 &
```

训练前必须先完成数据规模检查和时间轮廓字段补齐。

### 8. 完整评估

必须同时检查：

1. **包级合法率**；
2. **五元组多样性**；
3. **ASDU TypeID 准确率**；
4. **会话序号合法率**；
5. **Wireshark/IEC-104 可识别率**；
6. **TCP Seq/Ack 连续性**；
7. **STARTDT 完整率**；
8. **Malformed 帧数量**；
9. **统计分布相似度**（五元组、帧类型、TypeID、ASDU 长度、方向、时间）。

preserve 与 repair 两套结果必须分开报告。

### 9. 最终生成双向流 PCAP

最终 PCAP 必须满足：

- TCP 三次握手、四次挥手；
- TCP Seq/Ack 连续；
- STARTDT act/con 正确；
- I/S/U 帧结构正确；
- I 帧 N(S) 严格连续；
- S 帧 N(R) 与实际接收进度一致；
- 无 `[Malformed Packet]`；
- Wireshark 无 `<ERR>`；
- 时间和会话间隔接近 Sherlock，而不是固定模板。

---

## 4.0 2026-11-15 P0 修复补充

### 4.0.1 架构决策：取消 Session PEFT

- 已正式决定**不训练 Session PEFT**；
- 会话级能力改由确定性 `iec104_native/session_planner.py` 提供；
- 计划文档：`docs/SHERLOCK_IEC104_NO_SESSION_PEFT_PLAN.md`；
- 正式 v3 数据集：`iec104_native/data_sherlock_gen_v3/`；
- v3 验证：44 个独立连接实例、session id overlap=0、9 个 JSONL 文件均有 SHA256；
- `train_sherlock_gen_v2.sh` 已移除 Session PEFT 训练步骤，只训练 Header/Payload PEFT；
- 新增 `iec104_generation/session_plan.py`，Session Plan 禁止包含最终序号、ASDU hex 和 TCP 序号；
- Planner v1 支持 `bootstrap/markov/hybrid`，相同 seed 可复现；
- 本轮 Planner 验证：35 个 train 模板，20 条计划共 189314 个事件，86283 组请求/S 帧关联。

### 4.0.2 Time Sampler 与确定性组流

- `iec104_native/time_sampler.py` 已实现 `synthetic/sherlock/replay`；
- 从 v3 train 连接恢复 334113 个时间观测和 35 条可重放时间轴；
- `iec104_native/scripts/build_planner_flow.py` 已打通 Planner → TimeSampler → 状态机 → TCP Builder → PCAP；
- 当前使用确定性 Header/TypeID 13 provider 作为无模型基线，后续可替换为 Header/Payload PEFT provider；
- 2 条会话验证：21763 个事件、21779 个包、0 个静默拒绝；
- 本轮完整回归：480 passed。

### 4.0.3 P0 修复补充

- `iec104_generation/protocol_state.py` 已改为双向状态机，每方向维护
  `send_ns/receive_expected_ns/last_advertised_nr`；
- STARTDT act 进入 `STARTDT_ACT_SENT`，收到 con 后才进入 `STARTED`；
- `iec104_native/scripts/assemble_sherlock_flow.py` 已接入统一状态机，
  并记录 STARTDT 插入来源与逐字段 repair 动作；
- preserve 阶段无法解析的模型记录写入 `rejected_records`，不再静默丢弃；
- `build_sherlock_generation_dataset_v2.py` 已改为连接实例级切分，
  Session 目标只含方向、帧类型、TypeID 和时间，不再拥有最终序号或 ASDU；
- 新构建器临时验证结果：44 个独立连接实例、418097 事件、session id overlap=0；
- 正式 `data_sherlock_gen_v2` 尚未覆盖，重建前建议输出到 `data_sherlock_gen_v3`；
- 详细记录见 `docs/SHERLOCK_IEC104_P0_FIX_REPORT.md`。

## 四、已完成的协议修复

组流器：`iec104_native/scripts/assemble_sherlock_flow.py`

已经实现：

- TCP 三次握手、Seq/Ack、四次挥手；
- I/S/U 帧分别计算 LL；
- S/U 帧禁止携带 ASDU；
- 帧级硬校验，非法帧不进入 PCAP；
- 只有通过校验的 I 帧才推进 N(S)；
- 每条连接、每个方向维护 `next_ns` 和 `expected_nr`；
- 收到对端有效 I 帧后推进本端 N(R)；
- repair 版自动插入 STARTDT act/con；
- 正确 U 帧编码：
  - `STARTDT act = 68 04 07 00 00 00`
  - `STARTDT con = 68 04 0B 00 00 00`
- `--suppress-duplicate-supervisory` 合并 N(R) 未变化的重复 S 帧；
- `--output-both` 同时输出 preserve/repair。

当前修复版验证结果：

- 17 条双向会话；
- 210 包；
- TCP Seq 连续性问题 = 0；
- IEC-104 结构违规 = 0；
- I 帧 N(S) 跳号 = 0；
- STARTDT 会话 = 17/17；
- 重复 S(N(R)) = 0；
- 修复后序号合法会话 = 17/17；
- 49 个缺 ASDU 的 I 帧被拒绝，不进入 PCAP。

当前 PCAP：

```text
iec104_native/output/sherlock_gen_final/sherlock_flow_final.pcap
```

---

## 五、当前最重要的未完成问题：统计保真

当前时间戳是固定模板：

- 会话起点：`base_timestamp + session_index * 10.0`；
- 双向流相隔 1ms；
- 流内包间隔固定；
- 全局跨度 160 秒；
- 所有会话几乎从整数秒开始。

Sherlock 原始统计：

- 32 条双向会话；
- 会话开始时间跨度约 8.98 秒；
- 相邻会话开始间隔 min/median/max 约为 `0.0059 / 0.0927 / 6.3391` 秒。

因此当前 PCAP 是**协议正确性验证版**，不是统计保真版。

### 必须新增的工作

1. 扩展 v2 数据集，按来源 PCAP 保存：
   - 会话相对起点；
   - 每包相对时间偏移；
   - 会话持续时间；
   - 包间隔；
   - 来源文件标识。
2. 组流器增加时间模式：
   - `synthetic`：当前固定模板，仅用于调试；
   - `sherlock`：从真实经验分布采样，默认最终模式；
   - `replay`：严格使用原始 PCAP 时间戳，用于对照。
3. `sherlock` 模式应分别按来源 PCAP 统计经验分布，避免混合不同 PCAP 的绝对时间基准。
4. 会话开始间隔、包间隔和持续时间都应来自经验分布；TCP 握手/握手和 STARTDT 的间隔使用真实 RTT/控制帧间隔范围。
5. 最终比较生成与 Sherlock 的分布距离，不只比较合法率。

---

## 六、已完成的其他工作

1. 下载并解包 Sherlock `01-Basic` 四个 train PCAP。
2. 修复 transformers 4.57 兼容层 `position_ids` 冻结问题，旧评估从 0% 恢复到 100%。
3. 修复 PEFT 权重 `model.safetensors` / `pytorch_model.bin` 兼容。
4. v1 数据集：`iec104_native/data_sherlock_gen`（固定 instruction、随机包切分），仅保留作对照。
5. v2 数据集：`iec104_native/data_sherlock_gen_v2`（会话切分、条件化 instruction、联合目标、Session 样本）。
6. v2 数据构建器：`iec104_native/scripts/build_sherlock_generation_dataset_v2.py`。
7. v2 训练脚本：`iec104_native/scripts/train_sherlock_gen_v2.sh`。

---

## 七、关键文件

```text
# 数据构建
iec104_native/scripts/build_sherlock_generation_dataset.py
iec104_native/scripts/build_sherlock_generation_dataset_v2.py

# 训练
iec104_native/scripts/train_sherlock_gen.sh
iec104_native/scripts/train_sherlock_gen_v2.sh
iec104_native/scripts/train_native.py

# 评估与组流
iec104_native/scripts/eval_sherlock_generation.py
iec104_native/scripts/assemble_sherlock_flow.py

# 协议与 TCP
iec104_generation/apdu_encoder.py
iec104_generation/protocol_state.py
iec104_generation/tcp_flow_builder.py
iec104_generation/trafficllm_backend.py

# 数据与输出
iec104_native/data_sherlock_gen/
iec104_native/data_sherlock_gen_v2/
iec104_native/peft/
iec104_native/output/sherlock_gen_final/
```

---

## 八、注意事项

1. 不覆盖旧基线权重。
2. 不回退 `trafficllm_backend.py` 中 `position_ids` 递增兼容修复。
3. 不将 S/U 帧送入 Payload PEFT。
4. 不允许 I 帧缺 ASDU。
5. 不允许 S/U 帧携带 ASDU。
6. 不允许随机包级切分。
7. 不只报告 repair 结果，必须同时报告模型原始 preserve 结果。
8. 不把固定时间模板当成最终结果。
9. 不只检查 APDU 能否解析，还要检查 TCP、STARTDT、序号、TypeID 和统计分布。
10. 每轮结束更新本文件的已完成状态和下一步计划，避免总体任务遗漏。

---

## 九、建议的下一步执行顺序

1. 扩展 v2 数据集：加入来源 PCAP、相对时间轮廓和经验分布；
2. 检查并扩充 Session 训练样本量；
3. 实现 `sherlock` 时间采样模式；
4. 启动 v2 三个 PEFT 训练；
5. 扩展评估脚本，增加多样性、TypeID、会话序号、Wireshark 和统计相似度指标；
6. 用新权重生成 preserve/repair 两版双向流；
7. 用真实时间分布生成最终 PCAP；
8. Wireshark 人工抽检并与 Sherlock 分布对比。
