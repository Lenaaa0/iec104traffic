# Sherlock IEC-104：P0 修复实施记录（阶段 1）

> 日期：2026-11-15  
> 状态：P0 代码修复和验证已完成；尚未启动训练；尚未覆盖正式 v2 数据集。

## 1. 已完成工作

### 1.1 Session 字段职责分离

修改 `iec104_native/scripts/build_sherlock_generation_dataset_v2.py`：

- Session 目标改为连接级**事件计划**；
- 每个事件只包含：
  - `direction`
  - `frame_type`
  - I 帧的 `type_id`
  - `relative_session_time`
  - `interarrival`
- Session 目标不再包含：
  - 最终 N(S)/N(R)
  - ASDU hex
  - TCP Seq/Ack
- Header 继续保留五元组和原始 APCI 候选；
- Payload 继续负责 TypeID 条件下的 ASDU。

### 1.2 来源、连接实例和时间追踪

数据构建器现在为每个事件保存：

- `source_pcap_id`
- `session_id`
- `flow_id`
- `packet_index`
- `event_index`
- `timestamp`
- `relative_session_time`
- `interarrival`

连接实例键包含来源 PCAP 和双向五元组。对来源内长时间空档额外切分连接实例。

数据先按完整连接实例切 train/validation/test，再在各自集合内部生成窗口。新增：

- `session_manifest.json`
- `manifest.json` 中独立会话数与窗口数分开统计
- session id 跨集合交集检查

### 1.3 双向 IEC-104 状态机

重构 `iec104_generation/protocol_state.py`：

- `client/server` 双向独立状态；
- 每方向维护：
  - `send_ns`
  - `receive_expected_ns`
  - `last_advertised_nr`
- 状态转换：
  - `STOPPED`
  - `STARTDT_ACT_SENT`
  - `STARTED`
  - `STOPDT_ACT_SENT`
  - `STOPPED`
- STARTDT act 不再直接启用业务数据；收到 con 后才进入 `STARTED`。
- N(S)/N(R) 均按 32768 回绕。

同步更新：

- `iec104_generation/event_generator.py`
- `iec104_native/flow_assembler_v3.py`

### 1.4 组流器和 repair 审计

重写 `iec104_native/scripts/assemble_sherlock_flow.py`：

- repair 模式由统一双向状态机生成最终 N(S)/N(R)；
- N(R) 单调性改为模 32768 判断；
- 先扫描已有 STARTDT act/con，已有则不重复插入；
- 缺少 act/con 时才插入，并记录 `startdt_source`；
- 每次修复记录：
  - `packet_id`
  - `field`
  - `original_value`
  - `repaired_value`
  - `reason`
- 初始无法解析的模型记录不再静默丢弃，原始记录和原因写入 `rejected_records`；
- preserve/repair 报告均包含失败记录和修复记录。

### 1.5 严格评估口径

修改 `iec104_native/scripts/eval_sherlock_generation.py`：

- 将“可宽松解析”与“严格合法”分开；
- 保留 frame type 2 为保留类型并明确计数，不再混入合法率；
- 新增：
  - `strict_frame_type_rate`
  - `strict_apdu_valid_rate`
  - `reserved_frame_type_count`
- 原字段 `apci_valid_rate` / `apdu_valid_rate` 改名为 `apci_parseable_rate` / `apdu_parseable_rate`，避免误解。

### 1.6 训练脚本验证参数

修改 `iec104_native/scripts/train_sherlock_gen_v2.sh`：

- 显式开启 `--do_eval`；
- 显式设置 `--eval_strategy steps`；
- 启用 `--load_best_model_at_end`；
- 限制保留 checkpoint 数量；
- Session 描述改为“事件计划，不拥有最终序号”。

脚本仍不会自动启动，本轮未执行。

---

## 2. 实验结果

### 2.1 单元测试

新增：

- `iec104_generation/tests/test_p0_iec104_protocol.py`
- `iec104_generation/tests/test_p0_flow_assembler.py`
- `iec104_generation/tests/test_p0_session_schema.py`

结果：

```text
P0 定向测试：16 passed
完整 iec104_generation 测试：467 passed, 2 warnings
```

### 2.2 新数据构建器临时目录验证

在 `/tmp/iec104_audit/data_v3` 重建，未覆盖正式数据集：

| Split | 独立连接实例 | Session 窗口 | Header | Payload |
|---|---:|---:|---:|---:|
| train | 35 | 41743 | 334113 | 183101 |
| validation | 4 | 4736 | 37908 | 20650 |
| test | 5 | 5756 | 46076 | 24504 |

总计：

- 独立连接实例：44
- 来源 PCAP：4
- 事件数：418097
- session id 跨集合交集：0

Session schema 检查：

- `n_s` 违规字段：0
- `n_r` 违规字段：0
- ASDU 违规字段：0
- 窗口长度：9–16 个事件

注意：窗口数大幅增加，但独立连接实例仍只有 44，不能把 41743 个窗口描述为 41743 条独立会话。

### 2.3 新组流器使用旧样本验证

仅写入 `/tmp/iec104_audit`，未覆盖旧 PCAP。

repair：

```text
sessions_total: 17
model_sequence_valid_sessions: 0
repaired_sequence_valid_sessions: 17
startdt_sessions: 17
pcap_packets: 287
rejected_frames: 49
repair_actions: 234
```

preserve：

```text
sessions_total: 17
model_sequence_valid_sessions: 0
startdt_sessions: 0
pcap_packets: 253
rejected_frames: 49
repair_actions: 0
```

回读 repair PCAP：

- 34 个方向流；
- 每条会话一个 `680407000000`；
- 每条会话一个 `68040b000000`；
- act 方向为 client -> server；
- con 方向为 server -> client；
- 无重复 STARTDT。

### 2.4 原始来源连接边界复核

四个来源 PCAP 均未捕获 TCP SYN，无法直接用 SYN 划分连接实例。当前按双向五元组加来源 PCAP识别，获得 44 个连接实例。该结果与“88 个单向流 / 2 = 44”一致。

---

## 3. 本轮执行结果（2026-11-15）

### 3.1 计划文档

已新增 `docs/SHERLOCK_IEC104_NO_SESSION_PEFT_PLAN.md`，记录取消 Session PEFT 的决策依据、模块职责、阶段 0–8、里程碑和本轮验收底线。

### 3.2 正式 v3 数据集

已在 `iec104_native/data_sherlock_gen_v3/` 落地，旧 `data_sherlock_gen_v2` 未修改：

| Split | 独立连接实例 | Session 窗口 | Header | Payload |
|---|---:|---:|---:|---:|
| train | 35 | 41743 | 334113 | 183101 |
| validation | 4 | 4736 | 37908 | 20650 |
| test | 5 | 5756 | 46076 | 24504 |

- 独立连接实例：44；
- session ID overlap：0；
- 9 个 JSONL 文件均已记录 SHA256 和行数；
- `manifest.json` 已包含 `file_integrity`。

### 3.3 Session Planner v1

新增：

- `iec104_generation/session_plan.py`；
- `iec104_native/session_planner.py`；
- `iec104_generation/tests/test_session_planner.py`。

Planner 支持 `bootstrap/markov/hybrid`，只从 train 连接恢复模板；相同 seed 可复现。Session Plan 禁止包含 N(S)、N(R)、ASDU hex、TCP Seq/Ack。

临时验证：

```text
templates: 35
generated_plans: 20
generated_events: 189314
I/S: 103027 / 86287
request_response_pairs: 86283
```

### 3.4 训练脚本

`iec104_native/scripts/train_sherlock_gen_v2.sh` 已移除 Session PEFT 步骤，默认数据改为 v3，只保留 Header/Payload 两个训练阶段。

### 3.5 验证

```text
本轮定向测试：22 passed
v3 integrity：sessions=44 overlap=0 files=9
脚本语法检查：通过
```

## 3.6 Time Sampler v1 与 Planner 组流闭环

新增：

- `iec104_native/time_sampler.py`；
- `iec104_native/scripts/build_planner_flow.py`；
- `iec104_generation/tests/test_time_sampler.py`；
- `iec104_generation/tests/test_planner_flow.py`。

Time Sampler 支持：

- `synthetic`：固定间隔，用于测试；
- `sherlock`：从 train 连接恢复 334113 个时间观测，按事件类别条件采样；
- `replay`：保留真实连接时间轴，可替换业务内容。

v3 Session 事件已补充 `time_class`：

- S 帧：response；
- U 帧：control；
- I 帧：periodic。

Planner 确定性组流链路已跑通：

```text
Planner -> TimeSampler -> ProtocolState -> APDU -> TCP Builder -> PCAP
```

2 条会话验证：

```text
sessions: 2
events: 21763
packets: 21779
startdt_inserted: 2
rejected_events: 0
```

PCAP 回读：

- 4 个方向流（2 条双向连接）；
- TCP Seq 各方向单调递增；
- IEC payload 21767 个；
- 无 Planner 事件被静默丢弃。

当前组流器使用确定性 Header/TypeID 13 Payload provider 作为无模型基线；后续只需替换这两个 provider 即可接入 Header/Payload PEFT，状态机仍保持最终序号唯一来源。

### 3.7 验证

```text
本轮定向测试：13 passed
完整回归测试：480 passed, 2 warnings
v3 integrity：sessions=44 overlap=0 files=9
```

## 4. 尚存问题

| 问题 | 风险 |
|---|---|
| 独立连接实例仅 44，Session 泛化能力仍然很弱 | 高 |
| 窗口数达到 41743，容易造成数据规模假象 | 高 |
| 原始 PCAP 未捕获 SYN，连接生命周期只能近似恢复 | 中 |
| 正式 `data_sherlock_gen_v2` 尚未用新构建器重建 | 中 |
| Session PEFT 尚无推理与组流入口 | 高 |
| 时间采样仍为固定模板，尚未实现 sherlock/replay | 高 |
| ASDU 尚未按 TypeID 完整验证 VSQ/COT/CA/IOA | 高 |
| 当前环境无 TShark，外部 dissector 验证未闭环 | 高 |
| 严格评估脚本的改动尚未用真实模型重新生成评估 | 中 |
| `eval_strategy` 参数名需在实际 transformers 版本启动时复核 | 中 |

---

## 5. 下一步任务

1. **重建正式 v2 数据集到新目录**，保留旧目录：
   - 建议输出 `iec104_native/data_sherlock_gen_v3`；
   - 不直接覆盖旧 `data_sherlock_gen_v2`。
2. **增加 Session 推理入口**：
   - 读取 Session 事件计划；
   - I 帧调用 Payload PEFT；
   - 将事件计划交给状态机和组流器。
3. **实现时间采样器**：
   - `synthetic`
   - `sherlock`
   - `replay`
4. **实现 TypeID 专用 ASDU 验证器**。
5. **准备 TShark 固定版本环境并做外部验证**。
6. 在上述工作完成前不启动正式训练。

---

## 6. 资产保护

| 资产 | 状态 |
|---|---|
| `iec104_native/peft/sherlock_header` | 未修改 |
| `iec104_native/peft/sherlock_payload` | 未修改 |
| `iec104_native/output/sherlock_gen_final/*` | 未修改 |
| `iec104_native/data_sherlock_gen_v2` | 未修改 |
| `iec104_native/peft/header_train.log` | 未修改 |
| `iec104_native/peft/payload_train.log` | 未修改 |
| `iec104_generation/trafficllm_backend.py` | 未修改 |

本轮新增的验证 PCAP 和数据仅位于 `/tmp/iec104_audit/`。
