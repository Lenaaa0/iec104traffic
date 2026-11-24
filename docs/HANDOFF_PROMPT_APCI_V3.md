# IEC-104 APCI 头生成 v3 —— 会话交接 Prompt

> 复制下面 `=== 交接 PROMPT 开始 ===` 到 `=== 交接 PROMPT 结束 ===` 之间的全部内容，
> 作为新会话的第一条消息即可。

=== 交接 PROMPT 开始 ===

我要继续做 **IEC-104 攻击流量生成**项目（TrafficLLM 方向）。
请先读这几份文档建立上下文（**按顺序**）：

1. `docs/IEC104_APCI_HEADER_GENERATION_PLAN.md` —— **主文档**。重点看
   §0 快速上手表 → §1 架构目标 → §2（v1/v2 为什么失败，别重走老路）→
   §3 责任划分 → §7.5（**实测结果**）→ §9（**20 个坑，别重复踩**）
2. `PROJECT_STATE.md` 顶部「最新进展」节
3. `PROJECT_MASTER.md` §0「两条并行的生成路径」
4. `DECISION_LOG.md` 末尾 5 条 v3 决策（2026-11-11）

工作目录：`/root/autodl-tmp/users/zln/workspace/trafficLLM`

---

## 一、项目背景与两条路径

本项目让 LLM（ChatGLM2-6B + p-tuning v2）生成 IEC-104 流量。
目前有**两条并行**路径，结论需**并列报告，不可互相替代**：

| | **路径 A（主架构，既有）** | **路径 B（v3，本轮，已跑通）** |
|---|---|---|
| 形式 | 结构化事件 JSON → 确定性编码器 → 字节 | **LLM 直接生成 6 字节 APCI 头** → 拼接器 → 字节 |
| 模型产出 | 业务语义（TypeID/IOA/值/时序） | 协议头的低熵字段（0x68 / 帧类型 / U 功能码 / TEST 位） |
| 规则补齐 | 全部协议字段（长度/序号/校验和） | **APCI 长度字段、n_s/n_r、ASDU 全部** |
| 状态 | 长期演进中 | ✅ **已跑通，指标全绿** |

**路径 B 是验证性工作**：证明「LLM 能直接生成协议头的线路字节」，
**不是**替代路径 A。论文中必须诚实标注模型贡献的字节数占比。

---

## 二、v3 架构（已完成部分）

### 责任划分

```
模型（ChatGLM2 + p-tuning v2）
  输入: 自然语言指令（IEC-104 场景类别）
  输出: 6 字节 APCI 头 = 68 | LL | C0 C1 C2 C3
                          │    └─ 控制域：帧类型(bit0-1) + U功能码(bit2-7) + TEST(bit15)
                          └─ 长度字段（模型侧占位，实际由规则回填）
        ↓
规则层
  ① 随机 ASDU（按 TypeID 的合法值域生成，结构合法、语义不保证）
  ② 长度字段回填: LL = 4 + len(ASDU)
  ③ n_s/n_r 占位 0
        ↓
拼接器 (iec104_native/apdu_assembler.py)
  APCI(6B) + ASDU(NB) → 完整 APDU
        ↓
组流阶段 (iec104_generation/protocol_state.py)
  覆盖 n_s/n_r 占位（ProtocolState 推进序号）
        ↓
scapy: Ether/IP/TCP → PCAP      ← 这一步还没做（见待完成 P0-1）
```

### 为什么长度字段和 n_s/n_r 由规则负责

- **长度字段**是 ASDU 长度的函数（纯算术）：`length = 4 + len(ASDU)`。
  让模型在生成字节的同时做乘法算术（VSQ 置位时 ASDU 长度 = 头 + 对象数 × 元素宽度）
  不现实。
- **n_s/n_r** 是**会话级流状态**，单报文层面无法确定。

**与原始 TrafficLLM 同构**：原方案 `tutorials/generation.py::build_header()` 里
IP 长度由 scapy 重算、TCP seq/ack 由 scapy 填 —— 本方案是同一做法，
只是 scapy 不认识 IEC-104，所以 APCI 这层要自己写（拼接器）。

### 实测结果（2026-11-11，均为实测非估算）

**训练**（`iec104_native/peft/native_v3/`，8000 步 / 4h03m）：

| | v3 | v1（对照，同配置） |
|---|---|---|
| step 1000 loss | **0.0193** | 0.3261 |
| final loss | **0.0161** | ~0.25（卡住） |
| 平均 train_loss | **0.0246** | ~0.26 |

**评估**（test 200 样本，GPU，fp16，贪心解码，`max_new_tokens=128`）：

| checkpoint | apci_valid_rate | apdu_parseable_rate | first_byte_68_rate |
|---|---|---|---|
| 2000 | **1.0** | 1.0 | 1.0 |
| 4000 | **1.0** | 1.0 | 1.0 |
| 6000 | **1.0** | 1.0 | 1.0 |
| 8000 | **1.0** | 1.0 | 1.0 |

**硬指标**：`apci_valid_rate ≥ 0.95`（首字节 == 0x68 且长度字段 ∈ [4,253]）
—— 这是「能被 IEC-104 解析器识别」的最小充分条件。
v1/v2 实测是 **0.00**。

**组流验证**（`iec104_native/output/flow_assembly_verify.json`）：
`apdu_parseable_rate = 1.0`，N(S) 严格连续 0→80（81 个 I 帧），`ns_monotonic = True`。

**语料覆盖**（`iec104_native/data_v3/`，20000 条，16000/2000/2000，
自检 20000/20000 可解析）：

```
frame_type:     {I: 9559, S: 2416, U: 4025}
apci_length:    {0x04: 6441, 0x0e: 4437, 0x10: 3426, 0x12: 1696}
typeid (11/11): {1,3,9,11,13,15,45,46,48,49,100} 各 ~870 条
u_function(6/6):{1,2,4,8,16,32} 各 ~650 条
categories(11): 各 ~1050 条
asdu_len:       10-14
```

对比 v2：TypeID 10→**11/11**、U 功能码部分→**6/6**、帧类型 U 8%→**25%**、
COT 3 种→**0..63 全域**、CA 1..8→**1..65535**。

---

## 三、关键结论（v1/v2 为什么失败 —— 不要重走老路）

v1/v2 让模型生成**完整 APDU**，实测 `apci_valid_rate = 0.0`。
三个叠加根因：

1. **v1 语料的 ctrl/n_s/n_r/ioa 是纯随机数**（逐字节熵 135~254 distinct），
   模型学不会 → 退化成输出 `0x00` 刷屏。
2. **输出被 `max_new_tokens` 截断**：90/100 打满 384 token；
   参考输出里 `raw:` 的中位位置是第 223 字符 —— 前面学不会的高熵字段
   把 token 预算耗尽，`raw:` 根本没机会输出。
3. **`apci_present_rate` 过于宽松**：只看字节流里**任何位置**有 0x68，
   且 `extract_hex()` 找不到 `raw:` 时会回退提取全部十六进制字符
   （把 `0x00` 刷屏也提取进来）→ 指标虚高，掩盖真实失败。

**v3 把模型任务收缩到 APCI 头**（低熵枚举字段，可学）后，
loss 低一个数量级，`apci_valid_rate` 从 0.00 → 1.00。

---

## 四、已完成清单

**新增文件**

| 文件 | 作用 |
|---|---|
| `docs/IEC104_APCI_HEADER_GENERATION_PLAN.md` | **主文档**（含实测结果 + 20 个坑） |
| `iec104_native/corpus_builder_v3.py` | v3 语料生成（含随机 ASDU 生成器） |
| `iec104_native/apdu_assembler.py` | 拼接器：长度回填 + ASDU 拼接 + 帧类型校正 + n_s/n_r 覆盖 |
| `iec104_native/scripts/build_dataset_v3.py` | 数据集构建（`--n 20000`） |
| `iec104_native/scripts/eval_apci_header.py` | v3 评估（走完整拼接链路） |
| `iec104_native/scripts/rescore_apci.py` | **离线重打分**已有评估产物（纯 CPU，不重跑推理） |
| `iec104_native/scripts/verify_flow_assembly.py` | 组流验证（N(S) 连续性 + 全量可解析） |

**数据与产物**：`iec104_native/data_v3/`、`iec104_native/peft/native_v3/`、
`iec104_native/output/eval_v3_ckpt{2000,4000,6000,8000}.json`、
`iec104_native/output/flow_assembly_verify.json`

**已修改**：`iec104_native/metrics.py`（新增 `apci_valid_rate`）

**已更新文档**：`PROJECT_STATE.md`、`PROJECT_MASTER.md`、`DECISION_LOG.md`

**隔离原则**：`iec104_generation/`、`dual-stage-tuning/`、`models/`、`datasets/`
**零修改**；全部新代码在 `iec104_native/`。

---

## 五、待完成（建议顺序）

### P0-1：生成 PCAP 产物 ← **建议先做这个**

现在只到 APDU 字节，还没到「可被识别为 IEC-104 流量」的最终形态。

已有现成模块：`iec104_generation/tcp_flow_builder.py` 的 `TcpFlowBuilder`，API：

```python
TcpFlowBuilder(client, server, client_isn, server_isn, base_timestamp,
               mac_client, mac_server)
    .handshake(rtt=0.001)
    .send_data(direction, payload: bytes, delay=0.0, flags='PA')
    .send_ack(direction, delay=0.0)
    .teardown(rtt=0.001)
```

要做的事：把 v3 生成的 APDU 组成**双向 TCP 会话**（控制站 ↔ 被控站），
再写 PCAP。要点：
- **双向**：控制站发 I 帧（带 ASDU），被控站回 S 帧确认；
- **U 帧握手**：先 STARTDT act/con 才能发 I 帧
  （`ProtocolState` 会抛 `ProtocolStateError` —— 这是协议正确性，不是 bug）；
- N(S)/N(R) 必须按方向分别推进（`ProtocolState.tx` / `ProtocolState.rx`）；
- 验收：PCAP 里的 APDU 能被 `parse_apdu` 全量解析，且 N(S)/N(R) 连续正确。

### P0-2：补「模型贡献字节数占比」表

论文诚实性要求。当前 v3 里：

| 层 | 谁生成 | 字节数 |
|---|---|---|
| APCI 头 | **模型**（0x68 + 帧类型 + U 功能码 + TEST） | 6 字节中约 1–3 字节有效语义 |
| APCI 长度字段 | 规则回填 | 1 字节 |
| APCI n_s/n_r | 占位，组流覆盖 | 4 字节 |
| ASDU | 规则随机 | 10–14 字节 |
| IP/TCP 头 | scapy | 40 字节 |

报告时**必须**同时给出这个占比，不能只报 `apci_valid_rate = 1.0`
就宣称「LLM 生成了 IEC-104 流量」。

### P1：其他

- **采样生成**：论文用 top-p=0.7 / temp=0.9，当前评估是**贪心解码**
  （`--do_sample` 已支持，需在 `eval_apci_header.py` 传参）。
- **改 `encode_asdu()` 支持多对象**：现在 ASDU 长度只有 10/12/14 三种
  （`_encode_element` 只编码一个元素，`num_objects` 只写进 VSQ）。
  改它会**打破「零修改既有文件」的隔离原则**，需单独决策。
  注意：长度字段由规则回填，所以这个限制**不影响当前验收**。
- **与 v1/v2 做消融对比**：可引用 `docs/IEC104_NATIVE_GENERATION_APPROACH.md`。

### 已知局限（如实报告，不要隐藏）

1. 语料是**合成的**，仓库内无任何真实 IEC-104 pcap
   （`datasets/` 下是 USTC-TFC/CSIC/DohBRW 等，不含 IEC-104）。
2. ASDU 语义随机，不保证业务合理性（本阶段目标只看协议识别）。
3. ASDU 长度只有 10/12/14（见上方 P1）。
4. 尚未验证采样生成下的指标（当前全是贪心解码结果）。

---

## 六、硬性约束（务必遵守）

1. **训练与评估必须串行** —— 训练占 ~19 GB 显存，评估需 ~12 GB，
   32.6 GB 装不下两者。并发会把训练从 1.8 s/it 拖到 3.3 s/it。
2. **`from_pretrained` 会自动把模型放上 GPU** —— 即使传 `--device cpu`
   也会占 12.6 GB。修法：`device_map=None, low_cpu_mem_usage=False`。
3. **评估产物必须存档原始生成结果**（`samples[].prediction`），
   这样改判定逻辑时能用 `rescore_apci.py` 离线重打分，零 GPU 成本。
4. **字段提取优先级由实测决定**：v3 里 `iec104.apci: 0x68 0xLL`
   字段 200/200 全对，而 `raw:` 字段 153/200 被省略、其余多残缺。
   取错优先级会让 `apci_valid_rate` 从 1.0 掉到 0.835。
5. **帧类型与长度字段矛盾时以长度字段为准**：
   `length == 4` → S/U 帧（无 ASDU）；`length >= 10` → I 帧（带 ASDU）。
6. **prefix encoder 未初始化会导致 NaN** —— 训练日志里出现
   `prefix encoder 参数状态异常，已重置` 是**正常**的（`prefix_init.py` 兜底）。
7. **不要用 `apci_present_rate` 做验收** —— 它过于宽松。要用 `apci_valid_rate`。
8. **新代码一律放 `iec104_native/`**，不改 `iec104_generation/`。
9. **改任何东西后更新文档**：主文档 §7.5（实测结果）+ `DECISION_LOG.md`。

---

## 七、常用命令

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

# 构建语料
python3 iec104_native/scripts/build_dataset_v3.py --n 20000

# 训练（~4 小时，8000 步）
python3 iec104_native/scripts/train_native.py \
    --do_train \
    --train_file iec104_native/data_v3/train.jsonl \
    --validation_file iec104_native/data_v3/validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir iec104_native/peft/native_v3 --overwrite_output_dir \
    --max_source_length 256 --max_target_length 128 --val_max_target_length 128 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 2 --logging_steps 50 --save_steps 1000 \
    --learning_rate 2e-2 --pre_seq_len 128 --fp16

# 评估（~4.5 分钟 / 200 样本，GPU）
python3 iec104_native/scripts/eval_apci_header.py \
    --peft_checkpoint iec104_native/peft/native_v3/checkpoint-8000 \
    --test_file iec104_native/data_v3/test.jsonl \
    --n 200 --device cuda --dtype float16 \
    --out iec104_native/output/eval_v3_ckpt8000.json

# 离线重打分（秒级，纯 CPU）
python3 iec104_native/scripts/rescore_apci.py

# 组流验证（秒级）
python3 iec104_native/scripts/verify_flow_assembly.py
```

**环境**：RTX 5090（32.6 GB）、CUDA、transformers 4.57、Python 3.12。
注意本机另有一个他人进程（pid 122089）常驻占 1.5 GB 显存，属正常。

---

## 八、我希望你现在做什么

**先读上面列的四份文档**，然后：

1. 用自己的话复述一遍 v3 的责任划分（谁生成什么）和当前实测结果，
   确认理解一致；
2. 指出你认为 P0-1（PCAP 生成）里最容易出问题的地方；
3. 等我确认后再动手 —— 或者如果你认为有更该先做的事，直接说理由。

**注意**：不要重跑训练（结果已验证，产物都在）。
不要改动 `iec104_generation/` 下的任何文件。
改动前先说明打算怎么改。

=== 交接 PROMPT 结束 ===

---

## 附：交接时的一句话总结

> v3 架构把模型任务收缩到「生成 6 字节 APCI 头」，ASDU 规则随机、
> 长度字段拼接器回填、n_s/n_r 占位后组流覆盖。
> 实测 `apci_valid_rate = 1.0`（v1/v2 为 0.00），final loss 0.0161（v1 为 0.25）。
> 主文档 `docs/IEC104_APCI_HEADER_GENERATION_PLAN.md`，
> 下一步是接 `tcp_flow_builder.py` 出 PCAP，并补论文所需的「模型贡献字节数占比」表。
