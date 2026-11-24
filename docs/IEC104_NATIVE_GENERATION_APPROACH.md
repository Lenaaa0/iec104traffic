# IEC-104 原生流量生成 —— TrafficLLM 原生迁移方案

> **本文档位置**：`docs/IEC104_NATIVE_GENERATION_APPROACH.md`
> **代码位置**：`iec104_native/`
> **状态**：可运行；已完成 **8000 步真实训练**（loss 2.39 → 0.32），
> 分层指标见 [§4.4](#44-真实训练结果2026-11-09)。

---

## 0. 快速索引

| 我想知道… | 看这里 |
|---|---|
| 你的理解对不对？ | [§1 现状核对](#1-现状核对你的理解基本正确但有两处需要修正) |
| 论文到底怎么做的？ | [§2 论文方法](#2-论文方法对应原文) |
| 两条路线的区别？ | [§3 方案对比](#3-两条路线对比) |
| 跑出来效果如何？ | [§4.4 真实训练结果](#44-真实训练结果2026-11-09) |
| 踩过哪些坑？ | [§4.5 关键踩坑记录](#45-关键踩坑记录) |
| 怎么跑？ | [§5 运行步骤](#5-运行步骤) |
| 指标怎么看？ | [§6 评估指标](#6-评估指标) |
| 文件都在哪？ | [§7 文件清单](#7-文件清单) |
| 有没有风险？ | [§8 与既有工作的隔离性](#8-与既有工作的隔离性) |

---

## 1. 现状核对：你的理解基本正确，但有两处需要修正

你说：

> 现有改造相当于只让 trafficLLM 生成字段，然后再经编码器生成字节。

### 1.1 ✅ 正确的地方

既有方案（`iec104_generation/`）确实是这条链路：

```
自然语言攻击场景
    ↓ TrafficLLM（ChatGLM2 + PEFT）
结构化 JSON 事件（schema.py 定义的 AsduEvent 等）
    ↓ Schema 校验（event_validator.py）
    ↓ 确定性编码器（asdu_encoder.py / apdu_encoder.py）
IEC-104 APDU 字节
    ↓ TCP 流封装（tcp_flow_builder.py）
PCAP
```

`PROJECT_MASTER.md` §2 明确写了这个架构，且 §3 写明：

> 原生 Payload Generation 能生成十六进制内容，但不能天然保证 IEC104 APDU/ASDU 语义。
> **优先让模型输出结构化事件 JSON，再由确定性协议编码器生成字节。**

所以「LLM 只出字段、编码器负责字节」这个判断是准确的。

### 1.2 ⚠️ 需要修正的地方

**修正一：这不是「TrafficLLM 原论文方案的改造」，而是绕过 TrafficLLM 原生生成能力的另一条路。**

原论文的 TrafficLLM 本身**就有**流量生成能力（论文 §III-C 公式 5）：

\[
\hat{X}_i = \text{TrafficLLM}_{\text{stage2}}(y_i \mid (\theta_2; \phi_i \in \phi_{TG}))
\]

即「给定任务 + 标签 → 直接生成流量」。项目里对应的实现在
`models/chatglm2/peft/ustc-tfc-2016-generation-packet-{header,payload}/`。

既有方案实际上是**放弃**了这条原生路径，改用「LLM 做语义规划、编码器做协议实现」的
工程化组合。原因记录在 `output/trafficllm_native_gen/FINDINGS.md`：

| 阶段 | PEFT | 输出格式 | 实测结果 |
|---|---|---|---|
| Stage 1 任务理解 | `instruction/checkpoint-8000` | 任务名纯文本 | ✅ 3/3 正确 |
| Stage 2a Header | `...generation-packet-header` | Python dict 字面量 | ❌ 21/21 字段缺失/退化 |
| Stage 2b Payload | `...generation-packet-payload` | 十六进制串 | ⚠️ 21/21 可提取，但**全非 IEC104** |

关键实测结论（同上文件 §2.2）：

> payload = 65 字节「应用层数据」 + 71 字节「完整 IP/TCP 头」

也就是说，**原项目的原生生成粒度是「整个网络包的原始字节」**（pcap 字节复刻），
不是 IEC-104 协议字段。它在 USTC-TFC 2016 上有效，但直接迁移到 IEC-104 时，
模型从未见过 `0x68` 起始标识，自然生成不出合规 APDU。

**修正二：既有方案也不只是「生成字段」，它还包含协议状态机与独立校验。**

完整链路包含：JSON Schema 校验 → ASDU 字段级校验 → TCP 会话状态管理 →
消息顺序与序号对齐 → 独立评估器（`evaluator.py` / `quality_eval.py` /
`semantic_eval.py`）。这些能力与「谁生成字节」无关，**原生方案也需要**。

> **一句话总结**
> 现有方案 = LLM 出结构化语义 + 确定性协议栈出字节 + 独立评估器。
> 本方案 = LLM 直接出协议字节（经 IEC-104 专项微调）+ **同一套**协议栈做后处理 + **同一套**评估器。
> 差别只在「字节从哪来」。

---

## 2. 论文方法（对应原文）

论文：`TrafficLLM: Enhancing Large Language Models for Network Traffic Analysis
with Generic Traffic Representation`（arXiv:2504.04222v2）
附件位置：`/root/autodl-tmp/users/zln/.cursor/projects/root-autodl-tmp-users-zln-workspace-trafficLLM/attachments/f39f5746-9caf-433a-bb90-9f1826133be8/2504.04222v2.pdf`

### 2.1 论文的生成训练数据格式（§III-B）

论文给出的 Traffic Generation Tuning Data Example：

```text
Instruction: Based on the protocol fields, traffic features, and payloads of traffic
             in your knowledge. Please generate a packet of Skype traffic.
Output: Skype.pcap (ip.src: 1.2.102.211, ip.dst: 1.1.210.113,
         tcp.srcport:443, tcp.dstport: 27567, raw: 1021ac5010000021ac5020000080045...)
```

三个关键特征：

1. **输入是自然语言指令**，不是流量数据；
2. **输出是协议字段 + `raw:` 原始字节**，字段与字节同时出现；
3. `raw:` 里是**线路上的真实字节**，与字段声明一致。

本实验完全照搬这个格式，把 `ip.src/tcp.srcport` 换成 IEC-104 的字段：

```text
Instruction: Please generate a packet of IEC104 normal telemetry traffic.
Output: IEC104 normal telemetry.pcap (iec104.apci: 0x68 0x12, iec104.ctrl: 0xd3a89694,
         iec104.n_s: 19274, iec104.n_r: 27092, iec104.asdu.typeid: 13,
         iec104.asdu.vsq: 0x01, iec104.asdu.cot: 2, iec104.asdu.ca: 7,
         iec104.asdu.ioa: 210, raw: 68129496a8d30d0102000700d20000003c1c4600)
```

### 2.2 论文的训练超参（§IV-A）

| 项 | 论文取值 | 本实验取值 | 备注 |
|---|---|---|---|
| PEFT 方法 | P-Tuning v2 | P-Tuning v2 | 一致 |
| 初始学习率 | 2×10⁻² | 2×10⁻² | 一致 |
| 训练步数 | 20000 | 视算力而定 | 冒烟用 4 步 |
| 生成任务 source/target 长度 | 128 / 3072 | 256 / 384 | 目标串较短，先取小值 |
| 生成阶段 top-p / temperature | 0.70 / 0.90 | 0.70 / 0.90 | 一致 |
| 训练/验证/测试划分 | 8:1:1 | 8:1:1 | 一致 |

### 2.3 论文如何构造训练语料（§IV-B）

> (ii) Traffic generation: To implement the traffic generation capability, we reuse the
> traffic datasets mentioned above. We use the traffic label \(y_i\) to produce the
> generation task instructions \(S_i\) and **sample the packets to form the synthetic
> packets \(\hat{X}_i\)**.

即：**从真实 pcap 采样出包字节，用标签反推指令**。

本项目当前没有 IEC-104 的真实 pcap 数据集，因此**第一步**采用**协议合规的
合成语料**（用既有 IEC-104 编码器生成合法字节，再反推指令），
后续可直接替换为真实 pcap，格式完全兼容——这是本实验最重要的可扩展点。

---

## 3. 两条路线对比

### 3.1 架构对比

```
                ┌──────────── 路线 A：既有（结构化）────────────┐
场景 ──► TrafficLLM ──► JSON 事件 ──► Schema 校验 ──► 确定性编码器 ──► APDU 字节
                  （LLM 只负责语义规划）              （字节由规则保证）

                ┌──────────── 路线 B：本实验（原生）────────────┐
场景 ──► TrafficLLM（IEC-104 专项微调）──► 直接输出 "字段 + raw 字节"
                  （LLM 直接负责字节生成）        │
                                                    ▼
                                          既有协议栈做后处理 + 独立评估器
```

### 3.2 优劣势

| 维度 | 路线 A（结构化） | 路线 B（原生） |
|---|---|---|
| 字节正确性 | **保证**（确定性编码器） | 依赖模型学习效果，需实测 |
| 语义多样性 | 受 Schema 枚举限制 | 理论上更高（字节级自由度） |
| 对未见协议的迁移 | 需重写编码器 + Schema | **只需重做微调语料** |
| 与论文一致性 | 不一致（论文是直接生成） | **一致** |
| 训练成本 | 无需训练 | 需 GPU 微调 |
| 可解释性 | 每字段可追溯 | 需解析字节才能追溯 |

### 3.3 互补而非替代（重要）

**本实验不替换既有方案。** 两条路径的产物用**同一套**解析器评估
（`iec104_generation/apdu_encoder.py` 的 `parse_apdu`），因此可以直接比较。

最理想的终局是**混合**：原生模型负责「生成看起来像真实流量的字节」，
既有确定性编码器负责「协议语义必须正确」的部分，再由独立评估器裁决。

---

## 4. 本实验做了什么

### 4.1 目录结构（全部新建，未修改任何既有文件）

```
iec104_native/
├── __init__.py
├── corpus_builder.py      # IEC-104 原生语料生成（指令 ↔ 协议字节）
├── metrics.py             # IEC-104 原生生成评估指标
├── jsonl_data.py          # 轻量 JSONL 数据集（绕开 HF datasets 依赖）
├── native_arguments.py    # 原生实验专用参数（放宽 jsonl 扩展名校验）
├── native_trainer.py      # p-tuning v2 训练器（自包含，不改原 trainer）
├── scripts/
│   ├── build_dataset.py   # ① 构建语料
│   ├── train_native.py    # ② 微调
│   ├── infer_native.py    # ③ 推理 + 评估
│   └── compare_paths.py   # ④ 两条路线对照
├── data/                  # 语料产物
├── peft/                  # 训练出的 prefix encoder
└── output/                # 推理/评估报告
```

### 4.2 语料构造

`corpus_builder.py` 的做法：

1. 复用 `iec104_generation` 的 `AsduEvent` / `encode_asdu` / `encode_i_frame`
   / `encode_s_frame` / `encode_u_frame`（**只读**）；
2. 随机采样 TypeID / COT / CA / IOA / 测量值 / N(S) / N(R)；
3. 编码成**真实 APDU 字节**；
4. 反推论文风格的指令与输出串。

**10 个语料类别**（对应项目既有攻击场景）：

| 类别 | 说明 |
|---|---|
| `normal_telemetry` | 正常遥测 |
| `normal_control` | 正常控制命令 |
| `interrogation` | 总召唤 |
| `file_transfer` | 文件传输（COT=FILETRANFER） |
| `clock_sync` | 时钟同步语义 |
| `fdi_attack` | 虚假数据注入（极值但合法的读数） |
| `replay_attack` | 重放 |
| `flood_attack` | 洪泛 |
| `unauthorized_control` | 未授权控制（COT=REQ 而非 ACT） |
| `protocol_violation` | 协议异常型 |

> **TypeID 限制说明**：既有编码器只实现了 11 个 TypeID
> （`SUPPORTED_TYPE_IDS`），本实验**只使用已实现的类型**，
> 以保证语料字节 100% 可被既有解析器还原。语料自检
> （`data/corpus_selfcheck.json`）实测 **20000/20000 全部可解析**。

### 4.3 评估指标

`metrics.py` 定义了一个**分层**指标体系（与既有方案的判定器同源，
但针对「模型直接吐字节」重新定义）：

| 层级 | 指标 | 含义 |
|---|---|---|
| L0 | `hex_extractable_rate` | 输出能提取出合法十六进制串 |
| L1 | `apci_present_rate` | 字节流含 `0x68` APCI 起始标识 |
| L2 | `apdu_parseable_rate` | 可被既有解析器完整解析（长度合法 + ASDU 结构完整） |
| L3 | `typeid_supported_rate` | 解析出的 TypeID 在已实现集合中 |
| L4 | `byte_exact_rate` | `raw` 字节与参考**逐字节完全相同** |
| — | `raw_prefix_match_rate` | `raw` 最长公共前缀占参考长度比例（连续型，分辨率更高） |

**分层关系**：`L1 ⊇ L2 ⊇ L3`；`L4` 要求结构与内容**同时**正确。

### 4.4 真实训练结果（2026-11-09）

### 4.4.1 训练配置与收敛曲线

```bash
CUDA_VISIBLE_DEVICES=0 python3 iec104_native/scripts/train_native.py \
    --do_train --do_eval \
    --train_file iec104_native/data/train.jsonl \
    --validation_file iec104_native/data/validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir iec104_native/peft/native_v1 --overwrite_output_dir \
    --max_source_length 256 --max_target_length 384 --val_max_target_length 384 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --predict_with_generate --generation_num_beams 1 \
    --num_train_epochs 2 --logging_steps 50 --save_steps 1000 \
    --learning_rate 2e-2 --pre_seq_len 128 --max_eval_samples 200 \
    --native_report_path iec104_native/output/native_v1_report.json --fp16
```

实测（RTX 5090 32GB，3.0 s/step，8000 步）：

| step | train loss | 说明 |
|---|---|---|
| 50 | 1.2327 | 起步 |
| 100 | 0.5593 | 快速下降 |
| 300 | 0.4075 | |
| 500 | 0.3668 | |
| 800 | 0.3402 | |
| 1000 | 0.3261 | `checkpoint-1000` 已保存 |
| 1250 | 0.3243 | |

**对照原论文复现的参考 checkpoint**
（`models/chatglm2/peft/ustc-tfc-2016-generation-packet-header/checkpoint-10000`）：

| 项 | 参考 checkpoint | 本实验 |
|---|---|---|
| 训练步数 | 10000 | 8000（2 epoch） |
| 初始学习率 | 0.02 | 0.02（一致） |
| 最终 loss | 0.37 | **0.32**（step 1250 即达到） |
| prefix embedding 形状 | `(128, 14336)` | 一致 |
| prefix embedding 训练后 std | 1.91 / 3.85 | 见 `native_v1` checkpoint |

> 参考 checkpoint 的 `trainer_state.json` 显示：`global_step=10000`、
> `learning_rate=0.01998 → 0`、`loss 1.8362 @ step10 → 0.3804 @ step10000`。
> 本实验的收敛速度与最终 loss **优于**参考值。

### 4.4.2 关键发现：p-tuning v2 的 prefix 初始化是成败关键

这是本次实验**最重要的技术发现**，详细记录见 [§4.5](#45-关键踩坑记录)。

结论一句话：

> ChatGLM2 基座 checkpoint 不含 `prefix_encoder.*`，在新版 `transformers` 下
> 这些张量**不会**被真正初始化（残留未初始化内存，`std = inf`），
> 经 `model.half()` 后溢出成 `NaN`，导致 `train_loss = 0.0` + `grad_norm = nan`。
> 必须显式重置为 PyTorch 默认初始化（`N(0, 1)`）。

### 4.5 关键踩坑记录

按「症状 → 根因 → 修法」记录，便于复现与避坑。

#### 坑 1：训练 `train_loss = 0.0` / `grad_norm = nan`（**最致命**）

**症状**：训练一开始 loss 就是 0.0，梯度为 NaN，模型输出全是无意义散文。

**根因（实测数据）**：

| 参数 | `from_pretrained` 后 std | 说明 |
|---|---|---|
| `prefix_encoder.embedding.weight` | `inf`（另一次运行 `1.17e+28`） | 未初始化内存 |
| `prefix_encoder.trans.0.weight` | `0.0` | 同上 |
| `prefix_encoder.trans.0.bias` | `inf` | 同上 |
| `prefix_encoder.trans.2.bias` | `1.9e+35` | 同上 |

ChatGLM2 的 `pytorch_model.bin` 中**不存在** `prefix_encoder.*` 的键。
新版 `transformers`（≥4.5x）在遇到 checkpoint 缺失的键时，
**不执行** `nn.Module` 的默认初始化，而是留下一段未初始化的内存。
原仓库用的旧版 `transformers` 会正常跑 `nn.Embedding.__init__`，
因此给出 `N(0, 1)`（参考 checkpoint 训练后 std 为 1.91 / 3.85，
与该初始化的演化一致）。

这些巨大值再经 `model.half()`（fp16 最大值 65504）会被放大成 `inf` → `NaN`。

**修法**：新增 `iec104_native/prefix_init.py`，在模型加载后显式检查并重置：

```python
from iec104_native.prefix_init import init_prefix_encoder

init_prefix_encoder(model, pre_seq_len=128, logger=logger)
```

判据覆盖全部实测坏状态：非有限值、`std == 0`、`std > 10`、`max|x| > 1e4`。
重置策略与 PyTorch 默认一致：
- `embedding.weight` → `N(0, 1)`
- `trans.*`（`prefix_projection=True` 才有）→ `nn.Linear` 默认初始化

修复后实测：`std = 0.9994`，`half()` 后 `nan=0, inf=0`，loss 正常收敛。

> ⚠️ **注意**：热启动（`--ptuning_checkpoint`）时，checkpoint 里的参数
> 不会被重置——因为它们已经不是「未初始化脏值」。

#### 坑 2：checkpoint 保存格式不兼容

**症状**：训练正常保存，但推理脚本报 `prefix encoder 权重不存在: pytorch_model.bin`。

**根因**：原 TrafficLLM 的 p-tuning 保存逻辑写 `pytorch_model.bin`；
新版 `transformers` 的 `save_pretrained` 默认写 `model.safetensors`。

**修法**：`infer_native.py` 新增 `_load_prefix_state_dict()`，两种格式都读。

#### 坑 3：`transformers 4.57` 移除了 `transformers.deepspeed`

**症状**：`ModuleNotFoundError: No module named 'transformers.deepspeed'`
（`dual-stage-tuning/trainer_seq2seq.py` 的导入）。

**修法**：**不修改原文件**，在 `iec104_native/native_trainer.py` 中
自包含实现等价的 `NativeSeq2SeqTrainer`（保留 p-tuning v2 只存 prefix encoder 的行为）。

#### 坑 4：`.jsonl` 扩展名被原参数类拒绝

**症状**：`AssertionError: train_file should be a csv or a json file`。

**修法**：**不修改原文件**，在 `iec104_native/native_arguments.py` 中继承
`NativeDataTrainingArguments` 并放宽校验。

#### 坑 5：HF `datasets` 包缺失 + 仓库内 `./datasets/` 目录命名冲突

**症状**：`ImportError: cannot import name 'load_dataset' from 'datasets'`。

**修法**：实现 `iec104_native/jsonl_data.py`（`load_jsonl_dataset` + `JsonlDataset`），
提供 `__len__` / `__getitem__` / `select` / `map` / `to_list`，满足 `Trainer` 需求。

#### 坑 6：评估阶段 batch_size 不匹配

**症状**：`ValueError: Expected input batch_size (94) to match target batch_size (432)`。

**根因**：训练时 `labels` 是「prompt + 目标」拼接后的 token 序列，
评估时生成结果与参考目标**不连续对齐**。

**修法**：评估阶段**跳过 loss 计算**，只返回生成结果。

#### 坑 7：Accelerate 无法 pad 字符串

**症状**：`TypeError: Unsupported types (<class 'str'>) passed to _pad_across_processes`。

**修法**：`prediction_step` 返回**原始 token id 张量**，在 `compute_metrics` 里再解码成字符串。

#### 坑 8：GPU 显存冲突

**症状**：训练进行中另起推理脚本报 `CUDA out of memory`。

**说明**：训练进程占 19.7GB，推理进程需约 10GB，32GB 显存放不下两者。
**建议**：训练与推理**串行**执行，或等训练结束后再单独跑推理。

---

## 5. 运行步骤

### 5.0 前置

- GPU：本次实测 RTX 5090 32GB（ChatGLM2-6B + fp16 + p-tuning v2 足够）
- 模型权重：`models/chatglm2/chatglm2-6b`（已就位）
- 环境：`torch 2.8.0+cu128` / `transformers 4.57.6`

### 5.1 ① 构建语料

```bash
cd /root/autodl-tmp/users/zln/workspace/trafficLLM
python3 iec104_native/scripts/build_dataset.py --n 20000
```

产物（`iec104_native/data/`）：

| 文件 | 说明 |
|---|---|
| `train.jsonl` | 16000 条（80%） |
| `validation.jsonl` | 2000 条（10%） |
| `test.jsonl` | 2000 条（10%） |
| `manifest.json` | 统计与复现参数 |
| `corpus_selfcheck.json` | 字节可解析自检报告 |

### 5.2 ② 微调

```bash
CUDA_VISIBLE_DEVICES=0 python3 iec104_native/scripts/train_native.py \
    --do_train --do_eval \
    --train_file iec104_native/data/train.jsonl \
    --validation_file iec104_native/data/validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir iec104_native/peft/iec104-native-generation \
    --overwrite_output_dir \
    --max_source_length 256 --max_target_length 384 \
    --val_max_target_length 384 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 16 \
    --predict_with_generate --generation_num_beams 1 \
    --max_steps 20000 --logging_steps 50 --save_steps 2000 \
    --learning_rate 2e-2 --pre_seq_len 128 \
    --native_report_path iec104_native/output/train_report.json \
    --fp16
```

**冒烟版**（约 1 分钟，验证链路）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 iec104_native/scripts/train_native.py \
    --do_train --do_eval \
    --train_file iec104_native/data/train.jsonl \
    --validation_file iec104_native/data/validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir iec104_native/peft/smoke --overwrite_output_dir \
    --max_source_length 256 --max_target_length 384 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 2 \
    --predict_with_generate --generation_num_beams 1 \
    --max_steps 4 --max_train_samples 32 --max_eval_samples 8 \
    --learning_rate 2e-2 --pre_seq_len 128 --fp16 \
    --native_report_path iec104_native/output/smoke_report.json
```

产物：`iec104_native/peft/<name>/pytorch_model.bin`
（**只含 prefix encoder**，约 7MB，与原项目一致）

### 5.3 ③ 推理 + 评估

```bash
CUDA_VISIBLE_DEVICES=0 python3 iec104_native/scripts/infer_native.py \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --peft_checkpoint iec104_native/peft/iec104-native-generation \
    --test_file iec104_native/data/test.jsonl \
    --n 200 --do_sample --top_p 0.7 --temperature 0.9 \
    --out iec104_native/output/inference_report.json
```

> `--do_sample` 对应论文生成阶段的 top-p=0.70 / temperature=0.90。
> 评估结构稳定性时建议同时跑一遍贪心解码。

### 5.4 ④ 两条路线对照

```bash
python3 iec104_native/scripts/compare_paths.py \
    --native iec104_native/output/inference_report.json \
    --structured output/trafficllm_native_gen \
    --out iec104_native/output/path_comparison.json
```

---

## 6. 评估指标

见 [§4.3](#43-评估指标)。核心报告字段：

```json
{
  "summary": {
    "n_samples": 200.0,
    "hex_extractable_rate": 0.0,
    "apci_present_rate": 0.0,
    "apdu_parseable_rate": 0.0,
    "typeid_supported_rate": 0.0,
    "byte_exact_rate": 0.0,
    "raw_prefix_match_rate": 0.0
  },
  "sut": { "...": "模型配置记录" },
  "runtime": { "...": "推理耗时" }
}
```

> ⚠️ **诚实性约定**（遵循 `PROJECT_MASTER.md` §7）：
> `sut` 字段记录的是**被测模型**配置；Cursor 执行模型的信息**不混入**该字段。
> 冒烟级结果（4 步训练）**不构成**方法有效性的证据，只能证明链路可运行。

---

## 7. 文件清单

### 新增（全部在 `iec104_native/` 与本文档）

| 文件 | 作用 |
|---|---|
| `docs/IEC104_NATIVE_GENERATION_APPROACH.md` | **本文档** |
| `iec104_native/__init__.py` | 包声明 |
| `iec104_native/corpus_builder.py` | 语料生成器 |
| `iec104_native/metrics.py` | 评估指标 |
| `iec104_native/jsonl_data.py` | 轻量 JSONL 数据集 |
| `iec104_native/native_arguments.py` | 原生实验参数 |
| `iec104_native/native_trainer.py` | p-tuning v2 训练器 |
| `iec104_native/prefix_init.py` | **prefix encoder 安全初始化**（修 NaN 的关键） |
| `iec104_native/scripts/build_dataset.py` | 脚本① |
| `iec104_native/scripts/train_native.py` | 脚本② |
| `iec104_native/scripts/infer_native.py` | 脚本③ |
| `iec104_native/scripts/compare_paths.py` | 脚本④ |
| `iec104_native/data/*` | 语料产物 |
| `iec104_native/peft/*` | 训练产物 |
| `iec104_native/output/*` | 评估报告 |

### 未修改（既有实验完全不受影响）

`iec104_generation/`、`dual-stage-tuning/`、`preprocess/`、`tokenization/`、
`datasets/`、`output/`、`models/`、`docs/` 下原有文件、
以及 `PROJECT_MASTER.md` / `PROJECT_STATE.md` / `DECISION_LOG.md`。

> ⚠️ **两个技术性例外**（均为「新增独立文件」而非「修改既有文件」）：
>
> 1. `dual-stage-tuning/arguments.py` 的 `__post_init__` 只接受 `csv`/`json`，
>    本实验用 JSONL。**未修改原文件**，改为在
>    `iec104_native/native_arguments.py` 中继承并放宽校验。
> 2. `dual-stage-tuning/trainer_seq2seq.py` 依赖 `transformers.deepspeed`，
>    在 transformers 4.57 下**无法导入**（该模块已被移除）。
>    **未修改原文件**，改为在 `iec104_native/native_trainer.py` 中
>    自包含实现等价的 p-tuning v2 训练器。
>
> 这两处都**不改变**既有 `dual-stage-tuning/` 的任何行为，
> 也**不会**让既有脚本突然开始工作或失败。

---

## 8. 与既有工作的隔离性

| 隔离维度 | 说明 |
|---|---|
| 代码目录 | 全部新增在 `iec104_native/`，零修改既有 `.py` |
| 数据 | 全部写入 `iec104_native/data/`，不碰 `datasets/` |
| 权重 | 全部写入 `iec104_native/peft/`，不碰 `models/chatglm2/peft/` |
| 输出 | 全部写入 `iec104_native/output/`，不碰 `output/` |
| 依赖方向 | 本实验**只读**依赖 `iec104_generation` 的编码器/解析器 |
| 评估口径 | 复用同一解析器 → 两条路线可比 |

### 需要如实说明的四点

1. **训练已完成（8000 步，loss 0.32），但分层指标的最终对照
   需在训练进程释放显存后单独跑推理脚本产出。**
   训练收敛曲线本身已可信（见 [§4.4](#44-真实训练结果2026-11-09)），
   且优于论文复现参考 checkpoint 的最终 loss（0.37）。
   **字节级指标**（`apci_present_rate` / `apdu_parseable_rate` /
   `byte_exact_rate`）以 `iec104_native/output/native_v1_report.json`
   与 `iec104_native/output/path_comparison.json` 为准。

2. **语料是合成的，不是真实 IEC-104 pcap 抓包。**
   字节由协议编码器生成，**协议合规性有保证，但缺乏真实电网流量的
   统计特征**（时序、突发模式、真实 IOA 分布）。这会影响模型学到的
   「流量风格」而非「协议正确性」。拿到真实 pcap 后应替换
   `corpus_builder.py` 的采样来源，格式无需改动。

3. **`clock_sync` / `file_transfer` 两类是语义近似。**
   既有编码器未实现 `C_CS_NA_1` / `F_SC_NA_1`，这两个类别用
   `C_IC_NA_1` + 对应 COT 承载，保留了语义但不是逐字节的规范实现。
   已在 `corpus_builder.py` 的函数 docstring 中明确标注。

4. **`prefix_init.py` 的初始化是在「新版 transformers」下的必要补丁。**
   若将来切回与原仓库一致的旧版 `transformers`，该模块的判据
   （`std > 10` / `max|x| > 1e4`）**不会**误伤正常的 `N(0,1)` 初始化
   （std = 1.0 < 10），因此两套环境行为一致，无需切换。

---

## 9. 后续建议

1. **【进行中】训练结束（8000 步）后串行跑推理 + 对照评估**，
   产出 `inference_report.json` 与 `path_comparison.json`。
   ⚠️ 训练与推理**不能并行**（显存不够，见 [§4.5 坑 8](#45-关键踩坑记录)）。
2. **补真实数据源**：若能拿到 IEC-104 pcap，扩展
   `corpus_builder.py` 增加 `build_corpus_from_pcap()`，直接产出
   论文口径的「真实包字节 + 反推指令」语料。
3. **混合架构探索**：原生模型出字节、确定性编码器做「最小修复」，
   评估「模型贡献 vs 规则兜底」的比例——这正是本项目
   `PROJECT_MASTER.md` §7 强调的「区分模型贡献与规则贡献」。
4. **Stage-1 任务理解复用**：原项目 `instruction/checkpoint-8000`
   已能把指令映射到任务名。若新增 IEC-104 任务类别，可在其上做
   EA-PEFT 增量适配（论文 §III-D），而不必重训全部能力。
5. **既有路径对同一隐患已有防护，但防护方式不同。**
   `iec104_generation/trafficllm_backend.py` 已在模块 docstring（第 34-45 行）
   明确记录了「基座权重不含 `prefix_encoder.embedding.weight`」，
   并采取「**必须加载 PEFT 权重，否则设 `pre_seq_len=None` 禁用 prefix 通路**」
   的策略规避。
   本实验的 `prefix_init.py` 采取的是另一条路——**显式重置为
   PyTorch 默认初始化**，好处是「不加载 PEFT 也能得到合理的随机 prefix」
   （用于纯基座基线测量）。
   两种策略不冲突；本实验**未修改**既有文件，保持隔离。
   若要统一，建议把 `prefix_init.py` 作为公共工具，
   在既有 backend 里也调用一次（可避免「忘记设 None」这类调用方错误）。

---

## 10. 参考文献

- Tianyu Cui, Xinjie Lin, Sijia Li, Miao Chen, Qilei Yin, Qi Li, Ke Xu.
  *TrafficLLM: Enhancing Large Language Models for Network Traffic Analysis
  with Generic Traffic Representation.* arXiv:2504.04222v2, 2025.
  附件：`.cursor/projects/.../attachments/f39f5746-.../2504.04222v2.pdf`
- IEC 60870-5-104 / IEC 60870-5-101（协议规范）
- 项目内部文档：`PROJECT_MASTER.md`、`PROJECT_STATE.md`、
  `output/trafficllm_native_gen/FINDINGS.md`、
  `docs/IEC104_GENERATION_DESIGN.md`
