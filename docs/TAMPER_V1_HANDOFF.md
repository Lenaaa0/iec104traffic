# IEC-104 篡改条件生成 v1 交接文档

> **2026-12-20 更新：用户明确要求 field 轨迹必须由 ChatGLM2 本身生成，不能只用 ChatGLM2 解析条件、再由学习式指针/数值头生成。此前短暂尝试的指针/数值头路线已停止，不属于最终方案。纯 ChatGLM2 field 的后续结果见 `PURE_CHATGLM2_FIELD.md`；当前仍未有可用 field 结果。**

> **2026-12-21 更新**：新增基座 tokenizer 的结构化参数 field（CONDITION/TRAJECTORY/RESPONSE）。最好格式 0.99、未改值 0.99、改动值 0.36、正例整条 exact 0；端到端在正常生成 PCAP 上仍因模型输出非 12 值而失败。纯 ChatGLM2 field 仍不可用；没有使用指针/数值头补位。详见 `PURE_CHATGLM2_FIELD.md` 末节。

日期：2026-12-18  
状态：**阶段交接，不是完成验收**。  
本轮核心指标：指令模型 98/100（测试条件）、97/100（未见整句改写）；条件轨迹模型最好正例 exact 仅 1/81，端到端 field 输出为空。  
请不要把当前 field 权重当作可用的篡改生成器；下一步见 §6。

## 0. 接手先读

- 时间基准：正常抓包第一个 IEC-104 I 帧的相对毫秒；编辑窗口 `[start_ms,end_ms)`。
- 目标：server→master、quality=0 的 TypeID 9/13/34/36 测点。
- 指令模型只输出条件 JSON；field 模型只根据“条件+正常轨迹”生成编辑。
- **禁止用规则/正则/按条件窗口截断来修复模型错误**。语法级格式约束必须与内容修复分开报告；当前论文级指标使用的是语法约束，raw 指标更差。
- 旧 normal/flood/portscan 入口和旧权重不要改；新权重在新目录。

## 1. 仓库和环境

```bash
ssh trafficLLM
cd /root/autodl-tmp/users/zln/workspace/trafficLLM
export PYTHONPATH=.
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
```

- 基线与分支：
  - `origin/main`：`8ecbd12`、`40dd7cc`
  - 新分支：`tamper-generation`（代码已推送；以 `git log` 为准）
- 旧权重不覆盖：
  - `iec104_native/output/sandi_fields/scene.pt`
    SHA `00e0e43402e5bb7be5fca23db63bb37ce385434a2f5e8fbe0baf654b23c8057c`
  - `iec104_native/output/instruction_unified/adapter_v3/model.safetensors`
    SHA `349ec5e2c56aff1eba3e39c0d2d07168c2a96cb570cce0b0cbd4d59f9d6e34e8`
- 全量测试（本轮代码）：`989 passed, 1 warning`。新增测试：
  - `tests/test_tamper_schema.py`
  - `tests/test_tamper_dataset.py`
  - `tests/test_tamper_pcap.py`
- 旧的 `scene.pt` / 旧 adapter 没有被覆盖；每个新模型的哈希见 `reports/tamper_v1_2026-12-17/best_weight_hashes.txt`。

## 2. 数据

根目录：`datasets/tamper_iec104_v1/`

- `trajectory/`：24 点片段、编辑列表标签，6000/400/600。
- `trajectory_range/`：同一语义，标签为连续区间+区间内值。用于 field v3/v4/v5。
- `trajectory_range_scale/`：额外 16000 条 group0 样本 + 官方 6000，22000 条训练数据。
- `conditions/`：6000/400/600 条件。
- `instruction/`：指令模型训练/验证/测试。
- `text_field/`、`text_field_12/`：文本级 field 尝试；`text_field_12` 把 24 点拆为两个 12 点。
- 原 SANDI/SHERLOCK 未改；新数据都在 `tamper_iec104_v1/`。详细字段见
  `datasets/tamper_iec104_v1/README.md`。

## 3. 代码入口

`iec104_native/tamper/`

- `schema.py`：277-token field 词表、条件校验、编辑/区间输出解析、训练张量。
- `normal_source.py`：正常轨迹读取、24 点切片、首 I 帧时间基准。
- `build_trajectory_dataset.py`：官方轨迹/条件数据。
- `build_range_targets.py`：编辑列表→区间格式。
- `build_scaled_trajectory.py`：额外 16000 条训练对。
- `build_text_field_dataset.py` / `build_text_field_chunks.py`：文本级条件数据。
- `instruction_corpus.py`：统一指令语料。
- `field_model.py`：自定义 field 模型、LoRA 层数配置、raw 生成、编辑列表/区间语法解码。
- `train_field.py`：field 训练（支持 `--init`/`--resume`/`--output-format`/`--lora-layers`）。
- `evaluate_field.py`：field 测试（`--mode raw|format`；自动识别区间格式）。
- `score_instruction.py`：指令模型评分（不修复 JSON）。
- `score_text_field.py`：文本级 field 模型评分。
- `pcap_channel.py`：PCAP 解析、target 点提取、值回填、校验和重建。
- `run_tamper.py`：自定义 field 端到端链路。
- `run_tamper_text.py`：文本 field 端到端链路（12 点片段）。
- `compare_trajectory.py`：正常/篡改轨迹 CSV 与图。
- `train_instruction.sh` / `train_field.sh`：旧一轮训练脚本；以本文中的具体命令为准。

## 4. 当前权重与结果

### 4.1 指令模型（可用）

`iec104_native/output/tamper_v1/instruction_unified_v4/model.safetensors`  
SHA `c16c5d48791a85e36bf01b04eb2498678d905f1202aed315b70e4ec6e81693f1`

- 从 ChatGLM2-6B 基座新建 prefix-tuning（`pre_seq_len=128`），2 epoch，41 分 33 秒，train_loss 0.043。
- 测试篡改 100 条：JSON 100%，exact 98/100。
- 未见整句改写 `test_phrases` 100 条：JSON 100%，exact 97/100；`op/ca/type_id/ioa/value` 逐字段 100%，边界字段 98%/99%。
- 旧 normal/flood holdout 17 条：JSON 100%，exact 13/17。
- normal/flood 快速 10 条：JSON 100%，exact 9/10。
- 输出格式和提示词见 `instruction_corpus.py`，评估用 `score_instruction.py`，不事后提取/修复。

### 4.2 条件轨迹模型（未达可用）

| 版本 | 权重/路径 | 结构 | 100 条测试 |
|---|---|---|---|
| v1 | `tamper_field_v1.pt` | 编辑列表，2000 步 | 原始格式合法 61%，正例 exact 0%，总 exact 6% |
| v2 | `tamper_field_v2.pt` | 续训到 8000 步 | 原始格式合法 28%，总 exact 0% |
| v3 | `tamper_field_v3_range.pt` | 区间+值，语法约束 | 格式 100%，总 exact 4%，正例 1.2%，负例 15.8% |
| **v4** | **`tamper_field_v4_all_lora.pt`** | **全 28 层 LoRA，区间+值，语法约束** | **格式 100%，总 exact 6%，正例 1.2%，负例 26.3%** |
| v5 | `tamper_field_v5_scale.pt` | 22000 条 scale 数据 | 未完成；验证损失最低观察 1.409，差于 v4 的 1.255，已中止 |
| text v2 | `text_field_v2/` | 文本条件模型，12 点片段，600/2315 步 | 格式 99%，总 exact 27%，正例 0%，负例 75%（主要输出空列表） |

- field v4 原始（无语法约束）100 条：格式合法 40%，总 exact 5%，正例 **0%**。
- 旧 v1/v2 的典型行为：能生成正确目标值，也会从正确起点开始，但会持续生成直到片段末端；改用区间格式后格式问题被约束，起止定位仍学不会。
- 最大验证进展来自全 28 层 LoRA，但未解决时间定位。
- **不要将 v1/v2 的原始生成用于内容回填**；可作失败分析。

### 4.3 端到端 PCAP（未成功）

正常抓包（当前正常生成路径）：
`reports/quality_audit_2026-12-12/captures/normal-26121.pcap`
目标 `(CA=302, TypeID=36, IOA=50301)`，216 个采样，约 37–4077 ms。

端到端命令（自定义 field）：

```bash
python -m iec104_native.tamper.run_tamper \
  --normal reports/quality_audit_2026-12-12/captures/normal-26121.pcap \
  --instruction "在 1000 到 1400 毫秒，把 CA=302、TypeID=36、IOA=50301 的遥测值突增 200。" \
  --instruction-adapter iec104_native/output/tamper_v1/instruction_unified_v4 \
  --field-checkpoint iec104_native/output/tamper_v1/trajectory_model/tamper_field_v4_all_lora.pt \
  --mode format \
  --out iec104_native/output/tamper_v1/demo/normal_tampered_add.pcap
```

- 指令模型输出了正确条件（`add 200`、`1000–1400ms`、目标三元组）。
- field 模型对全部片段输出空编辑，生成文件与正常文件一致，**不是成功篡改**。
- 用 0–5000 ms（覆盖全部目标采样）再次尝试，仍为空编辑。
- 失败记录：
  - `iec104_native/output/tamper_v1/demo/normal_tampered_add.report.json`
  - `iec104_native/output/tamper_v1/demo/normal_tampered_all_window.report.json`
- 文本 field 的端到端入口是 `run_tamper_text.py`，本轮未获得成功 field 输出。

## 5. 复跑评估

```bash
# 指令模型，已见改写
python -m iec104_native.tamper.score_instruction \
  --cases reports/tamper_v1_2026-12-17/cases_test_tamper100.jsonl \
  --out reports/tamper_v1_2026-12-17/instruction_test_tamper100.json

# field v4，语法约束
python -m iec104_native.tamper.evaluate_field \
  --model iec104_native/output/tamper_v1/trajectory_model/tamper_field_v4_all_lora.pt \
  --split test --limit 100 --mode format

# field v4，原始（不约束）
python -m iec104_native.tamper.evaluate_field \
  --model iec104_native/output/tamper_v1/trajectory_model/tamper_field_v4_all_lora.pt \
  --split test --limit 100 --mode raw

# 文本 field（600 步 partial）
python -m iec104_native.tamper.score_text_field \
  --adapter iec104_native/output/tamper_v1/text_field_v2 --limit 100
```

（第二个/第三个生成命令若加 `--out` 请使用新路径，避免覆盖摘要。）

## 6. 建议的下一步（按优先级）

1. **补齐 field 正例能力，先保留 new weights**：
   - 文本 field 只训了 600/2315 步（<1 epoch），正例 exact 0。可从
     `text_field_v2/checkpoint-600` 继续训练；建议先到完整 epoch 并专门提高正例权重/重采样，验证集主要看正例 exact。
   - 目前未验证 HF 续训命令，接手时先用小步数验证 `--resume_from_checkpoint` 路径不会覆盖旧数据；或把 `model.safetensors` 转回 `pytorch_model.bin` 后用 `--ptuning_checkpoint`。
2. **把时间定位拆成可学习子问题**：模型生成样本位置目前是最弱环节。最终方案必须由 ChatGLM2 自己完成选点和值生成；不得使用外接时序头、指针头、分类头或规则窗口映射。可尝试 ChatGLM2 自身逐样本 0/1、mask、链式比较等生成式形式。
3. **面对实际正常生成器分布**：当前 PCAP demo 来自 normal 生成器，而 field 训练数据来自真实事件轨迹。若最终一定要在生成 PCAP 上演示，应生成一批正常人轨迹并作为训练增广，单独验证域外表现。
4. **不要提前做协议回填成功的声明**：任何最终结果必须走 `pcap_channel.py` 校验和重建，并用 TShark 检查；模型输出为空或非法时保留失败证据，不要静默修复。
5. 仅当 field 正例在未见测试上稳定后，再做完整 600 条评估与正常/篡改双 PCAP 回放对比；当前 4.2%–6% exact 不能用于论文主结果。

## 7. 约束提醒

- 指令模型输出必须由模型原样 JSON；不要用正则抽取后再补齐。
- field 模型不得读条件窗口做过滤、不得读标签、不得由程序按条件窗口选样本。
- 允许：token/协议编码、索引应用、校验和重建、JSON 解析、语法格式约束；语法约束和语义修复分开报告。
- 旧权重/旧 normal-flood-portscan 行为保持不动，新的实验权重都在新路径。

> **2026-12-21 撤回**：学习式时序头承担选点违反用户约束，相关代码、权重、demo PCAP 和报告已撤出最终分支；之前的 set-only “可用”结论作废，不再作为交付。

> **2026-12-21 纯 ChatGLM2 选点**：时序头相关代码/权重/PCAP 已删除。改为 ChatGLM2 逐样本 0/1 选点，100 chunk exact 0.30，sample acc 0.759，P/R 0.427/0.164；仍不可用。set-only PCAP 作废。详见 `PURE_SELECTION.md`。

> **2026-12-21 纯 ChatGLM2 可用结果**：最小化逐样本格式后，选点 chunk exact 0.99、值模型 overall 0.903（set 1.0/add 0.793）、组合轨迹 exact 0.87（set 0.977/add 0.786）。set/add PCAP 均验证通过；无时序头/指针/规则。详见 `PURE_SELECTION.md`。

> **2026-12-21 最优纯 ChatGLM2**：选点 100%（边界版）、set 100%、add 87.5%（逐样本 90.8%）、整体 93%（100 chunk）。最终端到端 PCAP 已用 `selection_boundary_v1` + `value_minimal_v1`（set）/`value_add_scale_v2`（add）重新生成并验证。

> **2026-12-21 去预计算+单权重**：选点 prompt 已去掉程序预计算的 t_minus_start/end_minus_t；raw 选点 88%/shared 89% chunk exact（之前带特征是 100%）。单权重 `field_multitask_v1`：select 89%、set 100%、add 89.74%（separate 90.81%）。详见 `PURE_MULTITASK.md`。
