# IEC-104 离线流量建模

本项目用中文指令描述 IEC 60870‑5‑104 流量样本，在本地生成 PCAP，供协议分析和入侵检测实验使用。目前支持正常通信（`iec104.normal`）、洪泛场景（`iec104.flood`）和端口扫描（`iec104.portscan`）。

## 从一句中文指令开始

在已配置 CUDA 和模型权重的环境中，从仓库根目录运行：

```bash
python -m iec104_native.scripts.run_instruction \
  --instruction "生成三条正常 IEC-104 连接，每条四十个包" \
  --dry-run
```

`--dry-run` 会调用指令模型并校验参数。上例解析为：

```json
{
  "task": "iec104.normal",
  "params": {
    "sessions": 3,
    "packets": 40,
    "scope": "each"
  }
}
```

这里的 40 是每条连接的包数，整份抓包共 120 个包。如果希望三条连接合计 40 包，可以直接说“三条连接，一共四十个包”，对应的 `scope` 为 `total`。只说“生成正常 IEC-104 流量”时，默认生成 1 条连接、共 32 包。

## 生成并检查正常样本

```bash
python -m iec104_native.scripts.run_instruction \
  --instruction "生成正常 IEC-104 流量" \
  --out output/normal.pcap
```

生成器回读 PCAP 核对包数，再写入输出路径。同目录的 `normal.report.json` 记录各连接的包数预算和校验结果。需要核对中文指令的解析过程时，加上 `--verbose` 可以查看模型原文和程序从指令中提取的参数。

当“两条连接，七十个包”缺少计数范围时，入口返回 `needs_clarification`。指定当前任务无法设置的协议字段时，入口返回 `rejected` 并给出原因。

## 生成并检查端口扫描样本

```bash
python -m iec104_native.scripts.run_instruction \
  --instruction "生成端口扫描流量，扫描500个端口" \
  --out output/portscan.pcap
```

端口扫描输出单向 SYN 探测。参数 `ports` 计探测次数，允许重复目的端口。`targets` 为目标数（默认 1），`scope` 为 `each`（每台主机）或 `total`（全部主机合计，默认），`rounds` 是探测次数乘数。模型自行产生的时间间隔和训练统计决定可观察到的分段。默认 `auto` 使用 `model`，另有 `empirical` 和 `rule` 对照。回读结果在同名 `.report.json`，去重端口数单列。早期训练记录见 [端口扫描 PEFT 交接](docs/SANDI_PORTSCAN_PEFT_HANDOFF.md)。

说“20 个包”时入口会拒绝并说明按端口数计数；按“每秒”“每条连接”计数同样会被拒绝。指令适配器目前只训练过 normal/flood，端口扫描的场景与数量由确定性证据解析，模型输出只作旁证。

## 离线质量评价

[评价器 v4 说明](docs/EVALUATION_V4.md)介绍逐连接方向、报文与交互、统计相似性和下游任务的独立检查。[2026-12-12 三类样本实测](reports/quality_audit_2026-12-12/README.md)提供 15 份 PCAP 的逐份结果、真实参考的来源限制与生成器改进建议。

## 运行环境与测试

仓库存放源码、训练脚本、测试和当前推理适配器；运行模型示例还需要本地基础模型（未入库）。
已入库权重及 SHA-256 见[当前推理权重清单](docs/INFERENCE_WEIGHTS.md)。默认入口使用以下目录或文件：

| 用途 | 仓库内的相对路径 |
|---|---|
| 基础模型（未入库） | `models/chatglm2/chatglm2-6b/` |
| 中文指令适配器（已入库） | `iec104_native/output/instruction_unified/adapter/` |
| 正常与洪泛共用的流量适配器（已入库） | `iec104_native/output/sandi_fields/scene.pt` |
| 端口扫描流量适配器（已入库） | `iec104_native/output/sandi_portscan/adapter-v4.pt` |

正常和洪泛默认共用同一份场景逐字段权重。正常生成检查总召唤和对时事务完整性。正常站点 6 默认按工况和重访历史抽样。其他站点保持原路径。可指定 `--normal-policy multiscale_v5` 复现上一版。详见[生成与离线分类说明](docs/REVISIT_CALIBRATION.md)和[十组对照与外部验证](reports/normal_revisit_2026-12-12/README.md)。洪泛使用洪泛场景标记及对应点表。指令理解适配器独立负责中文参数解析。

站点 6 的正常流量可显式加载[正常专用 LoRA 和字段层权重](docs/NORMAL_ADAPTER.md)。[本轮报告和三个离线样本](reports/transfer_generation_2026-12-12/README.md)列出了同种子对照、外部短连接的验证限制、连接和站级误报。筛查只用于离线复核。

篡改场景使用独立训练的两个适配器：中文条件解析 `iec104_native/output/tamper_v1/instruction_unified_v4/` 与目标/时间/值共用的字段适配器 `iec104_native/output/tamper_v1/field_multitask_twostage_v4/`，均已入库。两者的分工见[当前推理权重清单](docs/INFERENCE_WEIGHTS.md)。

例如生成指定速率的离线洪泛样本：

```bash
python -m iec104_native.scripts.run_instruction \
  --instruction "生成洪泛流量，每秒3000包，共3000包" \
  --out output/flood.pcap
```

按速率生成的洪泛是纯发送端记录，包数就是发送包数；时间戳按每包的计划发送时刻取整到微秒，避免间隔取整累积误差。指定“35包、持续2秒”时使用17.5包/秒；发送窗口为2秒，最后一包位于窗口结束前一个间隔。仅按包数生成的洪泛也默认输出单向 I 帧，保留自然间隔。历史双向回归样本需按完整会话评价。正常的每条/合计计数方式不变。

每份 normal/flood 报告包含实际载入权重的 SHA-256、场景标记、点表来源及哈希、包数和回读检查结果；中文入口还记录原始模型解析。可用 `--seed` 固定采样，用 `--traffic-peft` 指定另一份经过训练的场景权重，两种场景均使用该路径。没有权重或传入旧的非场景权重时会报错，不会退回两套旧模型。

统一路径的验收脚本为 `python -m iec104_native.scripts.accept_shared_scene`，执行多种子回归和真实中文入口端到端检查；需配置 CUDA、本地模型与 TShark。

可以先运行以下回归测试，检查任务输出格式、默认参数和拒绝条件。这组测试无需加载模型权重。

```bash
python -m pytest -q tests/test_normal_instruction.py tests/test_flood_receipt.py tests/test_portscan_receipt.py
```

[中文指令入口](iec104_native/scripts/run_instruction.py) · [指令训练与评测脚本](iec104_native/output/instruction_unified/) · [正常流量接口测试](tests/test_normal_instruction.py) · [洪泛场景接口测试](tests/test_flood_receipt.py) · [端口扫描接口测试](tests/test_portscan_receipt.py)
