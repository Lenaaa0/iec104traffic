# IEC-104 离线流量建模

本项目用中文指令描述 IEC 60870‑5‑104 流量样本，在本地生成 PCAP，供协议分析和入侵检测实验使用。目前支持正常通信（`iec104.normal`）和洪泛场景（`iec104.flood`）。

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

## 运行环境与测试

仓库存放源码、训练脚本和测试。运行上面的模型示例还需要本地权重。默认入口使用以下目录或文件：

| 用途 | 仓库内的相对路径 |
|---|---|
| 基础模型 | `models/chatglm2/chatglm2-6b/` |
| 中文指令适配器 | `iec104_native/output/instruction_unified/adapter/` |
| 正常流量生成适配器 | `iec104_native/output/sandi_peft/adapter.pt` |

可以先运行以下回归测试，检查任务输出格式、默认参数和拒绝条件。这组测试无需加载模型权重。

```bash
python -m pytest -q tests/test_normal_instruction.py tests/test_flood_receipt.py
```

[中文指令入口](iec104_native/scripts/run_instruction.py) · [指令训练与评测脚本](iec104_native/output/instruction_unified/) · [正常流量接口测试](tests/test_normal_instruction.py) · [洪泛场景接口测试](tests/test_flood_receipt.py)
