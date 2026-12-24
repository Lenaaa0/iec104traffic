# 当前推理权重

仓库收录当前各场景的推理适配器。基础模型 ChatGLM2-6B（约 12 GB）不随仓库分发，
需按 README 放到 `models/chatglm2/chatglm2-6b/`。

## 正常 / 洪泛 / 端口扫描

| 用途 | 路径 | 大小 | SHA-256（主权重文件） |
|---|---|---:|---|
| 中文指令适配器（三个场景共用） | `iec104_native/output/instruction_unified/adapter/` | 8.06 MB（`model.safetensors` 7.00 MB） | `2c16455e286eb3f7678e49d5015417fc83df1a6b184beb86ba66041ebb925033` |
| 正常与洪泛共用的流量场景适配器 | `iec104_native/output/sandi_fields/scene.pt` | 9.93 MB | `00e0e43402e5bb7be5fca23db63bb37ce385434a2f5e8fbe0baf654b23c8057c` |
| 端口扫描流量场景适配器 | `iec104_native/output/sandi_portscan/adapter-v4.pt` | 9.64 MB | `9d9613f679c6aa67312f27a259102086a24abe80cd7e6bde66b3fd3c244ed55f` |

说明：

- 正常和洪泛**不各用一个**流量适配器，二者共用 `scene.pt`，由场景标记区分；
  指令解析共用 `instruction_unified/adapter/`。
- 端口扫描的流量间隔和目的端口由 `sandi_portscan/adapter-v4.pt` 生成；
  指令适配器目前只在 normal/flood 上训练，端口扫描的场景词与数量由证据解析，
  模型输出只作旁证。
- 目录型适配器只收录顶层文件，训练产生的 `checkpoint-*` 未入库；目录内含
  tokenizer/config 等推理所需文件。
- 站点 6 的可选正常专用权重 `reports/transfer_generation_2026-12-12/normal_candidate.pt`
  本次未入库。

## 篡改生成 V4

| 用途 | 路径 | 大小 | SHA-256（主权重文件） |
|---|---|---:|---|
| 中文条件解析 | `iec104_native/output/tamper_v1/instruction_unified_v4/` | 8.07 MB（`model.safetensors` 7.00 MB） | `c16c5d48791a85e36bf01b04eb2498678d905f1202aed315b70e4ec6e81693f1` |
| 目标选点 / 时间窗 / set-add 值共用字段适配器 | `iec104_native/output/tamper_v1/field_multitask_twostage_v4/` | 8.08 MB（`model.safetensors` 7.00 MB） | `40f96c07136d3a532a25d3f5f3f78ba95cdade88329d2f89371fb73af243e561` |

V4 有两个适配器，因为它们对应两条学习链路：

1. `instruction_unified_v4`：把中文指令解析为条件（CA/TypeID/IOA、时间窗、set/add 数值）。
2. `field_multitask_twostage_v4`：在给定条件下完成目标通道选点、时间窗选点和
   set/add 值生成；这三项通过 task token 共用同一份权重。

`target`、`time`、`set`、`add` 共用一个字段权重，这一点没有改变；条件解析仍是独立任务。

## 未入库

- 基础模型 ChatGLM2-6B。
- 训练用的 `optimizer.pt`、`checkpoint-*` 和历史实验适配器仍只在训练服务器上。
- 其他历史引擎权重（如 `sandi_peft`、`sandi_flow_v1`、其他版本的指令/端口扫描适配器）
  未收入当前推理清单。
