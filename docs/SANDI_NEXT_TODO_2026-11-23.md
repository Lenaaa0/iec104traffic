# TrafficLLM · IEC‑104 下一阶段 TODO

更新于 2026-11-24。训练机 SSH 别名为 `trafficLLM`，项目根目录为 `/root/autodl-tmp/users/zln/workspace/trafficLLM`。下文路径均相对于该目录。

**P0 已完成，P1 已完成现有整包型权重的离线覆盖检验。** 优先明确场景需要复现的内容与时间特征；共享权重的验收独立于中文指令适配。

## 旧 TODO 核对结果

原清单在 `docs/IEC104_V1_TODO.md`。7 个勾选项记录的是第一版的训练和验收，2 个研究项仍开放。此次核对了文档、代码和已有验收文件，没有重跑历史训练或全部测试。

- [x] 普通中文计数指令第一版已验收。960 条模板训练指令，64 条验证指令。独立的 10 条留出用例中，指令适配器加基本可行性检查通过 8 条，完整解析通过 10 条。另有 5 份端到端 PCAP 验收结果。证据在 `iec104_native/output/instruction_v1/{holdout,acceptance,tshark_acceptance}.json`。
- [ ] **真实用户措辞与计数难例。** 尚待补充独立用户撰写的指令，涵盖省略、歧义和复杂数量关系。保留现有 10 条回归集，分别报告模型原始输出、程序核对结果和最终文件结果。归入 P2。
- [ ] **正常业务的中文条件控制。** 后续已支持解析和编码八种 TypeID、从 PCAP 回读验证；第一阶段输出仍只有 `sessions / packets / scope`。选一个可独立核对的正常遥测条件，做完“中文条件 → 对应生成结果 → 回读核对”。属于正常业务扩展，可独立于 P0 排期。

## 当前起点

| 项目 | 可复用的实现与证据 |
|---|---|
| 默认正常流量 | 普通 CUDA 中文入口 `iec104_native/scripts/make_demo_pcap.py` 使用整包型 `sandi-peft`。训练与验收见 `docs/SANDI_PEFT_HANDOFF.md`。 |
| 逐字段实验 | 独立模块 `iec104_native.sandi_fields.generate`。增量版权重 `iec104_native/output/sandi_fields/v2/delta.pt`，对照结果在同目录 `comparison.json`。其结果和默认版分别报告。 |
| 当前质量边界 | `docs/SANDI_FIELDS_V2_HANDOFF.md` 记录了 20 份 PCAP 回读和 558 项测试通过。仍需研究大幅读数变化偏少、总召唤耗时及返回测点覆盖；TypeID 30 仅有特定历史下的续写证据，设备含义还需独立点表。 |
| 数据与既有对照 | 原始与处理后数据分别在 `datasets/sandi-2024/raw-iec104.tgz`、`processed-iec104.tgz`。正常模型训练使用 `capture104-attackfree.pcap`。早期独立模块已有 `output/iec104_integration/model_flood/flow.pcap`，可作历史对照。SANDI 场景条件生成仍待验收。 |

## P0 · 已有抓包离线基线（2026-11-24 完成）

- [x] **列出输入。** 找到 SANDI 正常和 Flood 原始 PCAP、已有 500 包正常生成样本、旧版 Flood 样本。记录文件名、来源、包数、时长和统计口径，区分全部网络帧、承载 IEC‑104 的帧和 ASDU 数。
- [x] **做第一张对照表。** 对连续、等包数窗口（建议先用 500 包），计算窗口时长、两个方向的 IEC‑104 消息数和包间隔。另用等时长窗口比较消息密度。分开画出正常与 Flood 的时间序列，标明抓包边界和能确认的通信方向。
- [x] **查清哪些特征值得学。** 正常采集来自现场，攻击采集来自实验台。检查差异是否仅由端点、采集环境或背景流量解释。数据集标签来自场景文件名，窗口继承的是场景来源；标注不确定窗口。相邻或重叠窗口不能同时用于拟合和评估。
- [x] **交付并决定下一步。** 保存可复跑的离线统计脚本、对照表和简短结论。说明现有正常逐字段模型和旧 Flood 对照分别接近哪些特征、偏离哪些特征；给出 P1 候选和验收指标。P0 可以直接使用已有文件，无需 GPU 训练。

### 实际产物

- [P0 对照、结论及 P1 首个实验结果](../reports/sandi_p0_2026-11-24/README.md)，含复跑命令。P0 读取 2 份原始抓包、6 份现成正常生成样本、1 份旧版 Flood 样本。明细位于同目录的 `captures.csv`、`frame_windows.csv`、`seconds.csv`、`iec_flows.csv`、`type_counts.csv`、`timeseries.png`。
- 复跑脚本为 `iec104_native/scripts/sandi_p0.py` 与 `iec104_native/scripts/sandi_p1_coverage.py`。P1 冻结默认 `sandi_peft/adapter.pt` 的覆盖结果在同目录 `adapter_coverage.json`。
- 当前整包型输出词表覆盖正常留出中 10,772 / 11,104 条含 I 帧事件（按站点），Flood 独立末段为 0 / 1,301 帧（允许全站词表）。这项结果限于现有权重及该采集的整包内容。未来单份共享权重的可行性、场景控制和正常回归仍待检验。

## P1–P3 · 总体计划

- [ ] **P1｜先验证正常与 Flood 的离线流量差异。** 首轮接口约定 `scenario=normal|flood` 和同一包数预算。以 P0 为依据，先做可解释基线，再决定是否微调流量侧。比较相同包数、多个种子和独立留出时段的离线结果。交付参考对照、生成样本及 TShark 回读指标，另外检查正常模式的包数和协议回归。
- [ ] **P2｜接中文指令。** P1 能区分场景后，为训练标签、解析器和调用接口同步增加 `scenario`。现有 `iec104_native/packet_instruction.py` 只接收三个计数字段，且“攻击”等词会触发前置拒绝。为已支持的离线任务定义明确的意图、缺参数和不支持三种结果。补入真实措辞，并设计“相同包数、不同场景”的成对用例。分开验收场景判断、数量判断和最终样本。
- [ ] **P3｜扩展对端口扫描与 PLC DoS 的离线检测评估。** 优先交付匿名连接记录及参考统计。扫描看一个窗口内的端口覆盖和响应比例，PLC DoS 看连接建立结果与端点集中度。现有“每条连接最少 8 包”的预算适用于完整的正常连接，需定义连接尝试的计数口径。对设备可用性的结论另需设备端观测。
- [x] **P3 第一阶段｜端口扫描 PCAP 生成（2026-12-02 交付，12-03 多次修订）。** 与“仅交付匿名统计”的原计划不同，按最终需求交付可验收 PCAP：`iec104_native/scripts/make_portscan_pcap.py` 生成 SYN 扫掠，纯发送端（只发 SYN、不生成响应，同 flood 的 sender-only 思路）、扫描方固定 192.0.2.10、源端口全程固定、种子 927。**分布学自多源公开数据**：SANDI 参考抓包（16k 探测）+ CTU-IDSEVAL-6 三段专用扫描（133k，含全端口 1-65535 双轮扫掠，Zenodo 21027042）+ CICIDS2017 周五 PortScan 段（256k 探测，HF 镜像 bencorn/CICIDS2017 的 8.84GB pcap + 官方时刻表窗口提取；CIC 官方直链已失效、Zenodo/archive.org 训练机不可达，数据经本机中转上传）。三源合并 405k 探测 / 475 轮（`prepare_multi.py`，探测级 70/15/15 切分），训练独立字段 PEFT 适配器三轮消融（v1 SANDI / v2 +CTU / v3 全量，ChatGLM2+LoRA 同 sandi_fields 架构，v3 best val 0.92）。**默认生成模式为结构化经验采样**（v3 验收：端口 33k/轮数 76/轮大小 231，最接近留出参考），PEFT 保留 `--generation model` 对照（改进路径：按源加权、gap 分位桶编码）。交接见 `docs/SANDI_PORTSCAN_PEFT_HANDOFF.md`。中文入口 `iec104.portscan` 参数 `targets/ports/scope/rounds`；采样域保留 2404 作产品决策；指令适配器尚未训练 portscan；PLC DoS 仍待后续。
- [ ] **并行研究待办。** 分 TypeID 和测点复查数值变化尾部；用多个种子复查总召唤的耗时、返回量和点位覆盖；在获得站点点表后核实工程单位和设备含义。根据 P0 发现决定优先级。

## 新对话启动语

> （2026-11-23 原始交接语，P0 及 P1 首个覆盖实验现已完成。）通过 SSH 别名 `trafficLLM` 进入 `/root/autodl-tmp/users/zln/workspace/trafficLLM`，读取 `docs/SANDI_NEXT_TODO_2026-11-23.md`。先完成 P0，用已有抓包产出正常与 Flood 的离线对照表、可复跑脚本和结论，再根据证据给出 P1 的首个实验。请把产物路径和实际完成项写回清单。

模型选择建议：P0 的实验设计、判读和 P1 的方案取舍用 **Astra**。指标明确后，统计脚本、数据整理、解析器修改和回归测试可用 **Sol**。如果新对话只选一个，建议选 Astra。这是按任务分工的判断，项目内尚无两者的实测对比。
