# SANDI 统一流量模型交接

当前默认模型见 [SANDI PEFT 交接](SANDI_PEFT_HANDOFF.md)，冻结基线见 [SANDI v2 交接](SANDI_V2_HANDOFF.md)。下文为历史实验记录。

训练机别名 trafficLLM。项目根目录 /root/autodl-tmp/users/zln/workspace/trafficLLM。本页的统一 prefix 适配器使用 `--engine sandi-v1`。Sherlock 对照入口使用 `--engine sherlock`。

## 直接使用

从项目根目录运行。生成器在 PCAP 同目录输出 .report.json，记录使用的权重、端点、每条事件、原始模型输出以及重试。

```bash
env PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local /root/miniconda3/bin/python \
  -m iec104_native.scripts.make_demo_pcap \
  --engine sandi-v1 \
  --instruction '生成500个iec104包' \
  --out iec104_native/output/sandi_flow_v1/example.pcap
```

数值参数也可直接调用，例如 --engine sandi-v1 --packets 33 --sessions 2。中文指令仍由原指令适配器解析。模型在一个 prefix 中学习端点输出和有序流量续写。生成器从空历史开始，每轮最多读取前 4 条已生成记录，生成接下来 2 条。奇数预算在最后一组取所需条数。全过程使用模型自己的历史。Session Planner、时间采样器、Sherlock Header 和 Payload 权重均不参与这条路径。模型生成端点标识和客户端端口，写出时将主机标识映射到文档用 IPv4 网段。生成的端口或元组发生冲突时重新采样。

正常遥测事件的字段包括毫秒间隔、方向、I/S 帧型、TypeID、传送原因、公共地址及有序的 [IOA、值、质量] 列表。当前实验覆盖监视方向的 TypeID 34/36、每帧 1–3 个对象，以及相反方向的 S 帧。生成器固定握手、STARTDT、关闭，按状态计算序号、长度及校验和。CP56Time2a 使用生成事件时间；原站点的设备时钟偏差尚未建模。每条应用事件写到一个 TCP 记录中。聚合多 APDU、跨段 APDU、其他业务类型以及真实握手策略均不在此次学习范围。

## 训练、切分和复验

模块目录为 iec104_native/sandi_flow。输出目录为 iec104_native/output/sandi_flow_v1，统一权重位于 unified_prefix。数据为 SANDI 正常真实站点 capture104-attackfree.pcap。以采集时间的 70% 和 85% 为边界，同时保证同一 TCP stream 不跨集合，剔除 5 条越界流。训练 / 验证 / 测试分别包含 211 / 11 / 21 条流。遇到不支持的记录或 TCP 字节序号不连续便切断历史。训练集抽取 1,800 个双事件窗口并加入 225 个端点任务。ChatGLM2-6B p-tuning v2，prefix 长度 128，4 条每批，240 个更新步，固定种子 927，训练运行约 366 秒。该次训练约遍历混合训练集的 0.47 轮，使用固定预算结束。

复训脚本为 iec104_native/sandi_flow/train.sh，历史对照评估入口为 iec104_native.sandi_flow.evaluate。数据生成器 iec104_native.sandi_flow.prepare 需要 TShark 导出的 TCP TSV 作为输入，字段顺序如下。

```bash
tshark -n -r capture104-attackfree.pcap -Y tcp -T fields \
  -e frame.time_epoch -e tcp.stream -e ip.src -e tcp.srcport -e ip.dst -e tcp.dstport \
  -e tcp.seq_raw -e tcp.payload > flow-tcp.tsv
python -m iec104_native.sandi_flow.prepare flow-tcp.tsv iec104_native/output/sandi_flow_v1/data
```

## 测量结果

- 32 包与两连接合计 33 包（17＋16）均通过逐事件回读和独立 TShark 核验。32 包样例含 12 个 TypeID 36 的 I 帧和 12 个 S 帧，24 个模型事件严格交替，另有 8 个连接控制包。
- 对 14 条留出流的 48 个窗口，真实后续 2,730 个 token 上的平均负对数似然，有序历史 0.494，打乱历史 0.513，空历史 0.624；34/48 个窗口的有序历史优于打乱历史。评估的是完整序列文本，其中也包含格式 token。
- 12 次贪心预测均产出合法的双事件块。24 个帧型命中 18 个，与根据最后一帧简单交替的基线相同。测试窗口中的 135 个真实 I 帧含 26 个 TypeID 34 和 109 个 TypeID 36。单个 32 包样例未体现全部类型和时序差异。未做跨站测试。
- 两个新回归用例和相关既有回归共 43 项通过。原始逐窗口评估在 heldout.json，逐次模型输出见相应 .report.json。
- “生成500个iec104包”真实冷进程端到端耗时 234.63 秒（RTX 5090）。1 个 TCP 流共 500 包，模型生成 250 个 I 帧和 242 个 S 帧，额外 8 个连接控制包。251 次流量模型调用中有 4 次候选未通过，随后重试成功；指令模型调用另计。TShark 独立解码出 250 个 TypeID 36，未标记畸形、重传或丢段。492 个模型事件只用了 4 种间隔，帧型相邻相同仅 7 次。这是较强的交替倾向和类型偏置，长序列多样性仍有限。
