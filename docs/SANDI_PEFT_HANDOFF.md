# SANDI IEC-104 统一 PEFT 适配器

在 `trafficLLM` 上进入 `/root/autodl-tmp/users/zln/workspace/trafficLLM`。实现位于 `iec104_native/sandi_peft`，模型和实验结果位于 `iec104_native/output/sandi_peft`。默认 CUDA 中文入口使用 `sandi-peft`，可用 `--engine sandi2` 复跑冻结基线。

## 复跑

```bash
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
PY=/root/miniconda3/bin/python
D=iec104_native/output/sandi_peft

"$PY" -m iec104_native.scripts.make_demo_pcap \
  --instruction '生成 500 个 IEC-104 包' --seed 927 --sandi-station 6 \
  --out "$D/peft-500.pcap"
"$PY" -m iec104_native.scripts.make_demo_pcap --engine sandi2 \
  --instruction '生成 500 个 IEC-104 包' --seed 927 --sandi-station 6 \
  --out "$D/sandi2-500.pcap"

"$PY" -m iec104_native.sandi_peft.train --batch 10 --steps 1100
"$PY" -m iec104_native.sandi_peft.train --batch 10 --steps 1100 --rank 0 --out "$D/frozen.pt"
"$PY" -m iec104_native.sandi_peft.evaluate --frozen "$D/frozen.pt"
"$PY" -m iec104_native.sandi_peft.rollout --seeds 928 929 930 --edges
"$PY" -m iec104_native.sandi_peft.rare_probe

T="$PYTHONUSERBASE/opt/tshark/usr"
LD_LIBRARY_PATH="$T/lib/x86_64-linux-gnu" "$PY" -m iec104_native.sandi_peft.wire \
  --tshark "$T/bin/tshark" --capture "$D"/peft-500.pcap "$D"/sandi2-500.pcap \
  "$D"/peft-6-*.pcap "$D"/sandi2-6-*.pcap "$D"/peft-type30-conditioned.pcap
```

训练直接使用 `sandi2.data.gz` 的同一时间及 TCP 流切分，共 211 / 11 / 21 条流。S/I 应用事件共 299,481 条进入训练，按 U 帧和 TCP 缺口分段。训练段八种 TypeID 的 ASDU 数量依次为 1（10,882）、9（8,340）、13（1,441）、30（950）、34（29,940）、36（143,252）、100（4,697）、103（3,009）。ChatGLM2-6B 后 12 层 QKV 使用 rank-8 LoRA，连同事件嵌入和字段头共 5,225,756 个训练参数。训练 1,100 步，按验证集三项平均损失之和选中第 1,000 步的 `adapter.pt`。权重 SHA-256 为 `7ec82b5afcf1e9289861bb1fbddc00955a78fb63dcadeb9ea7c29e03b47f225c`。最终试验材料位于 `$D/transaction/`，其 `wire.json` 也收录了 `$D/` 里的四份 `sandi2` 对照。

## 字段归属

- **适配器**读取最近 64 条双向事件的有序包型、数值摘要和到达间隔。事务阶段、返回量及耗时由已有事件计算，作为模型输入。它预测方向、I/S 帧、TypeID、COT、公共地址、发起地址、SQ、顺序 IOA、质量字节与时钟标志组成的包型。包型词表及每站候选范围来自训练段，支持单 TCP 包多 APDU。模型再对逐点数值、单点状态及间隔分箱采样。近期同测点提供上次值及复访间距，适配器预测相对于上次值的增量，否则预测绝对值分箱。归一化尺度和裁剪范围按训练测点估计。训练数据中的总召唤 QOI 候选为 20。
- **事务约束**按生成历史检查总召唤的同地址请求、确认、召唤数据与结束，检查时钟同步的请求与确认，并在接近 TCP 包数预算边界时限制未结束事务。合法候选由模型打分并采样。生成报告记录约束移除的概率以及被屏蔽的最高分候选数。
- **协议编码**沿用 `sandi2.codec`、APCI 序号计算和 `TcpFlowBuilder`。编码器按事件间隔推导 PCAP 时间，按模拟时钟推导 CP56Time2a，103 确认回显请求时间。编码器还计算 VSQ 数量、长度、N(S)/N(R)、TCP Seq/Ack 和校验和。匿名端点从训练端点列表取样。握手、STARTDT、关闭共占 8 包。中文指令适配器解释包数。整条 PEFT 生成路径绕过 Session Planner。

## 留出预测

从 9,056 个具有 64 条上下文的测试位置中，8,945 个目标的包型在本站训练词表内。固定采样 4,096 个共同位置。间隔和逐点误差使用真实下一包的布局，逐点误差仅统计 5–64 条事件内复访的 2,165 个模拟量读数，并按训练点位尺度归一化。

| 指标 | sandi2 | 同架构冻结 | LoRA |
|---|---:|---:|---:|
| 包型 NLL | 2.202 | 1.858 | 1.830 |
| 包型 Top-1 | 57.9% | 62.1% | 62.3% |
| 间隔 MAE（ms） | 1.534 | 1.333 | 1.331 |
| 逐点数值标准化 MAE | 0.0448 | 0.0537 | 0.0531 |
| TypeID 34 数值 MAE（原始单位） | 194.4 | 274.6 | 267.2 |
| TypeID 36 数值 MAE（原始单位） | 8.86 | 8.82 | 8.83 |

LoRA 包型 NLL 在打乱除最后一条之外的历史后为 2.340，仅用末 4 条为 2.043。置零数值和间隔摘要，保留事务特征时为 1.838。仅置零事务特征时为 1.843。与相同训练预算的冻结对照相比，LoRA 对包型预测的额外收益较小，间隔误差基本相同。结果见 `teacher.json`。

## PCAP 回读

固定匿名站点 6 和种子 927–930，每个引擎生成四条独立连接，每条 500 包。TShark 校验 TCP 流、包数、每包已解码 APDU 长度和全部 ASDU TypeID，并筛查畸形、重传、丢段及异常校验和。两组 500 包样本全部通过。回归另覆盖 8、17、16 包的三条连接。

只传入中文指令和输出文件时，默认种子 20261115 生成的 `default-500.pcap` 含 240 条 TypeID 36、40 条 TypeID 34、2 条 TypeID 103。该文件生成了一次时钟同步，在相同命令下换用验收种子 927 则产生一次 25.9 ms 的完整总召唤。

| 读盘指标 | SANDI 留出段 | sandi2 | LoRA |
|---|---:|---:|---:|
| TypeID 34 在 34/36 中的占比 | 21.5% | 14.5% | 14.8% |
| 包间隔中位数（ms） | 2.736 | 2.693 | 2.666 |
| 同一 34/36 测点复访中位数，整段（ms） | 14.76 | 21.96 | 16.32 |
| 同一测点复访 P90，整段（ms） | 74.71 | 425.44 | 199.02 |
| 同一测点复访 P90，64 包窗口（ms） | 42.07 | 113.99 | 44.89 |
| 同一测点绝对变化中位数，64 包窗口 | 1.00 | 1.00 | 1.05 |
| 同一测点绝对变化 P90，64 包窗口 | 27.00 | 3.03 | 1.94 |

四次配对生成合并后，按 TypeID 分布计算的 Jensen–Shannon 距离为 PEFT 0.085、基线 0.096。单个种子 927 方向相反，分别是 0.148、0.070。种子 928 没有采样到总召唤。真实留出段和生成段的长尾分位数受流持续时间及窗口截断影响。混合类型的绝对变化使用原始单位，并受两种测量类型占比影响。

PEFT 的 9 次总召唤全部形成同地址的请求、确认、COT 20 数据与结束。基线的 5 次请求中只有 1 次完成，另有 68 条孤立召唤数据 ASDU。PEFT 的完成耗时中位数为 20.60 ms，最大 199.18 ms，真实留出段 78 次完整事务分别为 11.90 ms、42.46 ms。留出段数据部分从流中截取，部分命令跨可见片段。事务阶段输入参与预测，顺序完整性由生成时的约束保证。生成文件中 12 次时钟同步均配对，确认回显由编码器保证。

TypeID 30 在原切分的验证和测试段均缺席，且其训练出现位置只涉及匿名站点 1 和 3。空历史的配对验收固定站点 6，因此自然产出七种。额外的 `rare_probe` 用站点 1 的 64 条训练段真实历史进行续写，写盘只包含生成事件和连接控制包。TShark 在这份 500 包文件中解出了全部八种 TypeID，其中 TypeID 30 有 7 条 ASDU。这项实验核验条件续写和编码覆盖。
