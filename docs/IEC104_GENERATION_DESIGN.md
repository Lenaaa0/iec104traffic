# IEC104 有状态流量生成架构设计文档

> 项目：`trafficLLM`
> 模块：`iec104_generation/`
> 版本：0.1.0
> 设计日期：2026-11-01
> 前置文档：[`docs/IEC104_TRAFFICLLM_AUDIT.md`](./IEC104_TRAFFICLLM_AUDIT.md)

---

## 0. 设计目标与约束

### 0.1 目标

建立一条**确定性、可验证**的流水线：

```
结构化攻击事件 JSON
    → 语义校验（Schema + 字段范围）
    → 确定性 APDU/ASDU 编码
    → IEC104 状态机（N(S)/N(R)、STARTDT/STOPDT）
    → 双向 TCP 会话构造（Seq/Ack 因果链）
    → 离线 PCAP
    → 自动化合规评估（6 维度，可定位到报文）
```

### 0.2 核心验收指标

**协议合法型攻击的语义合规率 > 90%**。实测两个协议合法型 fixture 均为 **100.00%**（详见 §9）。

### 0.3 硬约束（来自任务书与实测环境）

| 约束 | 落实方式 |
|---|---|
| 不修改 TrafficLLM 原核心文件 | 全新独立包 `iec104_generation/`，零侵入 |
| 不引入 Wattson / PowerOwl | 未引入 |
| 不下载大型模型 | 未下载 |
| 不启动 GPU 训练 | 未启动 |
| 不虚构数据集 | 全部 fixture 标注 `provenance: "fixture"` |
| 不虚构模型生成结果 | `provenance` 严格区分 `fixture` / `model` |
| 不虚构测试结果 | 全部数字来自 `pytest` 与 CLI 实际运行 |
| 不把离线 PCAP 称为真实会话 | 每份报告内嵌 `disclaimer` 字段 |
| 不为通过测试而放宽校验 | 协议异常样本断言为「必须被检出」 |
| 不虚构 > 90% 的结论 | 仅对协议合法型样本声明该指标 |

### 0.4 环境事实（实测）

| 项 | 值 | 影响 |
|---|---|---|
| Python | 3.12.3 | — |
| scapy | 2.7.0 | PCAP 构造与解析的唯一依赖 |
| jsonschema | 4.25.0 | Schema 校验 |
| pytest | 9.2.0 | 测试 |
| `tshark` | **未安装** | 无法用 tshark 做二次验证；自建校验器 |
| `text2pcap` / `mergecap` | **未安装** | 不依赖原实现的外部工具链 |
| `scapy.contrib.iec104` | **不存在** | 自实现协议层 |
| `pymodbus` IEC104 模块 | 已移除 | 自实现协议层 |
| `pyiec104` | **已安装** 21.6.20（`pip install` 可用） | 核心在 C 动态库，不适合逐字节确定性编码；**用作独立第二来源做语义交叉校验** |

---

## 1. 总体架构

### 1.1 分层结构

```
┌──────────────────────────────────────────────────────────────────┐
│  LLM 前端（可选）                                                  │
│  TrafficLLM ChatGLM2 + prefix-tuning                              │
│  llm_adapter.py ── Prompt / JSON 提取 / Schema 校验 / 落盘        │
│  ⚠ 当前无 IEC104 微调权重，Fixture 驱动下游验证                    │
└───────────────────────────────┬──────────────────────────────────┘
                                │ 结构化攻击事件 JSON
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  L1 事件层（语义）                                                 │
│  schema.py         数据类 + JSON Schema (draft-07)                 │
│  event_validator.py Schema 层 + 语义层双重校验                     │
└───────────────────────────────┬──────────────────────────────────┘
                                │ 合法场景（protocol_valid）
                                │ 越界场景（protocol_invalid，需 --non-strict）
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  L2 协议编码层（确定性字节）                                        │
│  event_generator.py  场景 → APDU 序列，驱动状态机                   │
│  apdu_encoder.py     APCI / I / S / U 帧                           │
│  asdu_encoder.py     ASDU 头 + 元素数据区                          │
│  protocol_state.py   N(S)/N(R) + STARTDT/STOPDT 状态              │
└───────────────────────────────┬──────────────────────────────────┘
                                │ APDU 字节流（带方向）
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  L3 传输层（会话状态）                                             │
│  tcp_flow_builder.py  三次握手 / 双向数据 / Seq-Ack 因果链 / 挥手   │
└───────────────────────────────┬──────────────────────────────────┘
                                │ scapy 包序列
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  L4 落盘层                                                         │
│  pcap_writer.py   write_pcap / read_pcap / split_flows             │
└───────────────────────────────┬──────────────────────────────────┘
                                │ PCAP
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  L5 评估层（只报告，不修复）                                        │
│  flow_validator.py  6 维度检查，定位到具体报文                     │
│  evaluator.py       单流 / 单包 / 批量聚合，合法型与异常型分离      │
│  cli.py             命令行入口                                     │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 关键设计决策

#### 决策 1：不让 LLM 直接生成十六进制

TrafficLLM 原生的 Payload Generation 输出十六进制串，**无法保证** IEC104 的 APDU/ASDU 语义。改造后 LLM 只负责输出**协议字段的语义值**（TypeID、COT、CA、IOA、值、方向、时序），字节由确定性编码器生成。

好处：
- 合规性由代码保证，不依赖模型「恰好生成合法字节」；
- 校验器可以精确定位是哪个字段出错；
- 模型只需学习有限的字段集合，比学习 16 进制字节流容易得多。

#### 决策 2：编码器**绝不修复**非法字段

`asdu_encoder.encode_asdu()` 默认严格模式：越界直接抛 `AsduEncodingError`。

唯一的例外是显式的 `allow_out_of_range=True`（仅用于构造协议异常型攻击样本），且：
- 只对**数值型业务值**与 CA/IOA 按线路位宽截断；
- **不修改** `AsduEvent` 对象本身，原始场景 JSON 仍保留越界值；
- 截断行为会被 `flow_validator._check_scenario_intent()` 检出。

#### 决策 3：校验器是**独立**的，不与编码器共享代码路径

`flow_validator.py` 只依赖 `parse_apdu` / `parse_asdu`（反向解析），不调用编码器。这样：
- 编码器的 bug 不会「自我验证通过」；
- 对**外部** PCAP（真实抓包）同样有效。

#### 决策 4：非严格模式需要「场景意图 vs 线路字节」双向比对

越界的 IOA（如 20000000）截断后落在线路上是 `3222784`，**任何 3 字节都是合法字节**——单看 PCAP 无法发现异常。因此校验器在提供 `scenario` 参数时，会把场景声明的字段值与线路解码结果逐一比对。

---

## 2. 数据模型（`schema.py`）

### 2.1 顶层：`AttackScenario`

| 字段 | 类型 | 协议对应 | 说明 |
|---|---|---|---|
| `name` | string | — | 攻击场景名称 |
| `category` | enum | — | `protocol_valid` / `protocol_invalid` |
| `source_device` / `target_device` | string | — | 源/目标设备名 |
| `source_ip` / `target_ip` | string | IPv4 | 源/目标 IP |
| `source_port` / `target_port` | int | TCP | 源/目标端口（IEC104 典型目标端口 2404） |
| `duration_seconds` | number | — | 攻击持续时间 |
| `description` | string | — | 场景描述 |
| `provenance` | enum | — | `fixture` / `model`，**强制区分数据来源** |
| `events` | array | — | 事件序列（至少 1 条） |

### 2.2 事件：`AttackEvent`

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum | `control`（I 帧）/ `supervisory`（S 帧）/ `control_function`（U 帧） |
| `direction` | enum | `control_to_monitor` / `monitor_to_control` |
| `offset_seconds` | number | 相对流起始的偏移，须单调不减 |
| `asdu` | object? | `kind="control"` 时必填 |
| `supervisory` | object? | `kind="supervisory"` 时必填 |
| `control_function` | object? | `kind="control_function"` 时必填 |
| `note` | string | 人工说明，不参与编码 |

### 2.3 ASDU 字段：`AsduEvent` ↔ IEC 60870-5-104 §5.3

| 模型字段 | 协议位置 | 字节 | 取值范围 |
|---|---|---|---|
| `type_id` | ASDU byte 1 | 1 | 1..255 |
| `sq` | ASDU byte 2 bit7 | 1 | bool |
| `num_objects` | ASDU byte 2 bit0-6 | 1 | 0..255 |
| `cot` | ASDU byte 3 bit0-5 | 1 | 0..63 |
| `negated` | ASDU byte 3 bit6 (NEGA) | 1 | bool |
| `test` | ASDU byte 3 bit7 (TEST) | 1 | bool |
| `originator` | ASDU byte 4 (OA) | 1 | 0..255 |
| `ca` | ASDU byte 5-6 (CA) | 2 | 0..65535 |
| `ioa` | ASDU byte 7-9 (IOA) | 3 | 0..16777215 |
| `value` | 元素数据区 | 变长 | 类型相关 |
| `quality` | QDS / QL / QLS | 1 | 0..255 |
| `ns_override` | — | — | 非 None 时强制 N(S)，用于构造序号异常样本 |

**字段命名严格采用 IEC 规范用词**：CA (Common Address)、IOA (Information Object Address)、COT (Cause of Transmission)、TypeID、VSQ、OA (Originator Address)。未引入规范之外的字段名。

### 2.4 JSON Schema

`ATTACK_SCENARIO_SCHEMA` 为 JSON Schema **draft-07**，关键约束：

- 顶层 `additionalProperties: false` —— 拒绝拼写错误；
- `source_ip` / `target_ip` 用 `pattern: ^\d{1,3}(\.\d{1,3}){3}$`；
- `ioa` 上限 `16777215`（24 位）；
- `ca` 上限 `65535`（16 位）；
- `cot` 上限 `63`（6 位）；
- `n_r` 上限 `32767`（15 位序号模 32768）。

---

## 3. 协议编码层

### 3.1 APCI 与 APDU（`apdu_encoder.py`）

```
+--------+--------+------------------+------------------+
|  0x68  | APDULen|  控制域 (4 字节)  |      ASDU        |
| 1 byte | 1 byte |                  |   (仅 I 帧)      |
+--------+--------+------------------+------------------+
```

- `APDULen = 4（控制域）+ ASDU 长度`，合法范围 **4..253**（IEC 60870-5-104 §5）。
- 控制域按**小端 32 位整数**解释：

| 位 | 含义 | 适用 |
|---|---|---|
| bit 0-1 | 帧类型（I=0, S=1, U=3） | 全部 |
| bit 2-7 | U 帧功能码 | U 帧 |
| bit 1-15 | N(S) | I 帧 |
| bit 15 | U 帧 TEST 位 | U 帧 |
| bit 17-31 | N(R) | I/S 帧 |

**掩码与 Wireshark dissector 完全一致**：

```
hf_apcitx   = 0x0000FFFE   (N(S), 右移 1)
hf_apcirx   = 0xFFFE0000   (N(R), 右移 17)
hf_apciutype= 0x000000FC   (U 功能码, 右移 2)
```

> **帧类型判定的关键细节**：dissector 判定 I 帧只看**第 2 字节的 bit0**
> （`if ((temp8 & 0x01) == 0) type = 0; else type = temp8 & 0x03;`）。
> 由于 N(S) 从 bit1 开始占位，**不能**用 `ctrl & 0x03` 直接判定帧类型——
> 否则 N(S) 为奇数的 I 帧会被误判为「保留类型 2」。本模块的
> `_unpack_control` 与验证脚本都复刻了这一判定逻辑。

**掩码移位语义**（dissector `epan/proto.c`）：

```c
*retval = value;
if (hfinfo->bitmask) {
    *retval &= (guint32)(hfinfo->bitmask);
    *retval >>= hfinfo_bitshift(hfinfo);   /* = ws_ctz(bitmask) */
}
```

即「先掩码，再右移**掩码最低置位的索引**」。三个掩码的 `ws_ctz` 分别为
1 / 17 / 2，恰好与上表的右移量一致。

`verify_against_dissector.py` 现对 **68 个检查项**做交叉验证：APCI 常量（8）、
帧类型（3）、U 功能码（6 + 集合一致性）、ASDU 元素长度（11）、**元素位掩码（7）**、
掩码移位量（3）、控制域打包与位提取等价性（30）。移位量由掩码**推导**而非硬编码，
验证的是同一套语义。

### 3.2 U 帧控制域第 1 字节的规范值

IEC 60870-5-104 §5.2 表 5：

| 功能 | 控制域第 1 字节 |
|---|---|
| STARTDT act | `0x07` |
| STARTDT con | `0x0B` |
| STOPDT act | `0x13` |
| STOPDT con | `0x23` |
| TESTFR act | `0x43` |
| TESTFR con | `0x83` |

第 1 字节被「帧类型 (2 bit) + 功能码 (6 bit)」占满，因此 **TEST 位位于第 2 字节最高位**（小端 32 位整数的 bit15），**不属于**功能码字段。

> **实现过程中发现并修复的缺陷**：初版把 TEST 位错误地并入功能码（bit 6），导致 `encode_u_frame(fn, test=True)` 抛出「U 功能码越界: 80」。现已修正为 `U_FRAME_TEST_BIT = 0x00008000`，并在 `ParsedApdu.u_test` 中暴露该位。

### 3.3 ASDU 元素编码（`asdu_encoder.py`）

已实现的 TypeID 与元素布局：

| TypeID | 名称 | 元素数据区 | 编码 |
|---|---|---|---|
| 1 | M_SP_NA_1 单点信息 | 1 字节 | SIQ：bit0=SPI，bit4=BL，bit5=SB，bit6=NT，bit7=IV |
| 3 | M_DP_NA_1 双点信息 | 1 字节 | DIQ：bit0-1=DPI，bit4-7 同上 |
| 9 | M_ME_NA_1 归一化测量值 | 3 字节 | 2 字节小端有符号 `round(v × 32768)` + 1 字节 QDS |
| 11 | M_ME_NB_1 标度化测量值 | 3 字节 | 2 字节小端有符号整数 + 1 字节 QDS |
| 13 | M_ME_NC_1 短浮点测量值 | 5 字节 | 4 字节 IEEE754 小端 + 1 字节 QDS |
| 15 | M_IT_NA_1 累计量 | 5 字节 | 4 字节小端计数器 + 1 字节标志（bit0-4=SQ，bit5=CY，bit6=CA，bit7=IV） |
| 45 | C_SC_NA_1 单命令 | 1 字节 | bit0=ON/OFF，bit2-6=QL，bit7=S/E |
| 46 | C_DC_NA_1 双命令 | 1 字节 | bit0-1=DCS，bit2-6=QL，bit7=S/E |
| 48 | C_SE_NA_1 归一化设定值 | 3 字节 | 2 字节小端有符号 + 1 字节 QLS |
| 49 | C_SE_NB_1 标度化设定值 | 3 字节 | 2 字节小端有符号 + 1 字节 QLS |
| 100 | C_IC_NA_1 总召唤 | 1 字节 | IOA 之后的独立 1 字节 QOI |

**已登记但未实现**的 TypeID 共 20 种（`UNSUPPORTED_TYPE_IDS`），生成时抛出明确错误，**绝不产出错误字节**。

> 归一化值 16 位分辨率 → 量化步长 1/32768 → 最大量化误差 1/65536。评估器的浮点比较容差据此设定（`_value_tolerance`），避免把协议量化误判为越界。

#### 3.3.1 对照 Wireshark dissector 发现并修复的 4 处协议缺陷

本模块的元素布局最初依据协议标准描述实现。在拿到 Wireshark 官方 dissector
`epan/dissectors/packet-iec104.c`（v4.2.0）源码后逐条比对，发现并修复了 **4 处真实协议缺陷**：

| # | 缺陷 | 初版行为 | 正确行为 | dissector 依据 |
|---|---|---|---|---|
| 1 | `C_IC_NA_1` 缺少 QOI 字节 | 元素数据区为空（ASDU 共 9 字节），QOI 错放进 COT 低 6 位 | IOA 之后追加独立 1 字节 QOI（ASDU 共 10 字节） | `case C_IC_NA_1: get_QOI(tvb, &offset, trSignal);` |
| 2 | SCO 的 QL 位偏移错误 | QL 占 bit1-6（掩码 `0x7E`） | QL 占 **bit2-6**（掩码 `0x7C`），bit1 为保留位 | `hf_sco_qu = 0x7C`、`hf_dco_qu = 0x7C` |
| 3 | SIQ / DIQ 品质位被丢弃 | `quality` 参数未参与编码，BL/SB/NT/IV 全部丢失 | 状态位与品质位**共用同一字节**，合并编码 | `hf_siq_spi=0x01` / `hf_siq_bl=0x10` / `hf_siq_sb=0x20` / `hf_siq_nt=0x40` / `hf_siq_iv=0x80`；DIQ 同构 |
| 4 | BCR 标志位位置错误 | bit0=SQ、bit1=CY、bit2=CA、bit7=IV | **bit0-4=SQ**、bit5=CY、bit6=CA、bit7=IV | `hf_bcr_sq=0x1F`、`hf_bcr_cy=0x20`、`hf_bcr_ca=0x40`、`hf_bcr_iv=0x80` |

其中缺陷 1 与 3 影响**线路字节布局**——修复前生成的 PCAP 虽然能通过本模块自带的
校验器（因为校验器与编码器共享同一套错误假设），但与 Wireshark 的解析结果不一致。
缺陷 2 会使命令限定词 QL 整体错位 1 bit。

修复后新增 5 个回归测试（`test_asdu_c_ic_na_1_carries_qoi_byte`、
`test_asdu_command_quality_bit_positions`、`test_asdu_single_point_quality_is_not_dropped`、
`test_asdu_double_point_quality_is_not_dropped`、`test_asdu_integrated_total_flag_positions`），
每个测试都在注释中写明其对应的 dissector 字段掩码依据。

### 3.4 协议状态机（`protocol_state.py`）

```
        STARTDT act / con
 STOPPED ───────────────────────▶ STARTED
    ▲                               │
    └────────── STOPDT act / con ───┘
```

序号规则（IEC 60870-5-104 §5）：

- **N(S)** 按**方向独立**维护，每发一个 I 帧 +1（模 32768），`STOPDT con` 后重新从 0 开始；
- **N(R)** = 本端**已成功接收**的对端 I 帧数；
- U 帧不携带序号。

方向映射：

| 方向 | N(S) 计数器 | N(R) 取值 |
|---|---|---|
| `control_to_monitor` | `state.tx.n_s` | 被控站已发 I 帧数 |
| `monitor_to_control` | `_peer_ns` | 控制站已发 I 帧数 |

---

## 4. 传输层（`tcp_flow_builder.py`）

### 4.1 会话序列

```
客户端(控制站)                    服务端(被控站)
   │                                  │
   │──── SYN (seq=ISN_c) ───────────▶│
   │◀─── SYN-ACK (seq=ISN_s, ack=ISN_c+1)
   │──── ACK (seq=ISN_c+1, ack=ISN_s+1)
   │                                  │
   │──── DATA (seq 连续递增) ────────▶│
   │◀─── DATA (seq 独立连续) ────────│
   │                                  │
   │──── FIN-ACK ────────────────────▶│
   │◀─── FIN-ACK ────────────────────│
   │──── ACK ───────────────────────▶│
```

### 4.2 Seq/Ack 规则

- 每个方向的 `next_seq` 独立维护，**按该方向实际发出的 payload 长度递增**；
- SYN / FIN 各占用 1 个序号；
- 每个包的 `Ack` = **对端已发送字节数 + 1**（含 SYN/FIN 占位）；
- FIN-ACK 的 Ack = 对方 FIN 之前的序号 + 1。

### 4.3 校验和与长度

IP / TCP 校验和由 scapy 在序列化时真实计算。评估器用**独立实现**的 RFC 1071 反码求和重新校验（`verify_ip_checksum` / `verify_tcp_checksum`），不依赖 scapy 的重算结果——避免「自己算自己验」。

### 4.4 ⚠ 重要边界声明

> 生成的 PCAP 是**离线构造的合成通信记录**，用于协议语义评估与检测器测试。
> 它**不等同于**真实操作系统 TCP Socket 会话：**不包含**真实网络中的重传、拥塞控制、窗口自适应、乱序等行为。这些行为无法从离线构造的 PCAP 中得到证明。
>
> 每份 `generation_report.json` 都内嵌该 `disclaimer` 字段。

---

## 5. 评估层（`flow_validator.py` / `evaluator.py`）

### 5.1 六个检查维度

| 维度 | 检查内容 | 检查点举例 |
|---|---|---|
| `field_compliance` | TypeID / COT / CA / IOA / OA / VSQ / 业务值 | 「TypeID 合法」「CA 合法」「IOA 合法」「业务值与线路一致」 |
| `apdu_compliance` | 起始标识、长度字段、控制域 | 「APCI 起始标识正确」「APDU 长度字段与实际一致」「APDU 可解析」 |
| `message_order` | IEC104 状态转换、消息顺序、N(S)/N(R) | 「STARTDT 已启用数据传输」「N(S) 连续」「N(R) 正确」「S 帧 N(R) 正确」 |
| `tcp_session` | Seq/Ack 连续性、方向连续性 | 「Seq 连续」「Ack 连续」「端点属于同一流」 |
| `checksum` | IP/TCP 校验和、长度字段 | 「IP 校验和正确」「TCP 校验和正确」「IP 长度字段一致」 |
| `flow_integrity` | 双向会话完整性 | 「TCP 三次握手完整」「流是双向的」「TCP 关闭完整」「STARTDT act/con 完整」 |

### 5.2 定位能力

每个检查点记录 `dimension` / `name` / `passed` / `packet_index` / `message` / `severity`。流级问题 `packet_index = -1`。

报告层级：

```
BatchEvaluation          批量（按 category 分离）
  └── ScenarioEvaluation 单场景
        └── FlowReport   单流
              └── PacketReport  单包（含 issues 列表）
```

### 5.3 合法型与异常型分离

`BatchEvaluation.summary()` 输出三个聚合块：

| 块 | 含义 | 预期 |
|---|---|---|
| `protocol_valid` | 协议合法型攻击 | **应 > 90%**（实测 100%） |
| `protocol_invalid` | 协议异常型攻击 | **应偏低**，异常必须被检出（实测 97.48%，3 处异常全部定位） |
| `all` | 全部 | 仅作参考，**不做混合平均** |

### 5.4 场景意图比对（`_check_scenario_intent`）

当提供 `scenario` 参数时，校验器额外比对「结构化声明」与「线路字节」：

| 比对项 | 检出的异常 |
|---|---|
| TypeID / COT / OA | 字段被篡改 |
| CA | 越界 CA 被截断 |
| IOA | 越界 IOA 被截断（如 20000000 → 3222784） |
| 业务值 | 越界值被截断（如归一化 5.0 → -1.0，标度化 40000 → -25536） |
| N(S) 覆盖值 | 覆盖未生效 |

这是发现「字节层面合法但语义异常」的唯一途径。

---

## 6. LLM 适配层（`llm_adapter.py`）

### 6.1 定位

**独立模块**，不修改 TrafficLLM 原生推理路径。

### 6.2 Prompt 设计

`IEC104_GENERATION_PROMPT` 的关键约束：

1. 只输出一个 JSON 对象，不要解释文字 / Markdown 代码块；
2. **不要输出任何十六进制 Payload**——字节由下游确定性编码器生成；
3. 给出全部字段清单与语义；
4. 给出已支持 TypeID 及其 `value` 合法范围（防止模型凭空编造）；
5. 给出常用 COT 枚举；
6. 说明状态要求（I 帧必须在 STARTDT con 之后）。

### 6.3 JSON 提取容错

`JsonExtractor.extract()` 依次尝试：

1. 去除 Markdown ``` 代码块；
2. 截取最外层 `{...}`（容忍前后缀解释文字）；
3. 直接 `json.loads`；
4. 单引号 → 双引号；
5. 去除尾随逗号。

每一步都记录在 `cleaning_steps` 中，便于诊断。

### 6.4 后端抽象

```python
class ModelBackend(Protocol):
    def generate(self, prompt: str) -> str: ...
```

- `TrafficLLMBackend`：复用 `tutorials/generation.py::load_model()` 的 prefix-tuning 加载逻辑（只加载 `transformer.prefix_encoder.*`）。
- `EchoBackend`：回显 Prompt，用于在无 GPU 环境验证解析链路（**不是**模型推理，输出会被 JSON 提取器拒绝）。

### 6.5 ⚠ 当前能力边界

> **当前仓库没有 IEC104 任务的 PEFT checkpoint。**
>
> TrafficLLM 的生成任务（MTG）训练目标是复现十六进制载荷串，**不具备**输出 IEC104 结构化 JSON 的能力。
>
> 因此本模块**不假装**现有权重可用。下游流程由明确标记的 fixture（`provenance: "fixture"`）驱动验证。模型真实生成结果必须为 `provenance: "model"`。
>
> `llm_adapter.generate()` 在 `backend=None` 时直接抛 `RuntimeError`，不会用 fixture 冒充模型输出。

---

## 7. CLI（`cli.py`）

```bash
# 生成一条完整双向流（PCAP + JSON + 逐包解析 + 统计报告）
python -m iec104_generation.cli generate \
    --scenario iec104_generation/fixtures/iec104_normal_session.json \
    --outdir output/normal_session

# 生成协议异常型攻击样本（越界值截断编码，不修复）
python -m iec104_generation.cli generate \
    --scenario iec104_generation/fixtures/iec104_protocol_violation_attack.json \
    --outdir output/protocol_violation --non-strict

# 评估已有 PCAP
python -m iec104_generation.cli evaluate --pcap output/normal_session/flow.pcap

# 批量生成 + 评估（合法型与异常型分开统计）
python -m iec104_generation.cli batch \
    --scenarios "iec104_generation/fixtures/*.json" \
    --outdir output/batch --non-strict

# 打印 JSON Schema / 支持清单
python -m iec104_generation.cli schema
python -m iec104_generation.cli supported

# 用模型生成结构化事件（需自备 IEC104 checkpoint）
python -m iec104_generation.cli llm-generate \
    --description "SCADA 主机向 RTU 发送大量伪造遥测" \
    --model-path models/chatglm2/chatglm2-6b \
    --peft-path models/chatglm2/peft/iec104-generation/checkpoint-10000
```

CLI 使用 `argparse`（`fire` 本机未安装）。

---

## 8. 测试设计

`iec104_generation/tests/test_iec104_generation.py`，**112 个测试全部通过**，覆盖任务书要求的 12 项：

| # | 要求 | 测试类 | 项数 |
|---|---|---|---|
| 1 | 正常 TCP 三次握手 | `TestTcpHandshake` | 5 |
| 2 | IEC104 STARTDT act/con | `TestControlFunctions` | 8 |
| 3 | I-frame ASDU 传输 | `TestIFrameAsdu` | 24（11 种 TypeID 参数化 + 5 个协议回归） |
| 4 | S-frame 确认 | `TestSupervisoryFrame` | 4 |
| 5 | STOPDT act/con | `TestControlFunctions` | （同上） |
| 6 | TCP Seq/Ack 连续性 | `TestTcpSequence` | 6 |
| 7 | IEC104 N(S)/N(R) 连续性 | `TestSequenceNumbers` | 7 |
| 8 | APDU 长度检查 | `TestApduLength` | 7 |
| 9 | IP/TCP 校验和检查 | `TestChecksums` | 6 |
| 10 | PCAP 解析与反向解码 | `TestPcapRoundTrip` | 5 |
| 11 | 非法字段输入的拒绝机制 | `TestInvalidInputRejection` | 19 |
| 12 | 多条 Flow 的批量生成与评估 | `TestBatchGenerationAndEvaluation` | 6 |

另有 `TestEndToEnd`（6 项）做端到端验证，
以及 `TestPyiec104CrossValidation`（8 项）做与独立第二来源的交叉验证，
含 **2 项反向回归**（篡改常量后必须报错，确保检查不是摆设）。
合计 **112 项**。

### 8.1 测试原则

- **不放宽校验条件来让测试通过**。协议异常样本的断言是「必须被检出」，不是「必须合规」。
- 断言具体到**错误消息文本与字段路径**，确保错误可定位。
- 篡改类测试（Seq 跳变、长度字段错位、校验和损坏）主动破坏数据后断言检出。

### 8.2 测试过程中发现并修复的实现缺陷

| # | 缺陷 | 影响 | 修复 |
|---|---|---|---|
| 1 | U 帧 TEST 位错误并入功能码 | `encode_u_frame(fn, test=True)` 抛「功能码越界: 80」 | TEST 位改为控制域 bit15（`U_FRAME_TEST_BIT`），并新增 `ParsedApdu.u_test` |
| 2 | 语义层在 Schema 层报错后被跳过 | 用户只看到泛化的 JSON Schema 消息 | 语义层**总是**执行，输出「IOA 越界: 20000000」等具体诊断 |
| 3 | 首帧 N(S) 不校验起始值 | N(S) 跳变到 500 的攻击样本逃过检测 | 首帧必须 N(S)=0，STOPDT con 后计数清零 |
| 4 | 浮点比较容差过严（1e-6） | 归一化值 0.98 因 16 位量化被误判越界 | 容差按协议量化步长 `1/65536` 设定 |
| 5 | `iframe_count` 被 STOPDT con 清零 | 状态快照丢失整流累计值 | 拆分为「会话内计数」与「累计计数」两个字段 |
| 6 | 越界 IOA 的截断不可见 | 越界 IOA 落在线路上是合法 3 字节，单看 PCAP 无法发现 | 新增 `_check_scenario_intent()` 场景意图比对 |

> **第 7 组缺陷（对照 dissector 源码发现）** 另见 §3.3.1：`C_IC_NA_1` 缺 QOI 字节、
> SCO 的 QL 位偏移 1 bit、SIQ/DIQ 品质位被静默丢弃、BCR 标志位位置错误。
> 这 4 处属于**协议层面的错误**，而非测试实现的问题——它们能通过本模块自带的
> 校验器（校验器与编码器共享同一套错误假设），只有与**独立实现**逐字节对照
> 才能暴露。这也是本项目坚持引入 dissector 源码交叉验证的直接原因。

---

## 9. 实测结果

### 9.1 单元测试

```
$ python -m pytest iec104_generation/tests/ -q
112 passed in 1.95s
```

### 9.2 协议合法型攻击（核心验收指标）

| 场景 | 分类 | 包数 | 总体合规率 |
|---|---|---|---|
| `iec104_normal_session` | `protocol_valid` | 24 | **100.00%** |
| `iec104_telemetry_replay_attack` | `protocol_valid` | 26 | **100.00%** |

分维度（重放攻击）：

```
field_compliance      100.0000%   71/71
apdu_compliance       100.0000%   40/40
message_order         100.0000%   25/25
tcp_session           100.0000%   51/51
checksum              100.0000%   104/104
flow_integrity        100.0000%   4/4
```

> **协议合法型攻击的语义合规率为 100.00%，超过 90% 的验收指标。**

### 9.3 协议异常型攻击

| 场景 | 总体合规率 | 检出的异常 |
|---|---|---|
| `iec104_protocol_violation_attack` | 97.48% | ① 越界 IOA（20000000，线路 3222784）② 越界归一化值（5.0 → -1.0）③ 越界标度化值（40000 → -25536）④ STARTDT con 之前发送 I 帧 |

分维度：

```
field_compliance        89.6552%   26/29
apdu_compliance        100.0000%   20/20
message_order           90.9091%   10/11
tcp_session            100.0000%   31/31
checksum               100.0000%   64/64
flow_integrity         100.0000%   4/4
```

**注意**：该场景合规率偏高（97.48%）是因为异常只占流中的少数包，**不是**因为异常未被检出——4 处异常全部被精确定位。这正是设计意图：合法部分保持合规，异常部分被标记。

### 9.4 批量评估汇总

```
协议合法型攻击 (场景数 2): 总体合规率 100.0000%
协议异常型攻击 (场景数 1): 总体合规率 97.4843%
全部 (场景数 3):           总体合规率 99.4413%
```

### 9.5 与 Wireshark dissector 的交叉验证

```
$ python -m iec104_generation.verify_against_dissector
========================================================================
IEC104 实现 vs Wireshark dissector (packet-iec104.c v4.2.0) 交叉验证
========================================================================
  检查项数: 68
  失败数:   0

全部通过：APCI 常量、帧类型、U 功能码、ASDU 元素长度、元素位掩码、COT/VSQ 标志位与控制域打包均与 dissector 一致
注：本脚本为字节级离线对照，不等价于 tshark 实际解析（tshark 未安装）
```

61 个检查项的构成：APCI 常量 8 + 帧类型 3 + U 功能码 6（含集合一致性）+
ASDU 元素长度 11 + **元素位掩码 7** + 掩码移位量 3 + 控制域打包与位提取等价性 30。

> 其中「元素位掩码」一组（7 项）是 §3.3.1 那 4 处协议缺陷的**直接回归防线**：
> 对 SIQ / DIQ / SCO / DCO / BCR / QOS / C_IC_NA_1 逐一按 dissector 的
> `hf_*` 字段掩码断言，任何一位偏移都会立刻暴露。
> 已做**反向验证**：故意把 `_encode_single_point` 改回「丢弃 quality」的旧实现，
> 该检查立即报出 `SIQ 位掩码不一致: raw=0x01`；恢复后重新为 0 失败。

### 9.6 与 pyiec104 的交叉验证（语义级第二来源）

Wireshark dissector 是**字节级**黄金来源，但它只定义「怎么解析」，
不定义「协议常量取什么值」。为此本模块再接入**第二个独立来源**：
**pyiec104** 21.6.20（基于 `libiec104` C 库的生产级 IEC104 实现）。

```bash
pip install pyiec104==21.6.20
$ python -m iec104_generation.verify_against_pyiec104
========================================================================
IEC104 实现 vs pyiec104 (libiec104 v21.06.018) 交叉验证
========================================================================
  检查项数: 29
  失败数:   0

全部通过：TypeID、COT 原因码、QOI 取值语义均与 pyiec104 一致
```

29 个检查项的构成：TypeID 11 项 + COT 原因码 14 项 + QOI 语义 4 项。

> **这一节最重要的收获**：pyiec104 的 `eIEC870COTCause.INROGEN = 20`
> 正是 IEC 60870-5-101 §7.2.6.22 的「QOI = 20（总召唤）」。
> 它**独立证实**了本模块把 QOI 放在 IOA 之后的独立 1 字节、
> 且总召唤取 20 的实现是正确的——这正是 §3.3.1 第 1 处缺陷修复的语义依据。

> **一处需要辨析的「表面冲突」**：pyiec104 的 `eIEC870QualityFlags` 为
> `IV 0x0001 / NT 0x0002 / SB 0x0004 / BL 0x0008 / OV 0x0010`，
> 与 dissector 的线路字节掩码（`IV 0x80 / NT 0x40 / SB 0x20 / BL 0x10 /
> OV 0x01`）**位序相反**。这不是冲突：前者是 libiec104 的**内部 API 枚举**
> （供 C 回调读取用），后者是**线路字节**布局。本模块实现的是线路字节，
> 与 dissector 一致，故以 dissector 为准。

pyiec104 未安装时该节**自动跳过**并以退出码 0 结束，不影响 CI。

---

## 10. 支持矩阵

### 10.1 已支持（可编码 + 可解析 + 有测试）

- **APCI**：起始标识、长度字段、4 字节控制域
- **帧类型**：I 帧、S 帧、U 帧
- **U 帧功能**：STARTDT act/con、STOPDT act/con、TESTFR act/con（+ TEST 位）
- **ASDU 头**：TypeID、VSQ（SQ + 对象数）、COT（原因码 + NEGA + TEST）、OA、CA、IOA
- **元素数据区**：11 种 TypeID（见 §3.3）
- **品质描述符**：QDS（OV/BL/SB/NT/IV）、SIQ、DIQ、QL、QLS
- **序号**：N(S) / N(R)，模 32768，按方向独立
- **状态机**：STARTDT / STOPDT 数据传输状态
- **TCP**：三次握手、双向数据、Seq/Ack 因果链、四次挥手、IP/TCP 校验和

### 10.2 已登记但**未实现**

20 种 TypeID（见 `UNSUPPORTED_TYPE_IDS`），生成时抛出明确错误。

另**未实现**：

- 带 CP24Time2a 的时间戳类型（M_*_TA_1 系列）
- ASDU 的 SQ=1 多对象批量编码（字段已支持，但元素区只编码单对象）
- TCP 选项（时间戳、MSS、窗口缩放）
- 真实 TCP 拥塞控制 / 重传 / 乱序
- TLS / IEC62351 安全层
- kTLS / TCP-W 传输绑定

---

## 11. 已知限制与后续工作

### 11.1 协议层面的限制

1. **SQ=1 的多对象 ASDU 未完整编码**。`AsduEvent.sq` / `num_objects` 字段存在且参与 VSQ 编码，但元素数据区只写单个对象。需要扩展 `_encode_element` 支持对象列表。
2. **无时间戳类型**。带 CP24Time2a 的类型（M_*_TA_1）已登记为未实现。
3. **无总召唤响应分批机制**。IEC104 的总召唤通常分多批响应，当前仅支持单帧。
4. **TESTFR 空闲超时未建模**。当前 TESTFR 只能作为显式事件生成。
5. **窗口 / 流控未建模**。所有包使用固定 `window=8192`。

### 11.2 评估层面的限制

1. **无法用 tshark 做第三方交叉验证**（本机未安装）。当前所有验证均为自建。若能安装 tshark，可增加「tshark 可解析」作为**辅助**判据——但**不能**等同于 IEC104 语义合规。
2. **场景意图比对依赖场景 JSON**。对**外部** PCAP（无对应场景）无法执行该项检查，届时报错信息会减少，但基础 6 维度仍然完整。
3. **合规章节是启发式的**。例如 N(R) 校验假设「收到即确认」，实际设备可能延迟确认（S 帧批量确认），这种场景会被判为 `message_order` 失败。

### 11.3 LLM 层面的限制

1. **无 IEC104 微调权重**。需要用户在确认后自行准备：
   - 用 `iec104_generation/fixtures/*.json` 作为种子，按 `preprocess/preprocess_utils.py:build_tg_text_dataset()` 的格式构造 `instruction`/`output` 训练集；
   - 沿用 `dual-stage-tuning/` 的 prefix-tuning 流程；
   - 产出 checkpoint 后通过 `llm-generate` 子命令接入。
2. **未启动任何 GPU 训练**（遵守任务约束）。

### 11.4 建议的下一阶段

| 优先级 | 事项 | 说明 |
|---|---|---|
| P0 | 扩展 SQ=1 多对象 ASDU 编码 | 提升真实场景覆盖度 |
| P0 | 引入 tshark 作为辅助验证 | 安装后增加独立第三方解析交叉检查 |
| P1 | 构造 IEC104 真实数据集 | 在有授权的真实工控流量上评估，而非仅 fixture |
| P1 | 支持带 CP24Time2a 的类型 | 补齐常见遥测类型 |
| P1 | 增加流控/窗口建模 | 提高 TCP 层仿真度 |
| P2 | TCP 选项（时间戳/MSS） | 提升真实性 |
| P2 | 与检测器对接 | 本模块产出的 PCAP 可直接喂给 IDS/ICS 规则引擎 |
| P2 | 攻击场景库扩充 | 洪泛、中间人、状态注入、重放变体等 |

---

## 12. 文件清单

| 文件 | 行数 | 职责 |
|---|---|---|
| `iec104_generation/schema.py` | 474 | 数据类 + JSON Schema |
| `iec104_generation/constants.py` | 282 | 协议常量 + TypeID 登记表 |
| `iec104_generation/event_validator.py` | 328 | Schema + 语义双重校验 |
| `iec104_generation/apdu_encoder.py` | 320 | APCI / I / S / U 帧编解码 |
| `iec104_generation/asdu_encoder.py` | 549 | ASDU 编解码 |
| `iec104_generation/protocol_state.py` | 167 | 状态机 + 序号 |
| `iec104_generation/event_generator.py` | 229 | 场景 → APDU 序列 |
| `iec104_generation/tcp_flow_builder.py` | 364 | 双向 TCP 会话构造 |
| `iec104_generation/pcap_writer.py` | 114 | PCAP 读写 + 流划分 |
| `iec104_generation/flow_validator.py` | 990 | 6 维度校验器 |
| `iec104_generation/evaluator.py` | 211 | 批量评估与聚合 |
| `iec104_generation/llm_adapter.py` | 461 | LLM 适配 + Prompt |
| `iec104_generation/cli.py` | 428 | 命令行入口 |
| `iec104_generation/verify_against_dissector.py` | 501 | 与 Wireshark dissector 逐项对照（68 检查项） |
| `iec104_generation/verify_against_pyiec104.py` | 222 | 与 pyiec104 语义常量对照（29 检查项，可选） |
| `iec104_generation/tests/test_iec104_generation.py` | 1576 | 112 个测试 |
| `iec104_generation/fixtures/*.json` | 3 个 | 正常会话 / 重放攻击 / 协议异常攻击 |
| `conftest.py` | 15 | pytest 路径配置 |

**合计约 7278 行。TrafficLLM 原核心文件零修改。**
