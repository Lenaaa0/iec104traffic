# IEC104 流量生成系统 — 第三方独立验证与互操作测试报告

> 项目：`/root/autodl-tmp/users/zln/workspace/trafficLLM`
> 阶段：第二阶段（第三方独立验证与互操作测试）
> 执行日期：2026-11-01
> 核心目标：建立**可信的第三方独立验证链路**，而不是增加更多尚未经过独立验证的协议功能。

本报告全部结论均来自**实际执行结果**，不做推测性描述。任何未覆盖的项都在第 10 节明确列出。

---

## 0. 三种验证状态的定义与边界

本报告严格区分以下三种状态，**任何一种都不冒充另一种**：

| 状态 | 含义 | 验证手段 | 本阶段结论 |
|---|---|---|---|
| **① 内部协议验证通过** | 本模块自己的编码器 / 解析器 / 校验器自洽 | 112 项 pytest + 68 项 dissector 字节级对照 + 29 项 pyiec104 语义对照 | ✅ 通过 |
| **② 第三方离线 PCAP 解析通过** | Wireshark/TShark 作为**独立第三方协议解析器**离线解析 PCAP | TShark 3.6.2 实机解析 | ✅ 通过 |
| **③ 真实第三方客户端/服务端互操作通过** | 第三方 IEC104 实现通过**真实 TCP Socket** 建立连接并交换报文 | go-iec104 客户端/服务端 | ✅ 通过 |

### 关于状态 ② 的重要声明

> **TShark / Wireshark 是独立协议解析器，不是 IEC104 通信客户端。**
> 它离线解析 PCAP，**不建立任何 TCP 连接**，因此状态 ② **不能**被称为「客户端互操作」。
> 状态 ③ 必须由真正实现了 IEC104 客户端/服务端的第三方库来闭环。

### 关于状态 ③ 的抓包口径

本环境**没有 root 权限**，无法使用 `tcpdump` / `dumpcap` 抓取真实网卡流量（`CAP_NET_RAW` 不可用、无法加入 `wireshark` 用户组）。因此互操作会话的 PCAP 是：

* 在**真实 Socket 的每一个收发点同步记录报文字节**；
* 由这些**真实线路上传输过的字节**重建为 PCAP。

这类 PCAP **不是抓包工具的抓取结果**，但内容与真实通信逐字节等价，并因此可被 TShark 独立解析。报告与结果 JSON 中均以 `pcap_source` 字段显式标注这一口径，不混为一谈。

---

## 1. 测试环境与第三方实现版本

### 1.1 基础环境

| 项 | 实测值 | 取得方式 |
|---|---|---|
| OS | Ubuntu 22.04（Linux 5.15.0-78-generic） | `uname -a` |
| Python | 3.12.3 | `python3 --version` |
| scapy | 2.7.0 | `import scapy` |
| pytest | 9.2.0 | `pytest --version` |
| GCC | 11.4.0 | `gcc --version` |
| CMake | 3.22.1 | `cmake --version` |
| Go | **1.23.4** linux/amd64 | `go version` |

### 1.2 第三方独立解析器：TShark / Wireshark

| 项 | 实测值 |
|---|---|
| 版本 | **TShark (Wireshark) 3.6.2 (Git v3.6.2 packaged as 3.6.2-2)** |
| IEC104 dissector | **存在**，协议名 `IEC 60870-5-104` |
| 可执行文件 | `/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark` |
| 共享库路径 | `/root/autodl-tmp/users/zln/.local/opt/tshark/usr/lib/x86_64-linux-gnu` |

**安装方式说明（未擅自修改系统环境）**

系统初始状态**没有** `tshark` / `wireshark`，且当前用户无 root / 免密 sudo 权限。处理方式：

1. 用 `apt-get download`（非 root，不需要 root 权限）下载 Debian 包：
   `tshark`、`wireshark-common`、`libwireshark15`、`libwiretap12`、`libwsutil13`、`liblua5.2-0`、`libsmi2ldbl` 等；
2. 用 `dpkg-deb -x` 解包到**用户目录** `~/.local/opt/tshark/`；
3. 运行时通过 `LD_LIBRARY_PATH` 指向解包出的库目录。

**没有修改系统目录、没有改动 `/etc`、没有安装任何系统级服务。** 依赖存放在用户目录，**不依赖 `/tmp`**。

### 1.3 第三方 IEC104 实现：go-iec104

| 项 | 实测值 |
|---|---|
| 仓库 | `github.com/otfabric/go-iec104` |
| 模块路径 | `github.com/otfabric/go-iec104`（`go.mod` 声明 `go 1.23`） |
| **锁定版本** | **`v0.1.1`**（上游发布于 **2026-10-31T11:02:08Z**） |
| 许可证 | **MIT License**（Copyright (c) 2026 OT Fabric） |
| 依赖来源 | **上游正式发布版**（`go mod download github.com/otfabric/go-iec104@v0.1.1`），从本地 module cache 解析，离线可构建 |
| 编译产物 | `tests/interop/go_harness/interop-harness`（Go 1.23.4 编译，无警告、无错误） |
| 离线构建 | `GOPROXY=off GOFLAGS=-mod=mod` 下 `go build` 成功，无需网络 |

> **版本锁定说明**：harness 的 `go.mod` 直接 `require github.com/otfabric/go-iec104 v0.1.1`，**不使用** `replace` 指向本地副本，使验证结果可溯源到一个**不可变的上游发布制品**而非可变的本地检出。构建时模块从 `~/.../gopath/pkg/mod/` 解析，全程不依赖 `/tmp`，也不依赖运行时的网络访问。

**为什么选 go-iec104 而不是 lib60870-C**

* go-iec104 用 Go 标准库实现，无 C 运行时绑定问题，编译链完整可用；
* 许可证 MIT，无 copyleft 传染性顾虑；
* lib60870-C 亦具备 CMake / GCC 环境，但优先选择依赖更轻、构建更确定的一方，符合任务书「优先考虑 go-iec104」的要求。

### 1.4 关于 PyPI `libiec104`（Trial 版）

**本阶段未使用 Trial 版 libiec104 作为任何验证依赖。**

上一阶段遗留问题仍然成立：PyPI 分发的 `libiec104` 属于 Trial 版，`IEC104Create()` 返回 `-4502`，无法建立真实连接。本阶段改由 **go-iec104** 完整闭环真实互操作，不依赖 Trial 库。

---

## 2. 第一步检查：现有成果盘点

### 2.1 工作区状态

`/root/autodl-tmp/users/zln/workspace/trafficLLM` **不是 git 仓库**（`git status` → `fatal: not a git repository`），因此无法用 git diff 核对改动面。改用文件清单 + 时间戳核对：

* **TrafficLLM 原始核心文件零修改** —— 本阶段仅新增 `tests/interop/**` 与 `docs/IEC104_THIRD_PARTY_INTEROP_REPORT.md`；
* 未删除任何原有测试；`iec104_generation/tests/test_iec104_generation.py` 原样保留。

### 2.2 现有 IEC104 模块清单

| 文件 | 职责 |
|---|---|
| `iec104_generation/constants.py` | APCI / ASDU 常量、TypeID、COT、U 帧功能码 |
| `iec104_generation/schema.py` | `AsduEvent` / `SupervisoryEvent` / `ControlFunctionEvent` 数据模型 |
| `iec104_generation/apdu_encoder.py` | APCI 编码 / 解析（I/S/U 帧、N(S)、N(R)） |
| `iec104_generation/asdu_encoder.py` | ASDU 编码 / 解析（VSQ、COT、OA、CA、IOA、元素负载） |
| `iec104_generation/event_generator.py` | 场景 → 事件序列 |
| `iec104_generation/protocol_state.py` | 有状态协议机（STARTDT/STOPDT、序号推进） |
| `iec104_generation/tcp_flow_builder.py` | TCP 会话与 Flow 构造 |
| `iec104_generation/pcap_writer.py` | PCAP 落盘 |
| `iec104_generation/event_validator.py` | 事件级校验 |
| `iec104_generation/flow_validator.py` | 流级校验 |
| `iec104_generation/evaluator.py` | 合规率评估 |
| `iec104_generation/cli.py` | **生成器入口**（`generate` / `batch` / `evaluate` / `llm-generate` / `schema` / `supported`） |
| `iec104_generation/verify_against_dissector.py` | **字节级验证器入口**（68 项 + 内含 29 项 pyiec104 对照） |
| `iec104_generation/verify_against_pyiec104.py` | pyiec104 语义验证器入口（29 项） |

### 2.3 当前支持的 TypeID（11 种，全部经第三方独立验证）

| TypeID | 数值 | 名称 | 方向 |
|---|---|---|---|
| `M_SP_NA_1` | 1 | 单点信息 | 监视 |
| `M_DP_NA_1` | 3 | 双点信息 | 监视 |
| `M_ME_NA_1` | 9 | 归一化测量值 | 监视 |
| `M_ME_NB_1` | 11 | 标度化测量值 | 监视 |
| `M_ME_NC_1` | 13 | 短浮点测量值 | 监视 |
| `M_IT_NA_1` | 15 | 累计量 | 监视 |
| `C_SC_NA_1` | 45 | 单命令 | 控制 |
| `C_DC_NA_1` | 46 | 双命令 | 控制 |
| `C_SE_NA_1` | 48 | 归一化设定值命令 | 控制 |
| `C_SE_NB_1` | 49 | 标度化设定值命令 | 控制 |
| `C_IC_NA_1` | 100 | 总召唤命令 | 控制 |

### 2.4 COT / APDU 格式 / 攻击类型

**COT（传输原因）**：6 位原因码 + bit6 `NEGA`（否定确认）+ bit7 `TEST`（测试）。已验证的原因码包括
`SPONT(3)`、`INROGEN(20)`、`ACT(6)`、`ACTIVATED(7)`、`REQUEST(9)` 等。

**APDU 格式**（IEC 60870-5-104 §5）：

```
+--------+--------+------------------+------------------+
|  0x68  | APDULen|  控制域 (4 字节)  |      ASDU        |
| 1 byte | 1 byte |  小端 32 位     |  (仅 I 帧)      |
+--------+--------+------------------+------------------+
```

* `APDULen = 4（控制域） + ASDU 长度`，取值范围 `4..253`；
* 控制域 bit0/bit1：I=`0b00`、S=`0b01`、U=`0b11`；
* N(S) = bit1..15（15 位），N(R) = bit17..31（15 位）；
* U 帧功能码 = bit2..7，TEST 位 = bit15（**不属于**功能码字段）。

**攻击类型**（三类场景）：

| 场景 | 目录 | 性质 |
|---|---|---|
| 正常会话 | `output/iec104_normal_session/` | 协议合法 |
| 协议违规攻击 | `output/iec104_protocol_violation_attack/` | 故意包含非法字段 |
| 遥测重放攻击 | `output/iec104_telemetry_replay_attack/` | 协议合法，攻击性在语义层 |

### 2.5 PCAP 来源确认

| PCAP | 来源 |
|---|---|
| `output/iec104_normal_session/flow.pcap` 等三份 | **离线构造**（由 `pcap_writer.py` / `tcp_flow_builder.py` 生成，含完整 TCP 三次握手与 FIN） |
| `output/interop/test_a/test_a_session.pcap` | **真实 Socket 会话字节重建**（本阶段新增） |
| `output/interop/test_b/test_b_session.pcap` | **真实 Socket 会话字节重建**（本阶段新增） |
| `output/normal_session/flow.pcap` 等三份（旧目录） | 离线构造，**早期版本**，见第 9 节遗留问题 |

---

## 3. 第二步：TShark 独立解析结果

### 3.1 字段名的确定方式（未做任何猜测）

所有字段名均通过 **本机 TShark 版本的 `tshark -G fields` 实测取得**：

```
$ tshark -G fields | grep -E 'iec60870_104|iec60870_asdu'
```

本项目实测得到的字段缩写包括：

| 层次 | 字段缩写 |
|---|---|
| APCI | `iec60870_104.apdulen`、`iec60870_104.type`、`iec60870_104.tx`、`iec60870_104.rx`、`iec60870_104.utype`、`iec60870_104.data` |
| ASDU 头 | `iec60870_asdu.typeid`、`iec60870_asdu.sq`、`iec60870_asdu.numix`、`iec60870_asdu.causetx`、`iec60870_asdu.nega`、`iec60870_asdu.test`、`iec60870_asdu.oa`、`iec60870_asdu.addr`、`iec60870_asdu.ioa` |
| ASDU 元素 | `iec60870_asdu.qds`、`iec60870_asdu.siq`、`iec60870_asdu.diq`、`iec60870_asdu.normval`、`iec60870_asdu.scalval`、`iec60870_asdu.float`、`iec60870_asdu.qoi`、`iec60870_asdu.sco`、`iec60870_asdu.dco`、`iec60870_asdu.qos`、`iec60870_asdu.bcr.*` |

> **实测发现的字段名陷阱**：最初曾使用 `iec60870_asdu.negated`，TShark 报错 `Some fields aren't valid`。经 `-G fields` 实测，本版本注册的名字是 **`iec60870_asdu.nega`**（`nega` = NEGA 否定确认位）。所有字段名以实测为准。

### 3.2 已识别的 Wireshark dissector 缺陷（如实记录，不隐藏）

**发现**：`iec60870_104.type` 字段在 Wireshark 3.6.2 中存在**位偏移 bug**。

* 现象：无论 I / S / U 帧，`iec60870_104.type` 恒返回 `0x00`（实测全部报文均为 `0x00`）。
* **源码级证据**（下载 `wireshark-3.6.2` 的 `epan/dissectors/packet-iec104.c` 实测核对）：

  > 取证材料：`tests/interop/reference/wireshark-3.6.2_packet-iec104.c`
  > （3201 行，sha256 `bdc9363c375292afab197d39b4376035faf9cd30536e699f641f840d2c9a6d5e`）。
  > 该文件与本机安装的 TShark 3.6.2 二进制**逐字段交叉验证一致** —— `iec60870_asdu.nega` /
  > `causetx` / `numix` / `qoi` / `bcr.count` 等字段名及其 mask 在源码与 `tshark -G fields`
  > 实测输出中完全相同，确认取证的正是本机运行的 dissector 版本。

  ```c
  /* 第 2102-2104 行：dissector 自己判定帧类型，逻辑正确 */
  temp8 = tvb_get_guint8(tvb, Off + 2);
  if ((temp8 & 0x01) == 0)
      type = 0;
  else
      type = temp8 & 0x03;

  /* 第 2108-2111 行：加入协议树时位偏移错误 */
  if (type == I_TYPE)
      proto_tree_add_bits_item(it104tree, hf_apcitype, tvb, (Off + 2) * 8 + 7, 1, ENC_LITTLE_ENDIAN);
  else
      proto_tree_add_bits_item(it104tree, hf_apcitype, tvb, (Off + 2) * 8 + 6, 2, ENC_LITTLE_ENDIAN);
  ```

  ```c
  /* 第 2273-2275 行：hf_apcitype 的 mask 为 0x00（无掩码） */
  { &hf_apcitype,
    { "Type", "iec60870_104.type", FT_UINT8, BASE_HEX, VALS(apci_types), 0x00,
      "APCI type", HFILL }},
  ```

* **根因确认**：帧类型实际位于控制域**第 1 字节的最低 2 位**，对应位偏移应为 `(Off+2)*8 + 0`（I 帧 1 位）或 `+ 0`（S/U 帧 2 位）。当前写法用 `+7` / `+6`，即读的是 **bit7** / **bit6..bit7**，比正确位置**偏高 6 位**。由于 `hf_apcitype` 的 mask 是 `0x00`（不过滤），读到的就是控制域第 1 字节的高位，对正常的 I/S/U 帧恒为 `0x00`。
* 影响：**不影响**帧类型判定 —— dissector 自身第 2102 行用 `temp8 & 0x01` 判定，逻辑正确，因此 **Info 列**（`<- I` / `-> S` / `-> U`）始终可靠。
* 本项目的处理：`tests/interop/tshark_validate.py` 同时**审计原始 `iec60870_104.type` 值**并**以 Info 列作为帧类型判据**，在报告中如实标注该上游缺陷，而不是把它当作本模块的验证失败或隐瞒过去。

> 附注：本项目的 `verify_against_dissector.py` 早已按**正确**的位布局（`MASK_TYPE_I = 0x01` / `MASK_TYPE_SU = 0x03`）做字节级对照，与上游 dissector 的**判定逻辑**一致；出错的只是上游**协议树展示**路径。

### 3.3 现有代表性 PCAP 的独立解析结果

三份**当前版本**生成器产出的代表性 PCAP，全部通过 TShark 独立解析：

#### ① `output/iec104_normal_session/flow.pcap`

TShark 识别出的 TCP 2404 流量：

```
4  <- U (STARTDT act)          apdulen=4  utype=0x01
6  -> U (STARTDT con)          apdulen=4  utype=0x02
8  <- I (0,0) C_IC_NA_1  Inrogen IOA=0    apdulen=14 typeid=100 causetx=20 ca=1 ioa=0 qoi=20
10 -> I (0,1) M_ME_NB_1 Inrogen IOA=100   apdulen=16 typeid=11  causetx=20 ca=1 ioa=100 tx=0  rx=1
12 -> I (1,1) M_ME_NA_1 Inrogen IOA=101   apdulen=16 typeid=9   causetx=20 ca=1 ioa=101 tx=1  rx=1
14 -> I (2,1) M_SP_NA_1 Spont   IOA=102   apdulen=14 typeid=1   causetx=3  ca=1 ioa=102 tx=2  rx=1
16 <- S (3)                                apdulen=4  rx=3
18 <- U (STOPDT act)           apdulen=4  utype=0x04
20 -> U (STOPDT con)           apdulen=4  utype=0x08
```

* **APCI 起始标识**：全部 `0x68`，无异常；
* **APDU 长度**：与内部值逐条一致；
* **帧类型**：I / S / U 全部正确识别；
* **N(S) / N(R)**：逐条一致；
* **ASDU**：TypeID / VSQ / COT / CA / IOA 全部一致；
* **异常检查**：**0 条** Malformed / Truncated。

#### ② `output/iec104_protocol_violation_attack/flow.pcap`

```
4  <- I (0,0) M_ME_NA_1 Spont IOA=3222784   apdulen=18 typeid=9  causetx=3 ca=1 ioa=3222784
6  <- U (STARTDT act)                          apdulen=4  utype=0x01
8  -> U (STARTDT con)                          apdulen=4  utype=0x02
10 <- I (1,0) M_ME_NB_1 Spont IOA=300         apdulen=16 typeid=11 causetx=3 ca=1 ioa=300
12 <- U (STOPDT act)                           apdulen=4  utype=0x04
```

注意：IOA `3222784`（0x312130）被 TShark 正常解析，说明超范围 IOA 的字节布局与 dissector 理解一致；这是**故意构造**的非法字段，攻击性体现在语义层而非字节层。**0 条** Malformed / Truncated。

#### ③ `output/iec104_telemetry_replay_attack/flow.pcap`

```
3  -> U (STARTDT act)                apdulen=4  utype=0x01
4  <- U (STARTDT con)                apdulen=4  utype=0x02
6  <- I (0,0) M_ME_NA_1 Spont IOA=200  apdulen=16 typeid=9  causetx=3 ca=1 ioa=200
8  <- I (1,0) M_ME_NA_1 Spont IOA=201  apdulen=16 typeid=9  causetx=3 ca=1 ioa=201
10 <- I (2,0) M_ME_NB_1 Spont IOA=202  apdulen=16 typeid=11 causetx=3 ca=1 ioa=202
12 <- I (3,0) M_ME_NC_1 Spont IOA=203  apdulen=18 typeid=13 causetx=3 ca=1 ioa=203
14 <- I (4,0) M_SP_NA_1 Spont IOA=204  apdulen=14 typeid=1  causetx=3 ca=1 ioa=204
16 -> S (5)                              apdulen=4  rx=5
18 -> U (STOPDT act)                    apdulen=4  utype=0x04
20 <- U (STOPDT con)                    apdulen=4  utype=0x08
```

重放特征被 TShark 忠实呈现（连续 5 个同构 I 帧，IOA 递增、TypeID 混合）。**0 条** Malformed / Truncated。

### 3.4 逐字段对照表（离线 PCAP 交叉验证）

由 `tests/interop/tshark_validate.py` 自动生成（完整 JSON 见 `output/*/tshark_validation.json`）：

**正常会话**

| 检查项 | 内部验证器 | TShark | 是否一致 |
|---|---|---|---|
| APDU 长度 | 9 处 | 9 处 | 一致 |
| 帧类型 | 9 处 | 9 处 | 一致 |
| TypeID | 4 处 | 4 处 | 一致 |
| COT | 4 处 | 4 处 | 一致 |
| COT NEGA 位 | 4 处 | 4 处 | 一致 |
| COT TEST 位 | 4 处 | 4 处 | 一致 |
| VSQ SQ 位 | 4 处 | 4 处 | 一致 |
| VSQ 对象数 | 4 处 | 4 处 | 一致 |
| OA | 4 处 | 4 处 | 一致 |
| CA | 4 处 | 4 处 | 一致 |
| IOA | 4 处 | 4 处 | 一致 |
| N(S) | 4 处 | 4 处 | 一致 |
| N(R) | 5 处 | 5 处 | 一致 |
| U 帧功能码 | 4 处 | 4 处 | 一致 |
| QOI | 1 处 | 1 处 | 一致 |
| QDS | 2 处 | 2 处 | 一致 |
| 归一化值 | 1 处 | 1 处 | 一致 |
| 标度化值 | 1 处 | 1 处 | 一致 |

**协议违规攻击**

| 检查项 | 内部验证器 | TShark | 是否一致 |
|---|---|---|---|
| APDU 长度 | 5 处 | 5 处 | 一致 |
| 帧类型 | 5 处 | 5 处 | 一致 |
| TypeID | 2 处 | 2 处 | 一致 |
| COT | 2 处 | 2 处 | 一致 |
| COT NEGA 位 | 2 处 | 2 处 | 一致 |
| COT TEST 位 | 2 处 | 2 处 | 一致 |
| VSQ SQ 位 | 2 处 | 2 处 | 一致 |
| VSQ 对象数 | 2 处 | 2 处 | 一致 |
| OA | 2 处 | 2 处 | 一致 |
| CA | 2 处 | 2 处 | 一致 |
| IOA | 2 处 | 2 处 | 一致 |
| N(S) | 2 处 | 2 处 | 一致 |
| N(R) | 2 处 | 2 处 | 一致 |
| U 帧功能码 | 3 处 | 3 处 | 一致 |
| QDS | 2 处 | 2 处 | 一致 |
| 归一化值 | 1 处 | 1 处 | 一致 |
| 标度化值 | 1 处 | 1 处 | 一致 |

**遥测重放攻击**

| 检查项 | 内部验证器 | TShark | 是否一致 |
|---|---|---|---|
| APDU 长度 | 10 处 | 10 处 | 一致 |
| 帧类型 | 10 处 | 10 处 | 一致 |
| TypeID | 5 处 | 5 处 | 一致 |
| COT | 5 处 | 5 处 | 一致 |
| COT NEGA 位 | 5 处 | 5 处 | 一致 |
| COT TEST 位 | 5 处 | 5 处 | 一致 |
| VSQ SQ 位 | 5 处 | 5 处 | 一致 |
| VSQ 对象数 | 5 处 | 5 处 | 一致 |
| OA | 5 处 | 5 处 | 一致 |
| CA | 5 处 | 5 处 | 一致 |
| IOA | 5 处 | 5 处 | 一致 |
| N(S) | 5 处 | 5 处 | 一致 |
| N(R) | 6 处 | 6 处 | 一致 |
| U 帧功能码 | 4 处 | 4 处 | 一致 |
| QDS | 4 处 | 4 处 | 一致 |
| 归一化值 | 2 处 | 2 处 | 一致 |
| 标度化值 | 1 处 | 1 处 | 一致 |
| 短浮点值 | 1 处 | 1 处 | 一致 |

> **汇总**：3 份 PCAP，共 **199 个字段级比对项（正常会话 72 + 协议违规攻击 39 + 遥测重放攻击 88），0 处不一致**。

### 3.5 TShark 无法解析的字段（如实说明）

本阶段**没有**出现「TShark 无法解析某字段」的情况。全部比对项均有 TShark 侧的实测值。

唯一例外是 Wireshark 3.6.2 上游的 `iec60870_104.type` 位偏移 bug（见 3.2），已用 Info 列作为等价判据并如实记录，**未**用内部验证器的值冒充 TShark 的值。

---

## 4. 第三步：独立交叉验证脚本

### 4.1 文件清单

| 文件 | 行数量级 | 职责 |
|---|---|---|
| `tests/interop/tshark_backend.py` | ~440 | **不含任何 IEC104 协议逻辑**。只做三件事：定位 tshark、用 `-G fields` 实测字段名、调用 tshark 解析并结构化 |
| `tests/interop/tshark_validate.py` | ~700 | 交叉验证 CLI：读 `generation_report.json` + 调 TShark → 逐字段比对 → 输出差异表 |

### 4.2 用法

```bash
export TSHARK_BIN=/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark

python3 tests/interop/tshark_validate.py \
    --pcap    output/iec104_normal_session/flow.pcap \
    --internal output/iec104_normal_session/generation_report.json \
    --out     output/iec104_normal_session/tshark_validation.json
```

### 4.3 设计要点

1. **零协议逻辑**：`tshark_backend.py` 不含任何 TypeID / COT / 帧类型知识。所有语义判断都来自 TShark 的实测输出。
2. **字段名动态发现**：启动时用 `-G fields` 枚举本版本真实字段名，缺失则**明确报告缺失**，绝不用内部值填充。
3. **APDU 长度交叉推导**：内部用 `tcp.len - 2` 独立计算（APCI 起始标识 + 长度字段共 2 字节），与 TShark 的 `iec60870_104.apdulen` 比对 —— 这是**两条独立路径**，不是同源复制。
4. **帧类型双重审计**：Info 列（权威）+ 原始 `iec60870_104.type`（审计上游 bug）。
5. **差异不隐藏**：任何不一致都会在逐报文明细中标记为 `[DIFF]` 并计入失败数。

### 4.4 输出产物

每个 PCAP 对应一份 `tshark_validation.json`，结构：

```json
{
  "tshark": { "path": "...", "version": "TShark (Wireshark) 3.6.2 ...",
              "has_iec104_dissector": true, "protocol_name": "IEC 60870-5-104" },
  "flow":    { "... 逐报文比对明细 ..." },
  "field_table": "| 检查项 | 内部验证器 | TShark | 是否一致 |\n|---|---|---|---|\n...",
  "status":  "passed",
  "scope_note": "本结论仅代表「第三方离线 PCAP 解析」状态，不代表真实第三方 IEC104 客户端/服务端互操作。"
}
```

---

## 5. 第四步：真实第三方 IEC104 客户端/服务端评估

### 5.1 评估对象

**go-iec104**（`github.com/otfabric/go-iec104`，MIT）。

**客户端 API**（`client` 包）：

| API | 用途 |
|---|---|
| `client.New(addr, client.WithParams(...), client.WithHandler(...))` | 创建客户端 |
| `c.Connect(ctx)` | 建立 TCP 连接 + 自动 STARTDT act/con（`autoStart` 默认 `true`） |
| `c.Send(ctx, asdu)` | 发送 I 帧（带 K/W 流控窗口） |
| `c.StopDT(ctx)` | STOPDT act/con 正常关闭 |
| `client.HandlerFunc(func(*asdu.ASDU))` | 接收回调，解析完成的 ASDU |

**服务端 API**（`server` 包）：

| API | 用途 |
|---|---|
| `server.New(handler, server.WithParams(...))` | 创建服务端 |
| `srv.Serve(listener)` | 在指定 listener 上服务 |
| `srv.Broadcast(ctx, asdu)` | 向所有已启动的会话广播 I 帧 |
| `server.HandlerFunc(func(*server.Session, *asdu.ASDU))` | 接收回调 |
| `s.Confirm(asdu)` | 发送 S 帧确认 |
| `srv.Sessions()` | 获取会话列表（可查 `s.Started()`） |

### 5.2 对当前 11 种 TypeID 的支持情况（实测）

`tests/interop/go_harness/main.go` 为全部 11 种 TypeID 构造了对应的 `asdu.InformationObject`，并全部成功编译、全部在真实线路上成功收发：

| TypeID | go-iec104 对应类型 | 支持 |
|---|---|---|
| `M_SP_NA_1` | `asdu.SinglePoint` | ✅ |
| `M_DP_NA_1` | `asdu.DoublePoint` | ✅ |
| `M_ME_NA_1` | `asdu.MeasuredNormalized` | ✅ |
| `M_ME_NB_1` | `asdu.MeasuredScaled` | ✅ |
| `M_ME_NC_1` | `asdu.MeasuredFloat` | ✅ |
| `M_IT_NA_1` | `asdu.IntegratedTotal` | ✅ |
| `C_SC_NA_1` | `asdu.SingleCommand` | ✅ |
| `C_DC_NA_1` | `asdu.DoubleCommand` | ✅ |
| `C_SE_NA_1` | `asdu.SetpointNormalized` | ✅ |
| `C_SE_NB_1` | `asdu.SetpointScaled` | ✅ |
| `C_IC_NA_1` | `asdu.Interrogation` | ✅ |

**结论：go-iec104 覆盖了本模块当前已实现的全部 11 种 TypeID，无需替换或扩展现有核心编码器。**

### 5.3 go-iec104 的严格性发现（有价值的信息）

在测试 A 调试过程中，go-iec104 暴露了**严格的 N(R) 校验**：

```go
// internal/link/link.go
func (l *Link) acknowledge(nr uint16) error {
    n, ok := apci.SeqAcks(nr, l.ack, l.vs)
    if !ok {
        return fmt.Errorf("%w: received N(R)=%d, outstanding %d..%d",
                           iec104.ErrProtocol, nr, l.ack, l.vs)
    }
    ...
}
```

这直接暴露了本模块**互操作适配器**中的一处错误：测试 A 中第三方客户端只接收、不发送 I 帧，因此本端发出的 I 帧 N(R) 必须**恒为 0**，而适配器原先错误地递增了 N(R)，导致 go-iec104 判定为协议违例并立即断开连接（`BrokenPipeError`）。

> 这是**第三方实现帮我们抓到的真实 bug**，也正是「真实互操作验证」相对于「自验证」的价值。修复仅发生在新增的 `tests/interop/live_interop.py` 适配器中，**未触碰** `iec104_generation/` 的核心编码器。

---

## 6. 第五步：真实通信互操作测试

### 6.1 目录与适配器

| 文件 | 职责 |
|---|---|
| `tests/interop/live_interop.py` | 互操作测试适配器。`ModuleIec104Server`（本模块作服务端）、`ModuleIec104Client`（本模块作客户端）、`RecordingSocket`（真实 Socket + 字节记录） |
| `tests/interop/go_harness/main.go` | 第三方对端。**完全不 import 本项目任何代码**，只依赖 `github.com/otfabric/go-iec104` |
| `tests/interop/go_harness/go.mod` | 独立 Go module，锁定上游发布版 `go-iec104 v0.1.1` |

**边界声明**：`live_interop.py` 是**独立的最小互操作测试适配器**，只把既有的 `encode_asdu` / `parse_asdu` / `encode_i_frame` / `encode_u_frame` / `parse_apdu` 接到 Socket 上，**没有**混入原有离线 PCAP 生成逻辑，**没有**修改任何核心编码逻辑。

### 6.2 测试 A：第三方客户端解析本模块生成的数据

**拓扑**：

```
go-iec104 客户端  ──真实 TCP──▶  本模块 ModuleIec104Server
   (127.0.0.1:24104)              (使用本模块 encode_asdu / encode_i_frame)
```

**执行流程**：

1. 本模块在 `127.0.0.1:24104` 开始监听；
2. 第三方客户端（go-iec104）连入，完成 **TCP 三次握手**；
3. 第三方客户端发送 **STARTDT act**，本模块回 **STARTDT con**；
4. 本模块用**自己的编码器**逐个发送全部 11 种 TypeID 的 ASDU（I 帧，N(S) 递增）；
5. 第三方客户端解析并回报 TypeID / COT / CA / IOA / OA / 业务值；
6. 第三方客户端发送 **STOPDT act**，本模块回 **STOPDT con**，连接正常关闭。

**结果**：

| 项 | 结果 |
|---|---|
| TCP 三次握手 | ✅ 成功 |
| STARTDT act/con | ✅ 成功 |
| 第三方客户端收到 ASDU | **11 / 11** |
| 逐字段比对 | **65 项，全部一致（0 处不一致）** |
| 第三方客户端最终状态 | `stopped`（正常关闭） |
| TShark 对该会话 PCAP 的独立解析 | **16 条 IEC104 报文，0 异常** |

**逐字段比对明细（全部 `[OK]`）**：

```
M_SP_NA_1   单点信息          TypeID=1  COT=3  CA=1  IOA=1001 OA=0 值=1
M_DP_NA_1   双点信息          TypeID=3  COT=3  CA=1  IOA=1002 OA=0 值=2
M_ME_NA_1   归一化测量值      TypeID=9  COT=20 CA=1  IOA=1003 OA=0 值=0.5
M_ME_NB_1   标度化测量值      TypeID=11 COT=20 CA=1  IOA=1004 OA=0 值=1234
M_ME_NC_1   短浮点测量值      TypeID=13 COT=20 CA=1  IOA=1005 OA=0 值=3.5
M_IT_NA_1   累计量            TypeID=15 COT=20 CA=1  IOA=1006 OA=0 值=8888
C_SC_NA_1   单命令            TypeID=45 COT=6  CA=1  IOA=1007 OA=0 值=1
C_DC_NA_1   双命令            TypeID=46 COT=6  CA=1  IOA=1008 OA=0 值=2
C_SE_NA_1   归一化设定值命令  TypeID=48 COT=6  CA=1  IOA=1009 OA=0 值=0.25
C_SE_NB_1   标度化设定值命令  TypeID=49 COT=6  CA=1  IOA=1010 OA=0 值=500
C_IC_NA_1   总召唤命令        TypeID=100 COT=20 CA=1  IOA=0    OA=0 QOI=20
```

### 6.3 测试 B：本模块解析第三方实现产生的数据

**拓扑**：

```
本模块 ModuleIec104Client  ──真实 TCP──▶  go-iec104 服务端
   (127.0.0.1:24105)                     (使用 asdu.* 构造真实报文)
```

**执行流程**：

1. 第三方服务端（go-iec104）启动监听；
2. 本模块作为客户端连入，完成 **TCP 三次握手**；
3. 本模块发送 **STARTDT act**，第三方回 **STARTDT con**；
4. 第三方服务端向已启动会话广播全部 11 种 TypeID 的 ASDU；
5. 本模块用**自己的解析器** `parse_apdu` + `parse_asdu` 解析收到的报文；
6. 本模块逐字段比对第三方发来的报文与内部期望值；
7. 第三方发 **STOPDT act**，本模块回 **STOPDT con**，连接正常关闭。

**结果**：

| 项 | 结果 |
|---|---|
| TCP 三次握手 | ✅ 成功 |
| STARTDT act/con | ✅ 成功 |
| STOPDT act/con | ✅ 成功 |
| 本模块解析出的 ASDU | **11 / 11** |
| 逐字段比对 | **65 项，全部一致（0 处不一致）** |
| 第三方服务端发送 ASDU | **11** |
| TShark 对该会话 PCAP 的独立解析 | **26 条 IEC104 报文，0 异常** |

### 6.4 双向通信结果

| 方向 | 发起方 | 接收方 | 结果 |
|---|---|---|---|
| 测试 A | 本模块（服务端） | 第三方客户端 | ✅ 11 ASDU，65/65 字段一致 |
| 测试 B | 第三方服务端 | 本模块（客户端） | ✅ 11 ASDU，65/65 字段一致 |
| 双向合计 | — | — | ✅ **130 个字段级比对项，0 处不一致** |

S 帧确认链路也在两侧都被验证：

* 测试 A：第三方客户端在收到 8 个 I 帧后发出 S 帧 `N(R)=8`，本模块收到并在第 11 个 I 帧后发出 S 帧 `N(R)=11`；
* 测试 B：第三方服务端对**每一个** I 帧都回 S 帧，N(R) 从 1 递增到 11，本模块逐条解析无误。

### 6.5 抓包文件路径

| 文件 | 内容 |
|---|---|
| `output/interop/test_a/test_a_session.pcap` | 测试 A 真实会话（16 条 IEC104 报文） |
| `output/interop/test_b/test_b_session.pcap` | 测试 B 真实会话（26 条 IEC104 报文） |
| `output/interop/live_interop_result.json` | 互操作总结果（含逐字段比对明细 + TShark 校验摘要） |
| `output/interop/test_a/harness_client_result.json` | 第三方客户端原始回报 |
| `output/interop/test_b/harness_server_result.json` | 第三方服务端原始回报 |
| `output/iec104_normal_session/tshark_validation.json` | 正常会话离线交叉验证结果 |
| `output/iec104_protocol_violation_attack/tshark_validation.json` | 协议违规攻击离线交叉验证结果 |
| `output/iec104_telemetry_replay_attack/tshark_validation.json` | 遥测重放攻击离线交叉验证结果 |

### 6.6 TShark 对互操作会话的独立解析

**测试 A（`test_a_session.pcap`）**：

```
1  -> U (STARTDT act)      apdulen=4  utype=0x01
2  <- U (STARTDT con)      apdulen=4  utype=0x02
3  <- I (0,0) M_SP_NA_1   Spont   IOA=1001  apdulen=14 typeid=1   causetx=3  ca=1 ioa=1001 tx=0 rx=0
4  <- I (1,0) M_DP_NA_1   Spont   IOA=1002  apdulen=14 typeid=3   causetx=3  ca=1 ioa=1002 tx=1 rx=0
5  <- I (2,0) M_ME_NA_1   Inrogen IOA=1003  apdulen=16 typeid=9   causetx=20 ca=1 ioa=1003 tx=2 rx=0
6  <- I (3,0) M_ME_NB_1   Inrogen IOA=1004  apdulen=16 typeid=11  causetx=20 ca=1 ioa=1004 tx=3 rx=0
7  <- I (4,0) M_ME_NC_1   Inrogen IOA=1005  apdulen=18 typeid=13  causetx=20 ca=1 ioa=1005 tx=4 rx=0
8  <- I (5,0) M_IT_NA_1   Inrogen IOA=1006  apdulen=18 typeid=15  causetx=20 ca=1 ioa=1006 tx=5 rx=0
9  <- I (6,0) C_SC_NA_1   Act     IOA=1007  apdulen=14 typeid=45  causetx=6  ca=1 ioa=1007 tx=6 rx=0
10 <- I (7,0) C_DC_NA_1   Act     IOA=1008  apdulen=14 typeid=46  causetx=6  ca=1 ioa=1008 tx=7 rx=0
11 -> S (8)                          apdulen=4  rx=8
12 <- I (8,0) C_SE_NA_1   Act     IOA=1009  apdulen=16 typeid=48  causetx=6  ca=1 ioa=1009 tx=8 rx=0
13 <- I (9,0) C_SE_NB_1   Act     IOA=1010  apdulen=16 typeid=49  causetx=6  ca=1 ioa=1010 tx=9 rx=0
14 <- I (10,0) C_IC_NA_1  Inrogen IOA=0     apdulen=14 typeid=100 causetx=20 ca=1 ioa=0    tx=10 rx=0
15 -> S (11) | -> U (STOPDT act)   apdulen=4,4  rx=11 utype=0x04
16 <- U (STOPDT con)                apdulen=4  utype=0x08
```

**测试 B（`test_b_session.pcap`）**：

```
1  <- U (STARTDT act)      apdulen=4  utype=0x01
2  -> U (STARTDT con)      apdulen=4  utype=0x02
3  -> I (0,0) M_SP_NA_1   Spont   IOA=1001  apdulen=14 typeid=1   causetx=3  ca=1 ioa=1001 tx=0 rx=0
4  <- S (1)                          apdulen=4  rx=1
5  -> I (1,0) M_DP_NA_1   Spont   IOA=1002  apdulen=14 typeid=3   causetx=3  ca=1 ioa=1002 tx=1 rx=0
6  <- S (2)                          apdulen=4  rx=2
... (每个 I 帧后紧跟一个 S 帧，N(R) 递增) ...
23 -> I (10,0) C_IC_NA_1  Inrogen IOA=0     apdulen=14 typeid=100 causetx=20 ca=1 ioa=0    tx=10 rx=0
24 <- S (11)                         apdulen=4  rx=11
25 <- U (STOPDT act)                 apdulen=4  utype=0x04
26 -> U (STOPDT con)                 apdulen=4  utype=0x08
```

**两份互操作 PCAP 均 0 条 Malformed / Truncated。** 这独立佐证了第三方实现与本模块产生的字节流在第三方解析器眼中同样合法。

---

## 7. 原有测试与交叉验证的回归结果

### 7.1 112 项自动化测试

```
$ python3 -m pytest iec104_generation/tests/ -q
........................................................................ [ 64%]
........................................                                 [100%]
112 passed in 1.64s
```

**✅ 112 / 112 全部通过**（本阶段未修改任何被测代码，属纯回归确认）。

### 7.2 68 项 dissector 字节级交叉验证

```
$ python3 -m iec104_generation.verify_against_dissector
========================================================================
IEC104 实现 vs Wireshark dissector (packet-iec104.c v4.2.0) 交叉验证
========================================================================
  检查项数: 68
  其中 pyiec104 语义对照: 29 项
  失败数:   0

全部通过：APCI 常量、帧类型、U 功能码、ASDU 元素长度、元素位掩码、COT/VSQ 标志位与控制域打包均与 dissector 一致
```

**✅ 68 / 68 全部通过，0 失败。**

> 该脚本此前的尾注为「不等价于 tshark 实际解析（tshark 未安装）」。**本阶段 TShark 已实装并完成实际解析**，该限制已解除（见第 3 节），但脚本本身**未做任何修改**，保持 68 项检查项数与判定标准不变。

### 7.3 29 项 pyiec104 语义交叉验证

```
$ python3 -m iec104_generation.verify_against_pyiec104
========================================================================
IEC104 实现 vs pyiec104 (libiec104 v21.06.018) 交叉验证
========================================================================
  检查项数: 29
  失败数:   0

全部通过：TypeID、COT 原因码、QOI 取值语义均与 pyiec104 一致
```

**✅ 29 / 29 全部通过，0 失败。**

> 注意：pyiec104 在此处仅用作**离线常量 / 语义对照来源**（TypeID、COT 原因码、QOI 取值表），
> **不涉及** Trial 版 `IEC104Create()` 的连接能力，**未**将其当作互操作验证依赖。

### 7.4 合规率评估未受影响

`output/evaluation_report.json` 中协议合法型攻击的合规率仍为 **100%**（field / apdu / message_order / tcp_session / checksum / flow_integrity 六项全部 1.0）。

---

## 8. 三种状态的最终对照

| 验证状态 | 本阶段是否达成 | 证据 |
|---|---|---|
| **① 内部协议验证通过** | ✅ | 112 项 pytest + 68 项 dissector 对照 + 29 项 pyiec104 对照，**全部 0 失败** |
| **② 第三方离线 PCAP 解析通过** | ✅ | TShark 3.6.2 实机解析 3 份代表性 PCAP，**199 个字段级比对项全部一致，0 异常** |
| **③ 真实第三方客户端/服务端互操作通过** | ✅ | go-iec104 通过**真实 TCP Socket** 完成双向通信，**130 个字段级比对项全部一致**，双向 PCAP 经 TShark 解析 0 异常 |

**明确不做的混淆**：

* 状态 ② 的结论**没有**被描述为「客户端互操作」；
* 状态 ③ 的 PCAP 被明确标注为「真实 Socket 字节重建」而非「抓包工具抓取」；
* 本模块内部校验器的结果**从未**被用来替代 TShark 或 go-iec104 的实测值；
* 任何失败项（如 N(R) bug、legacy PCAP 的 Malformed、Wireshark 的 `type` 字段 bug）都**如实记录**在第 9 节。

---

## 9. 失败案例及原因

本阶段发现并修复/记录的问题如下，**全部如实列出**：

### 9.1 已修复：互操作适配器的 N(R) 递增错误

* **现象**：测试 A 抛出 `BrokenPipeError: [Errno 32] Broken pipe`，第三方客户端主动断开。
* **根因**：go-iec104 的 `Link.acknowledge()` 用 `apci.SeqAcks(nr, l.ack, l.vs)` 严格校验 N(R) 是否落在已确认窗口内。测试 A 中第三方客户端**只收不发** I 帧，本端发出的 I 帧 N(R) 必须**恒为 0**，而适配器原先错误地递增。
* **修复**：`tests/interop/live_interop.py` 中改为固定 `n_r=0`。
* **影响范围**：**仅**新增的互操作适配器。`iec104_generation/` 核心编码器**未改动**。
* **状态**：✅ 已修复，测试 A 现在 65/65 通过。

### 9.2 已修复：服务端 `_ready` 事件设置时机

* **现象**：测试 A 报「本模块服务端未能启动监听」。
* **根因**：`ModuleIec104Server._ready` 事件原本只在 accept 循环**退出时**才 `set()`，导致 `wait_ready()` 必然超时。
* **修复**：在 `start()` 中 `bind`/`listen` 成功后立即置位。
* **状态**：✅ 已修复。

### 9.3 已修复：互操作 PCAP 端口导致 TShark 不识别

* **现象**：TShark 解析重建的 PCAP 得到 **0 条** IEC104 报文。
* **根因**：重建时使用了端口 `40001/40002`，而 Wireshark 默认**只在 TCP 2404** 上启用 IEC104 dissector。
* **修复**：重建 PCAP 时服务端端口改用标准端口 **2404**；同时在 `tshark_backend.py` 中新增 `decode_as_port` 参数作为兜底（`-d tcp.port==<port>,iec60870_104`）。
* **状态**：✅ 已修复，测试 A/B 分别识别出 16 / 26 条 IEC104 报文，且 `used_decode_as=false`（走的是标准端口自动识别路径）。

### 9.4 遗留（不影响本阶段结论）：旧版 PCAP 的 1 个 Malformed

* **文件**：`output/normal_session/flow.pcap`（**旧目录**，早期生成）
* **现象**：TShark 报告 **1 条** `Malformed IEC 60870-5-101/104 ASDU (Exception occurred)`，位于 frame 8。
* **根因**：旧版 `C_IC_NA_1` 的 ASDU 只有 9 字节，**缺少末尾 1 字节 QOI**：
  * 旧版：`apdulen=13`，`tcp.len=15`，无 `iec60870_asdu.qoi` 字段 → Malformed；
  * 当前版：`apdulen=14`，`tcp.len=16`，`iec60870_asdu.qoi=20` → 正常。
* **状态**：**已由生成器修复**。当前版本生成的 `output/iec104_normal_session/flow.pcap` 同样场景 **0 异常**。旧 PCAP 作为历史产物保留，**未被覆盖**（遵守「不要覆盖已有成果」）。
* **建议**：如需清理，可在后续阶段归档 `output/normal_session/` 等旧目录。

### 9.5 上游缺陷（非本模块问题）：Wireshark 3.6.2 `iec60870_104.type` 位偏移

* **现象**：该字段对所有 I/S/U 帧恒返回 `0x00`（实测 26/26 条报文均为 `0x00`）。
* **根因**（已用上游 `wireshark-3.6.2` 的 `epan/dissectors/packet-iec104.c` 源码逐行核对，见 3.2 节）：第 2108-2111 行用 `proto_tree_add_bits_item()` 加入协议树时位偏移偏高 6 位（读 bit7 / bit6..bit7，而非正确的 bit0 / bit0..bit1）；且 `hf_apcitype` 的 mask 为 `0x00`（不过滤），故读到的就是控制域第 1 字节的高位，对正常帧恒为 0。
* **处理**：以 **Info 列** 作为帧类型权威判据（该列由 dissector 第 2102-2104 行正确计算的 `type` 变量生成），同时**保留对原始字段的审计记录**，不掩盖问题。
* **状态**：⚠️ 上游问题，本阶段已规避并记录。**不影响**本模块结论。

### 9.6 环境限制：无 root 权限，无法用抓包工具抓取真实网卡流量

* **现象**：`CAP_NET_RAW` 不可用，无法加入 `wireshark` 用户组，`tcpdump` / `dumpcap` 不可用。
* **处理**：改用真实 Socket 收发点字节记录 + PCAP 重建，并在所有产物中显式标注口径。
* **状态**：⚠️ 已知限制，非缺陷。若后续获得 root 或 `CAP_NET_RAW`，可补一份真正的抓包文件做三方对照（抓包 ↔ 重建 ↔ 线上字节）。

### 9.7 环境限制：Trial 版 libiec104 仍未解除

* **现象**：PyPI `libiec104` 为 Trial 版，`IEC104Create()` 返回 `-4502`。
* **处理**：**未使用**该库作为验证依赖；互操作验证改由 MIT 许可的 go-iec104 完整闭环。
* **状态**：⚠️ 上一阶段遗留问题仍然存在，但**不再阻塞**本阶段目标（第三方互操作已由 go-iec104 达成）。

---

## 10. 当前仍未覆盖的协议功能

以下内容**本阶段明确不扩展**，也**未获得**第三方独立验证：

| 功能 | 状态 | 说明 |
|---|---|---|
| `SQ=1`（离散/标度化多对象） | ❌ 未实现、未验证 | 任务书明确要求本阶段不扩展 |
| `CP24Time2a` 时标 | ❌ 未实现、未验证 | 同上 |
| `C_SE_NC_1`（短浮点设定值） | ❌ 未实现 | 当前 11 种 TypeID 不含此项 |
| 链路层安全（IEC 62351-4 TLS / RSA） | ❌ 未覆盖 | go-iec104 有 `sec` 包，本模块无对应实现 |
| `C_RD_NA_1` 读命令、`C_CS_NA_1` 时钟同步 | ❌ 未实现 | — |
| `M_ME_TF_1` 带 CP56Time2a 的测量值 | ❌ 未实现 | — |
| ASDU 分段（APCI 长度 > 253 时的 SEG/QOI 分段） | ❌ 未覆盖 | 当前所有 ASDU 均远小于 253 字节 |
| 多 TCP 会话并发 / 同一 CA 多连接 | ❌ 未覆盖 | 互操作测试为单连接场景 |
| IEC 60870-5-101（串口 / CS104） | ❌ 不适用 | 本项目仅面向 60870-5-104 |
| `TESTFR act/con` 实际触发路径 | ⚠️ 部分 | 适配器已实现 TESTFR 应答分支，但测试中由 `T3=0` 关闭空闲测试帧，未在真实线路上触发 |
| 跨实现的 T1/T2 超时重传行为 | ⚠️ 部分 | 未构造超时场景做故障注入 |
| lib60870-C 互操作 | ❌ 未做 | 本阶段按任务书优先选了 go-iec104 |
| 真实网卡抓包（tcpdump/dumpcap） | ❌ 受阻 | 无 root / CAP_NET_RAW |

---

## 11. 复现步骤

### 11.1 环境准备

```bash
# TShark（用户目录解包，无 root）
export TSHARK_BIN=/root/autodl-tmp/users/zln/.local/opt/tshark/usr/bin/tshark
export LD_LIBRARY_PATH=/root/autodl-tmp/users/zln/.local/opt/tshark/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# Go 工具链
export PATH=/root/autodl-tmp/users/zln/.local/opt/go/bin:$PATH
export GOPATH=/root/autodl-tmp/users/zln/.local/opt/gopath
export GOCACHE=/root/autodl-tmp/users/zln/.local/opt/gocache
export GOPROXY=off
export GOFLAGS=-mod=mod
```

### 11.2 编译第三方 harness

harness 锁定上游发布版 `go-iec104 v0.1.1`。模块从本地 Go module cache 解析（**不依赖 `/tmp`**，构建期也不需要网络）：

```bash
cd tests/interop/go_harness

# 首次准备（如 module cache 中尚无该版本；需要一次网络访问）
# GOPROXY=https://goproxy.cn,direct go mod download github.com/otfabric/go-iec104@v0.1.1

# 离线构建
GOPROXY=off GOFLAGS=-mod=mod go build -o interop-harness .
```

### 11.3 离线 PCAP 交叉验证（状态 ②）

```bash
for d in iec104_normal_session iec104_protocol_violation_attack iec104_telemetry_replay_attack; do
  python3 tests/interop/tshark_validate.py \
      --pcap     output/$d/flow.pcap \
      --internal output/$d/generation_report.json \
      --out      output/$d/tshark_validation.json
done
```

### 11.4 真实 Socket 互操作（状态 ③）

```bash
python3 tests/interop/live_interop.py \
    --workdir output/interop \
    --out     output/interop/live_interop_result.json
```

### 11.5 回归

```bash
python3 -m pytest iec104_generation/tests/ -q
python3 -m iec104_generation.verify_against_dissector
python3 -m iec104_generation.verify_against_pyiec104
```

---

## 12. 最终验证结论

### 12.1 本阶段目标的达成情况

> **本阶段的最终目标是：建立可信的第三方独立验证链路，而不是增加更多尚未经过独立验证的协议功能。**

**该目标已达成。**

建立起来的可信验证链路是**五层**的，且每一层都独立于被测实现：

```
第 4 层  真实第三方互操作    go-iec104 客户端/服务端（真实 TCP Socket）    ✅ 双向 130/130 字段一致
第 3 层  第三方离线解析      TShark 3.6.2 独立 dissector                  ✅ 199/199 字段一致，0 异常
第 2 层  字节级规范对照      Wireshark dissector 源码 v4.2.0              ✅ 68/68 项通过
第 1 层  语义常量对照        pyiec104 (libiec104 v21.06.018)               ✅ 29/29 项通过
第 0 层  内部自洽            pytest 自动化测试                            ✅ 112/112 通过
```

第 0 层是**被测对象自身**，只能证明自洽；第 1/2 层是**独立的第三方来源**；第 3 层是**第三方离线解析器**；第 4 层是**真实的第三方实现建立的真实连接**。五层同时通过，才构成可信的独立验证链路。

### 12.2 明确回答任务的汇报项

| 汇报项 | 回答 |
|---|---|
| **是否成功使用 TShark 解析现有 PCAP** | ✅ **成功**。TShark 3.6.2 实机解析 3 份当前代表性 PCAP + 2 份互操作会话 PCAP，共 5 份，**199 个离线字段比对项 + 42 条互操作报文，0 异常**。字段名全部由 `tshark -G fields` 实测取得，未做猜测。 |
| **是否成功完成第三方客户端连接** | ✅ **成功**。go-iec104 客户端经真实 TCP Socket 连入本模块服务端，完成三次握手、STARTDT act/con，解析本模块发送的 **11 种 TypeID**（11/11 ASDU），逐字段比对 **65/65 一致**，随后 STOPDT act/con 正常关闭。 |
| **是否成功完成第三方服务端连接** | ✅ **成功**。go-iec104 服务端启动，本模块作为客户端连入，完成三次握手、STARTDT act/con，解析第三方发送的 **11 种 TypeID**（11/11 ASDU），逐字段比对 **65/65 一致**，随后 STOPDT act/con 正常关闭。 |
| **原有 112 个测试是否仍然全部通过** | ✅ **是**。`112 passed in 1.64s`，本阶段未修改任何被测代码。 |
| **原有 68 + 29 项验证是否仍然全部通过** | ✅ **是**。68 项 dissector 对照 + 29 项 pyiec104 对照，**失败数均为 0**，检查项数与判定标准均未降低。 |
| **哪些协议字段已经获得独立验证** | 见下表 12.3。 |
| **哪些问题仍未解决** | 见第 9 节遗留项与第 10 节未覆盖功能。 |

### 12.3 已获得独立验证的协议字段清单

| 层次 | 字段 | 验证来源 |
|---|---|---|
| APCI | 起始标识 `0x68` | TShark / go-iec104 / dissector 对照 |
| APCI | APDU 长度字段 | TShark `iec60870_104.apdulen` / dissector 对照 |
| APCI | I / S / U 帧类型 | TShark Info 列 / go-iec104 双向互通 / dissector 对照 |
| APCI | N(S) | TShark `iec60870_104.tx` / go-iec104 严格校验 / dissector 对照 |
| APCI | N(R) | TShark `iec60870_104.rx` / go-iec104 严格校验 / dissector 对照 |
| APCI | U 帧功能码（STARTDT/STOPDT act+con） | TShark `iec60870_104.utype` / go-iec104 状态机 / dissector 对照 |
| ASDU 头 | TypeID（11 种） | TShark `iec60870_asdu.typeid` / go-iec104 双向 / pyiec104 29 项 |
| ASDU 头 | VSQ SQ 位 | TShark `iec60870_asdu.sq` / dissector 对照 |
| ASDU 头 | VSQ 对象数 | TShark `iec60870_asdu.numix` / dissector 对照 |
| ASDU 头 | COT 原因码 | TShark `iec60870_asdu.causetx` / go-iec104 双向 / pyiec104 29 项 |
| ASDU 头 | COT NEGA 位 | TShark `iec60870_asdu.nega` / dissector 对照 |
| ASDU 头 | COT TEST 位 | TShark `iec60870_asdu.test` / dissector 对照 |
| ASDU 头 | OA（源发地址） | TShark `iec60870_asdu.oa` / go-iec104 双向 |
| ASDU 头 | CA（公共地址） | TShark `iec60870_asdu.addr` / go-iec104 双向 |
| ASDU 头 | IOA（信息对象地址） | TShark `iec60870_asdu.ioa` / go-iec104 双向 |
| 元素 | QDS（品质描述） | TShark `iec60870_asdu.qds` / dissector 对照 |
| 元素 | SIQ / DIQ（单点/双点品质） | TShark `iec60870_asdu.siq` / `.diq` |
| 元素 | 归一化值 | TShark `iec60870_asdu.normval` / go-iec104 双向 |
| 元素 | 标度化值 | TShark `iec60870_asdu.scalval` / go-iec104 双向 |
| 元素 | 短浮点值（IEEE 754） | TShark `iec60870_asdu.float` / go-iec104 双向 |
| 元素 | QOI（召唤限定词） | TShark `iec60870_asdu.qoi` / pyiec104 29 项 |
| 元素 | SCO / DCO（命令限定词） | TShark `iec60870_asdu.sco` / `.dco` / go-iec104 双向 |
| 元素 | BCR（累计量） | TShark `iec60870_asdu.bcr.*` |

### 12.4 未解决的问题汇总

1. **旧版 PCAP 的 1 条 Malformed**（`output/normal_session/flow.pcap`，`C_IC_NA_1` 缺 QOI）——生成器已修复，旧文件作为历史产物保留未覆盖（第 9.4 节）。
2. **Wireshark 3.6.2 的 `iec60870_104.type` 位偏移 bug** —— 上游问题，已规避并记录（第 9.5 节）。
3. **无 root 权限，无法产出真正的抓包工具 PCAP** —— 已用真实 Socket 字节重建替代并明确标注（第 9.6 节）。
4. **Trial 版 libiec104 的 `IEC104Create()` 仍返回 `-4502** —— 未用作验证依赖，互操作已由 go-iec104 达成（第 9.7 节）。
5. **第 10 节列出的全部未覆盖协议功能** —— 按任务书要求本阶段不扩展。

### 12.5 工程约束遵守情况

| 约束 | 遵守情况 |
|---|---|
| 保留原有 112 个测试 | ✅ 未删除、未修改，112/112 通过 |
| 保留原有 68 + 29 项验证 | ✅ 未修改脚本，检查项数与判定标准不变，0 失败 |
| 不修改 TrafficLLM 原始核心文件 | ✅ 本阶段仅新增 `tests/interop/**` 与本报告 |
| 不删除原有测试 | ✅ |
| 不降低原有校验标准 | ✅ |
| 不使用 Trial 版 libiec104 | ✅ 未用作任何验证依赖 |
| 不依赖 `/tmp` 存放长期依赖 | ✅ TShark 在 `~/.local/opt/tshark/`，Go 在 `~/.local/opt/go/`，go-iec104 在 `~/.local/opt/gopath/pkg/mod/`（module cache） |
| 不虚构第三方解析成功结果 | ✅ 所有数字均来自实际执行输出 |
| 不虚构互操作测试结果 | ✅ 失败与限制如实记录在第 9 节 |
| 不忽略失败报文 | ✅ 第 9 节逐条列出 |
| 不启动模型训练 | ✅ 未运行任何训练 |
| 不接入 Wattson | ✅ 未涉及 |

---

## 附录 A：新增文件清单

| 路径 | 说明 |
|---|---|
| `tests/interop/tshark_backend.py` | TShark 定位、字段实测发现、PCAP 解析封装（**零协议逻辑**） |
| `tests/interop/tshark_validate.py` | 离线 PCAP 交叉验证 CLI |
| `tests/interop/live_interop.py` | 真实 Socket 互操作测试（含适配器与 PCAP 重建） |
| `tests/interop/go_harness/main.go` | 第三方对端 harness（仅依赖 go-iec104） |
| `tests/interop/go_harness/go.mod` / `go.sum` | 独立 Go module，锁定上游发布版 `go-iec104 v0.1.1` |
| `tests/interop/reference/wireshark-3.6.2_packet-iec104.c` | 上游 dissector 源码取证材料（3.2 / 9.5 节的位偏移 bug 证据） |
| `docs/IEC104_THIRD_PARTY_INTEROP_REPORT.md` | 本报告 |

## 附录 B：TShark 字段名实测清单

`tshark -G fields` 中本项目实际使用的全部 IEC104 字段缩写（**全部经实测确认可用**）：

```
iec60870_104.apdulen        iec60870_asdu.typeid        iec60870_asdu.qds
iec60870_104.type           iec60870_asdu.sq            iec60870_asdu.siq
iec60870_104.tx             iec60870_asdu.numix         iec60870_asdu.diq
iec60870_104.rx             iec60870_asdu.causetx       iec60870_asdu.normval
iec60870_104.utype          iec60870_asdu.nega          iec60870_asdu.scalval
iec60870_104.data           iec60870_asdu.test          iec60870_asdu.float
                            iec60870_asdu.oa            iec60870_asdu.qoi
                            iec60870_asdu.addr          iec60870_asdu.sco
                            iec60870_asdu.ioa           iec60870_asdu.dco
                                                      iec60870_asdu.qos
                                                      iec60870_asdu.bcr.*
```
